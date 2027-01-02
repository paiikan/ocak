use clap::Parser;
use ocak_engine::BackendKind;
use ocak_server::{build_router, AppState, ServerConfig};
use std::future::IntoFuture;
use std::net::SocketAddr;
use std::path::PathBuf;

#[cfg(windows)]
#[path = "../session_end.rs"]
mod session_end;

#[derive(Parser)]
#[command(name = "ocakd", version, about = "Ocak ground-up LLM server daemon")]
struct Args {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8090)]
    port: u16,
    #[arg(long)]
    compat_port: Option<u16>,
    #[arg(long, env = "OCAK_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    #[arg(long)]
    extra_models_dir: Option<PathBuf>,
    #[arg(long)]
    presets: Option<PathBuf>,
    #[arg(long, default_value_t = 120)]
    sleep_idle_seconds: u64,
    #[arg(long)]
    /// Context window per request; clamped per model to the VRAM actually free at load time [default: `ctx-size` from the preset file, else 16384]
    max_ctx: Option<usize>,
    #[arg(long, env = "OCAK_KV_PAGES")]
    /// Number of 16-token KV pages; default is twice the requested context
    kv_pages: Option<usize>,
    #[arg(long, default_value = "vk")]
    backend: String,
    /// Select GPU by 0-based index (from `ocak hw`) or case-insensitive name substring (e.g. `1` or `RTX 5060`)
    #[arg(long, env = "OCAK_GPU")]
    gpu: Option<String>,
    /// Split one model over these GPUs, by index or name, in this order: `0,1`, or `all` (experimental)
    #[arg(long, env = "OCAK_GPUS")]
    gpus: Option<String>,
    /// Share of the layers for each GPU in --gpus, such as `3,1` [default: by free memory and speed]
    #[arg(long, env = "OCAK_GPU_SPLIT")]
    gpu_split: Option<String>,
    /// Run the DFlash drafter on this GPU (index or name) instead of the model's
    #[arg(long, env = "OCAK_DRAFT_GPU")]
    draft_gpu: Option<String>,
    #[arg(long, env = "OCAK_API_KEY")]
    api_key: Option<String>,
    /// Serve vision models (Qwen2.5-VL, Qwen3-VL, the Qwen3.5 family, Qwen4, Gemma 3, Gemma 4, Muse Glimmer, Inkling-2-Mini, Neutrino-2, Mistral 5 (NemoChonk), MiniCPM-o 5.5: decoder + vision mmproj) with the native engine and image input; `false` keeps them on the llama-server bridge
    #[arg(long, env = "OCAK_NATIVE_VISION", default_value_t = true, action = clap::ArgAction::Set)]
    native_vision: bool,
    /// Most decoder tokens one image may take (larger images are scaled down)
    #[arg(long, env = "OCAK_VISION_MAX_TOKENS", default_value_t = 512)]
    vision_max_tokens: usize,
}

fn main() -> anyhow::Result<()> {
    // Windows has no $HOME; the rest of the workspace derives config/cache paths from it. Set it before
    // the runtime spawns worker threads: mutating the environment afterwards races with their reads.
    #[cfg(windows)]
    if std::env::var_os("HOME").is_none() {
        if let Some(p) = std::env::var_os("USERPROFILE") {
            std::env::set_var("HOME", p);
        }
    }
    let args = Args::parse();
    ocak_engine::set_gpu_options(
        args.gpu.as_deref(),
        args.gpus.as_deref(),
        args.gpu_split.as_deref(),
        args.draft_gpu.as_deref(),
    )
    .map_err(anyhow::Error::msg)?;
    ocak_engine::configure_apu_defaults();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main(args))
}

async fn async_main(args: Args) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let backend = match args.backend.as_str() {
        "cpu" => BackendKind::CpuAvx2,
        "hip" => BackendKind::Hip,
        "vk" | "vulkan" => BackendKind::Vulkan,
        other => anyhow::bail!("unknown backend {other:?} (expected vk, hip or cpu)"),
    };
    // Judge the *resolved* address: `localhost` and numeric spellings of loopback all count as local.
    let allow_remote_host =
        !resolve_addr(&args.host, args.port)?.ip().is_loopback() || std::env::var("OCAK_ALLOW_REMOTE_HOST").ok().as_deref() == Some("1");
    let models_dir = args.models_dir.unwrap_or_else(|| {
        std::env::var("HOME")
            .map(|h| PathBuf::from(h).join("models"))
            .unwrap_or_else(|_| PathBuf::from("./models"))
    });
    let presets_path = args.presets.unwrap_or_else(|| models_dir.join("models-preset.ini"));
    let mut models_dirs = vec![models_dir];
    if let Some(extra) = args.extra_models_dir {
        models_dirs.push(extra);
    }
    let cfg = ServerConfig {
        models_dirs,
        presets_path,
        sleep_idle_seconds: args.sleep_idle_seconds,
        backend,
        max_ctx: args.max_ctx,
        kv_pages: args.kv_pages.filter(|&v| v > 0),
        api_key: args.api_key.filter(|s| !s.is_empty()),
        allow_remote_host,
        native_vision: args.native_vision,
        vision_max_tokens: args.vision_max_tokens.max(8),
    };
    if cfg.allow_remote_host && cfg.api_key.is_none() {
        tracing::warn!(host = %args.host, "ocakd bound to non-loopback address without --api-key; /v1/* and /metrics are unauthenticated");
    }
    let state = AppState::new(cfg);
    state.warn_alias_conflicts();
    state.spawn_watchdog();
    tracing::info!(
        models = state.catalog().len(),
        sleep_idle_seconds = args.sleep_idle_seconds,
        "ocakd catalog ready"
    );

    let (compat_stop_tx, compat_stop_rx) = tokio::sync::watch::channel(false);
    if let Some(cp) = args.compat_port {
        let addr = resolve_addr(&args.host, cp)?;
        let router = build_router(state.clone());
        tokio::spawn(async move {
            match tokio::net::TcpListener::bind(addr).await {
                Ok(listener) => {
                    tracing::info!(%addr, "ocakd compat listener online");
                    let mut stop = compat_stop_rx;
                    let _ = axum::serve(listener, router)
                        .with_graceful_shutdown(async move {
                            let _ = stop.wait_for(|v| *v).await;
                        })
                        .await;
                }
                Err(e) => {
                    tracing::warn!(%addr, error = %e, "ocakd compat listener failed to bind; continuing on primary port");
                }
            }
        });
    }

    let addr = resolve_addr(&args.host, args.port)?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!(%addr, ui = %format!("http://{addr}/ui"), "ocakd listening");
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server = tokio::spawn(
        axum::serve(listener, build_router(state.clone()))
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .into_future(),
    );
    let save = AppState::saves_on_close();
    let res = tokio::select! {
        r = &mut server => r,
        _ = shutdown_signal(save) => {
            tracing::info!("ocakd shutting down");
            // First of all: Windows gives a closed window about 5 s.
            if save {
                state.save_on_close().await;
                #[cfg(windows)]
                session_end::saved();
            }
            let _ = stop_tx.send(());
            let _ = compat_stop_tx.send(true);
            // Long-lived streams (the UI's event stream) never finish on their own.
            match tokio::time::timeout(std::time::Duration::from_secs(5), &mut server).await {
                Ok(r) => r,
                Err(_) => Ok(Ok(())),
            }
        }
    };
    state.shutdown().await;
    // OCAK_GPU_PROFILE=1: per-kernel GPU timing of everything the server ran.
    if let Some(report) = ocak_vk::take_gpu_profile_report() {
        eprintln!("{report}");
    }
    res??;
    Ok(())
}

/// `--host` may be an IPv4 / IPv6 literal (with or without brackets) or a name like `localhost`.
fn resolve_addr(host: &str, port: u16) -> anyhow::Result<SocketAddr> {
    use std::net::ToSocketAddrs;
    let h = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<SocketAddr> = (h, port).to_socket_addrs()?.collect();
    // Prefer IPv4 (`localhost` -> 127.0.0.1, which every client tries).
    addrs
        .iter()
        .find(|a| a.is_ipv4())
        .or(addrs.first())
        .copied()
        .ok_or_else(|| anyhow::anyhow!("--host {host}: no address"))
}

/// Resolves on SIGINT (Ctrl-C) or SIGTERM. On Windows with `save`, also when the console window is closed or the session
/// ends; otherwise Windows ends the process there and then, as nothing is to be saved.
async fn shutdown_signal(save: bool) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(windows)]
    let term = async {
        use tokio::signal::windows::{ctrl_close, ctrl_logoff, ctrl_shutdown};
        if !save {
            return std::future::pending::<()>().await;
        }
        let (Ok(mut close), Ok(mut logoff), Ok(mut shutdown)) = (ctrl_close(), ctrl_logoff(), ctrl_shutdown()) else {
            return std::future::pending::<()>().await;
        };
        tokio::select! {
            _ = close.recv() => {}
            _ = logoff.recv() => {}
            _ = shutdown.recv() => {}
            _ = session_end::ending() => {}
        }
    };
    #[cfg(not(any(unix, windows)))]
    let term = std::future::pending::<()>();
    #[cfg(not(windows))]
    let _ = save;
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
}
