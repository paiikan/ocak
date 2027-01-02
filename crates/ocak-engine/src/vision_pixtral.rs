//! Pixtral vision encoder of NemoChonk / Mistral 5 (`clip` mmproj, projector `pixtral`), CPU reference version of
//! llama.cpp `tools/mtmd/models/pixtral.cpp`:
//!
//! - 14x14 patches without bias or learned positions, then an RMS norm.
//! - 30 blocks with RMS norms, attention over the whole image and a SwiGLU, all without biases. 2D RoPE on adjacent
//!   pairs: the first half of each head turns with the patch row, the second half with the column. The two take turns in
//!   one list of frequencies.
//! - An RMS norm, a linear merge of 2x2 patches (channel-major), and the adapter `mm.1` -> GELU -> `mm.2`.
//! - One `[IMG_BREAK]` embedding after every row of the merged grid but the last (`[IMG_END]` follows that one).
//!
//! Image tokens are causal in the decoder and take plain sequential positions.

use crate::exec::EngineError;
use crate::vision::{dot, gelu_tanh, VisionEmbeds};
use crate::vision_gemma::{attention_bidir, req_f32, Lin};
use crate::vision_muse::{pixel_shuffle, projector_type, rope_pairs};
use crate::vision_qwen25::Block;
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const ROPE_BASE: f32 = 10000.0;
/// Patches per side of a merged token.
const MERGE: usize = 2;

pub struct PixtralVisionEncoder {
    g: Arc<GgufFile>,
    n_embd: usize,
    n_head: usize,
    eps: f32,
    patch: usize,
    /// Longest side of a picture in pixels.
    longest: usize,
    patch_w: Vec<f32>,
    pre_ln: Vec<f32>,
    blocks: Vec<Block>,
    merge_ln: Vec<f32>,
    merger: Lin,
    mm: [Lin; 2],
    img_break: Vec<f32>,
    mean: [f32; 3],
    std: [f32; 3],
}

impl PixtralVisionEncoder {
    pub fn is_pixtral(g: &GgufFile) -> bool {
        projector_type(g) == Some("pixtral")
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let bad = |m: String| EngineError::Unsupported(format!("pixtral vision: {m}"));
        if !Self::is_pixtral(&g) {
            return Err(bad("not a pixtral projector".into()));
        }
        let int = |k: &str| g.get_u64(&format!("clip.vision.{k}")).unwrap_or(0) as usize;
        let (n_embd, n_head, n_layer) = (int("embedding_length"), int("attention.head_count"), int("block_count"));
        let (patch, merge) = (int("patch_size"), int("spatial_merge_size"));
        if n_head == 0
            || n_embd == 0
            || !n_embd.is_multiple_of(n_head)
            || !(n_embd / n_head).is_multiple_of(4)
            || n_layer == 0
            || !(1..=64).contains(&patch)
            || merge != MERGE
        {
            return Err(bad(format!(
                "unsupported geometry (width {n_embd}, {n_head} heads, {n_layer} blocks, patch {patch}, merge {merge})"
            )));
        }
        // Older Pixtral files (Mistral Small 3.1) resize their pictures in another way.
        let longest = int("preproc_image_size");
        let resize = g.get_str("clip.vision.image_resize_algo").unwrap_or("none");
        if g.get_bool("clip.use_silu") != Some(true) || !(1..=16384).contains(&longest) || resize != "bicubic_opencv" {
            return Err(bad(format!(
                "only SiLU files with bicubic_opencv resizing are supported (resizing {resize}, longest side {longest})"
            )));
        }
        let vec = |name: &str, n: usize| -> Result<Vec<f32>, EngineError> {
            let v = req_f32(&g, name)?;
            if v.len() != n {
                return Err(bad(format!("{name} has {} values, expected {n}", v.len())));
            }
            Ok(v)
        };
        let lin = |name: &str, k: usize, m: Option<usize>| -> Result<Lin, EngineError> {
            let l = Lin::load(&g, name, false)?;
            l.check(name, k, m)?;
            Ok(l)
        };
        let blocks = (0..n_layer)
            .map(|i| {
                let p = |s: &str| format!("v.blk.{i}.{s}");
                let att = |s: &str| lin(&p(s), n_embd, Some(n_embd));
                let gate = lin(&p("ffn_gate"), n_embd, None)?;
                let ff = gate.out_width();
                Ok(Block {
                    ln1: vec(&p("ln1.weight"), n_embd)?,
                    qkv: [att("attn_q")?, att("attn_k")?, att("attn_v")?],
                    o: att("attn_out")?,
                    ln2: vec(&p("ln2.weight"), n_embd)?,
                    up: lin(&p("ffn_up"), n_embd, Some(ff))?,
                    down: lin(&p("ffn_down"), ff, Some(n_embd))?,
                    gate,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let mm1 = lin("mm.1", n_embd, None)?;
        let mm2 = lin("mm.2", mm1.out_width(), None)?;
        let three = |k: &str| match g.floats(&format!("clip.vision.{k}")) {
            Some(v) if v.len() == 3 => Ok([v[0] as f32, v[1] as f32, v[2] as f32]),
            _ => Err(bad(format!("no {k}"))),
        };
        let std = three("image_std")?;
        if std.iter().any(|s| *s <= 0.0) {
            return Err(bad("image_std".into()));
        }
        Ok(Self {
            n_embd,
            n_head,
            eps: g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5) as f32,
            patch,
            longest,
            patch_w: vec("v.patch_embd.weight", n_embd * 3 * patch * patch)?,
            pre_ln: vec("v.pre_ln.weight", n_embd)?,
            blocks,
            merge_ln: vec("mm.input_norm.weight", n_embd)?,
            merger: lin("mm.patch_merger", n_embd * MERGE * MERGE, Some(n_embd))?,
            img_break: vec("v.token_embd.img_break", mm2.out_width())?,
            mm: [mm1, mm2],
            mean: three("image_mean")?,
            std,
            g,
        })
    }

    /// Decoder width of the produced embeddings.
    pub fn n_out(&self) -> usize {
        self.mm[1].out_width()
    }

    /// Resizes and normalises interleaved RGB bytes; at most `max_tokens` embeddings (one at least), the row
    /// breaks included.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
        if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(EngineError::Unsupported("empty or malformed image".into()));
        }
        let (w2, h2) = fit_size(w, h, self.patch * MERGE, self.longest, max_tokens);
        let mut chw = resize_opencv(rgb, w, h, w2, h2);
        for (c, plane) in chw.chunks_mut(h2 * w2).enumerate() {
            plane.iter_mut().for_each(|v| *v = (*v / 255.0 - self.mean[c]) / self.std[c]);
        }
        Ok((chw, h2, w2))
    }

    fn embed(&self, chw: &[f32], h: usize, w: usize) -> Vec<f32> {
        let (p, gw) = (self.patch, w / self.patch);
        let taps = 3 * p * p;
        let mut hid = vec![0f32; h / p * gw * self.n_embd];
        hid.par_chunks_mut(self.n_embd).enumerate().for_each(|(t, out)| {
            let (py, px) = (t / gw, t % gw);
            let mut pixels = vec![0f32; taps];
            for (i, line) in pixels.chunks_mut(p).enumerate() {
                let (c, y) = (i / p, i % p);
                line.copy_from_slice(&chw[(c * h + py * p + y) * w + px * p..][..p]);
            }
            for (o, k) in out.iter_mut().zip(self.patch_w.chunks(taps)) {
                *o = dot(k, &pixels);
            }
        });
        hid
    }

    fn norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(w.len())
            .zip(x.par_chunks(w.len()))
            .for_each(|(o, x)| ocak_cpu::ops::rms_norm(x, w, o, self.eps));
        out
    }

    /// Encodes a planar `[3][h][w]` image as `preprocess` returns it.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let a = self.patch * MERGE;
        if h == 0 || w == 0 || !h.is_multiple_of(a) || !w.is_multiple_of(a) || chw.len() != 3 * h * w {
            return Err(EngineError::Unsupported(format!("image {w}x{h}: sides must be multiples of {a}")));
        }
        let (gh, gw) = (h / self.patch, w / self.patch);
        let (n, d, g) = (gh * gw, self.n_embd, &self.g);
        let hd = d / self.n_head;
        let scale = 1.0 / (hd as f32).sqrt();
        let turns = rope_table(gh, gw, hd);
        let add = |x: &mut [f32], y: &[f32]| x.par_iter_mut().zip(y).for_each(|(x, y)| *x += y);
        let mut hid = self.norm(&self.embed(chw, h, w), &self.pre_ln);
        for b in &self.blocks {
            let xn = self.norm(&hid, &b.ln1);
            let [mut q, mut k, v] = [0, 1, 2].map(|i| b.qkv[i].apply(g, &xn, n));
            rope_pairs(&mut q, d, hd, &turns);
            rope_pairs(&mut k, d, hd, &turns);
            let att = attention_bidir(&q, &k, &v, n, self.n_head, hd, scale);
            add(&mut hid, &b.o.apply(g, &att, n));
            let xn = self.norm(&hid, &b.ln2);
            let mut f = b.gate.apply(g, &xn, n);
            f.par_iter_mut()
                .zip(b.up.apply(g, &xn, n))
                .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            add(&mut hid, &b.down.apply(g, &f, n));
        }
        let x = pixel_shuffle(&self.norm(&hid, &self.merge_ln), gw, d, MERGE);
        let (oh, ow) = (gh / MERGE, gw / MERGE);
        let mut f = self.mm[0].apply(g, &self.merger.apply(g, &x, oh * ow), oh * ow);
        f.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let rows = self.mm[1].apply(g, &f, oh * ow);
        // 1.8 GB beside a decoder that may fill the RAM, and the server keeps the result of each picture.
        g.release_pages();
        Ok(VisionEmbeds::new((oh, ow), with_breaks(&rows, ow, &self.img_break), Vec::new()))
    }
}

/// Per patch, `head_dim / 2` (cos, sin) pairs: the row half, then the column half. Of the `head_dim / 2` frequencies of a
/// plain RoPE the rows get the even ones and the columns the odd ones.
fn rope_table(gh: usize, gw: usize, hd: usize) -> Vec<(f32, f32)> {
    let freq: Vec<f32> = (0..hd / 2).map(|i| ROPE_BASE.powf(-2.0 * i as f32 / hd as f32)).collect();
    let mut out = Vec::with_capacity(gh * gw * hd / 2);
    for t in 0..gh * gw {
        for (half, at) in [t / gw, t % gw].into_iter().enumerate() {
            out.extend(freq.iter().skip(half).step_by(2).map(|f| {
                let (s, c) = (at as f32 * f).sin_cos();
                (c, s)
            }));
        }
    }
    out
}

/// The merged rows in reading order, with `brk` after every `ow` of them but the last.
fn with_breaks(rows: &[f32], ow: usize, brk: &[f32]) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(rows.len() / brk.len() + rows.len() / brk.len() / ow);
    for line in rows.chunks(ow * brk.len()) {
        if !out.is_empty() {
            out.push(brk.to_vec());
        }
        out.extend(line.chunks(brk.len()).map(<[f32]>::to_vec));
    }
    out
}

/// The `(width, height)` of a picture for the encoder: the longest side brought down to `longest`, both sides rounded up to
/// cells of `align` pixels, and scaled down further when cells and row breaks are more than `max_tokens`.
fn fit_size(w: usize, h: usize, align: usize, longest: usize, max_tokens: usize) -> (usize, usize) {
    let ratio = (w.max(h) as f64 / longest as f64).max(1.0);
    let (w, h) = (
        (w as f64 / ratio).round_ties_even().max(1.0),
        (h as f64 / ratio).round_ties_even().max(1.0),
    );
    let (a, max_tokens) = (align as f64, max_tokens.max(1));
    let tokens = |gw: usize, gh: usize| gh * (gw + 1) - 1;
    let (mut gw, mut gh) = ((w / a).ceil() as usize, (h / a).ceil() as usize);
    let mut cells = max_tokens;
    while tokens(gw, gh) > max_tokens && cells > 0 {
        let beta = (w * h / (cells as f64 * a * a)).sqrt();
        (gw, gh) = (((w / beta / a) as usize).max(1), ((h / beta / a) as usize).max(1));
        // A very thin picture is one cell wide after rounding: shorten its long side.
        if gw > gh {
            gw = gw.min((cells / gh).max(1));
        } else {
            gh = gh.min((cells / gw).max(1));
        }
        cells -= 1;
    }
    (gw * align, gh * align)
}

/// OpenCV's `INTER_CUBIC` on floats: four taps per axis (a = -0.75) also when shrinking, edges repeated, values neither
/// rounded nor clamped. Interleaved bytes in, planar `[3][h2][w2]` out.
fn resize_opencv(rgb: &[u8], w: usize, h: usize, w2: usize, h2: usize) -> Vec<f32> {
    let taps = |from: usize, to: usize| -> Vec<[(usize, f32); 4]> {
        const A: f32 = -0.75;
        let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
        (0..to)
            .map(|i| {
                let at = ((i as f64 + 0.5) * (from as f64 / to as f64) - 0.5) as f32;
                let x = at - at.floor();
                let (a, b, c) = (far(1.0 + x), near(x), near(1.0 - x));
                let k = [a, b, c, 1.0 - a - b - c];
                std::array::from_fn(|j| ((at.floor() as i64 + j as i64 - 1).clamp(0, from as i64 - 1) as usize, k[j]))
            })
            .collect()
    };
    let (cols, rows) = (taps(w, w2), taps(h, h2));
    let mut out = vec![0f32; 3 * h2 * w2];
    out.par_chunks_mut(w2).enumerate().for_each(|(i, line)| {
        let (c, y) = (i / h2, i % h2);
        for (o, col) in line.iter_mut().zip(&cols) {
            let across = |sy: usize| col.iter().map(|&(sx, k)| rgb[(sy * w + sx) * 3 + c] as f32 * k).sum::<f32>();
            *o = rows[y].iter().map(|&(sy, k)| across(sy) * k).sum();
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_hold_the_token_limit() {
        let fit = |w, h, max| fit_size(w, h, 28, 1540, max);
        assert_eq!(fit(1540, 1540, 4096), (1540, 1540));
        // Sides round up; the long one is brought down to 1540 first.
        assert_eq!(fit(1000, 400, 4096), (1008, 420));
        assert_eq!(fit(3000, 2000, 4096), (1540, 1036));
        assert_eq!(fit(1, 1, 512), (28, 28));
        assert_eq!(fit(10, 9000, 512), (28, 1540));
        // Over the limit: 35 x 14 cells and 13 breaks, not 36 x 15 and 14.
        assert_eq!(fit(1000, 400, 512), (980, 392));
        assert_eq!(fit(3000, 3000, 0), (28, 28));
        for max in [1, 2, 8, 40, 512] {
            for (w, h) in [(1, 1), (28, 16000), (16000, 28), (640, 640), (3000, 2000), (700, 1900), (1540, 29)] {
                let (w2, h2) = fit(w, h, max);
                let (gw, gh) = (w2 / 28, h2 / 28);
                assert!(gw > 0 && gh > 0 && gw * gh + gh - 1 <= max, "{w}x{h} at {max}: {gw}x{gh}");
            }
        }
    }

    #[test]
    fn breaks_end_every_row_but_the_last() {
        let first = |rows: &[f32], ow: usize| with_breaks(rows, ow, &[-1.0, -2.0]).iter().map(|r| r[0]).collect::<Vec<_>>();
        let rows: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(first(&rows, 3), [0.0, 2.0, 4.0, -1.0, 6.0, 8.0, 10.0]);
        assert_eq!(first(&rows, 1), [0.0, -1.0, 2.0, -1.0, 4.0, -1.0, 6.0, -1.0, 8.0, -1.0, 10.0]);
        assert_eq!(first(&rows, 6), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    }

    #[test]
    fn rows_and_columns_turn_at_interleaved_frequencies() {
        // Heads of 8: the frequencies are 1, 0.1, 0.01 and 0.001. Patch (1, 2) of a 2 x 3 grid turns by 1 * (1, 0.01) for
        // its row and by 2 * (0.1, 0.001) for its column.
        let tab = rope_table(2, 3, 8);
        let mut x = [1.0f32, 0.0].repeat(6 * 4);
        rope_pairs(&mut x, 8, 8, &tab);
        for (pair, angle) in x[5 * 8..].chunks(2).zip([1.0f32, 0.01, 0.2, 0.002]) {
            assert!(
                (pair[0] - angle.cos()).abs() < 1e-6 && (pair[1] - angle.sin()).abs() < 1e-6,
                "{pair:?} {angle}"
            );
        }
        assert_eq!(x[..8], [1.0, 0.0].repeat(4));
    }

    #[test]
    fn resizes_like_opencv() {
        let rgb: Vec<u8> = (0..5 * 7 * 3)
            .map(|i| ((i / 3 % 7 * 37 + i / 21 * 59 + i % 3 * 83) % 256) as u8)
            .collect();
        // First, last and middle pixel of `cv2.resize(float32 picture, (w, h), interpolation=cv2.INTER_CUBIC)`.
        let smaller = [
            [26.190342, 108.25284, 172.24588],
            [175.80965, 146.61057, 65.33745],
            [30.607422, 86.85742, 169.85742],
        ];
        let larger = [
            [-8.48464, 74.515366, 155.58365],
            [210.48466, -9.020682, 120.484634],
            [109.697174, 72.10936, 193.5865],
        ];
        for (w, h, want) in [(4, 3, smaller), (10, 8, larger)] {
            let out = resize_opencv(&rgb, 7, 5, w, h);
            for (at, want) in [0, w * h - 1, h / 2 * w + w / 2].into_iter().zip(want) {
                for c in 0..3 {
                    assert!(
                        (out[c * w * h + at] - want[c]).abs() < 1e-3,
                        "{w}x{h} pixel {at} channel {c}: {}",
                        out[c * w * h + at]
                    );
                }
            }
        }
    }
}
