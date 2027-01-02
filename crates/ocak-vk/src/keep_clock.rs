//! Keeps the GPU at work while the main queue waits for the CPU or the disk. AMD cards lower their clock when the work comes in
//! short pieces (every layer waits for the SSD: an RX 6900 XT on Windows 2400 -> 500 MHz, an RX 6700 XT on Linux about the
//! same), and then every piece takes longer. One workgroup of a small copy on a compute queue of its own is enough to hold it.

use crate::*;
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Bytes of each of the two buffers the copy goes between.
const BYTES: u64 = 1 << 20;
/// Copies per submit, and the pause after each, which saves a few watts.
const COPIES: usize = 16;
const PAUSE: Duration = Duration::from_micros(500);

struct Shared {
    /// Until when to keep the card at work, and whether the context is going away.
    state: Mutex<(Instant, bool)>,
    wake: Condvar,
    /// Submits that ended.
    jobs: AtomicU64,
}

pub(crate) struct KeepClock {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    device: ash::Device,
    pool: vk::CommandPool,
    fence: vk::Fence,
    bufs: [(vk::Buffer, vk::DeviceMemory); 2],
}

impl KeepClock {
    /// `queue` must be used by nothing else.
    pub(crate) unsafe fn new(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        push_desc: &ash::khr::push_descriptor::Device,
        pipe: &PipelineBundle,
        queue: vk::Queue,
        family: u32,
    ) -> Result<Self, VkError> {
        let mut k = Self {
            shared: Arc::new(Shared {
                state: Mutex::new((Instant::now(), false)),
                wake: Condvar::new(),
                jobs: AtomicU64::new(0),
            }),
            thread: None,
            device: device.clone(),
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            bufs: [(vk::Buffer::null(), vk::DeviceMemory::null()); 2],
        };
        // What exists so far is freed by `drop` when a later step fails.
        for b in &mut k.bufs {
            *b = alloc_raw_buffer(
                device,
                mem_props,
                BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                &[],
            )?;
        }
        k.pool = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)?;
        k.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let cmd = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(k.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        let infos = k
            .bufs
            .map(|(b, _)| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]);
        let writes = [0, 1].map(|i| {
            vk::WriteDescriptorSet::default()
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[i])
        });
        push_desc.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &writes);
        let pc = [0u32, 0, (BYTES / 16) as u32];
        device.cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
        let again = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        for _ in 0..COPIES {
            device.cmd_dispatch(cmd, 1, 1, 1);
            device.cmd_pipeline_barrier(cmd, stage, stage, vk::DependencyFlags::empty(), &again, &[], &[]);
        }
        device.end_command_buffer(cmd)?;

        let (dev, fence, shared) = (device.clone(), k.fence, k.shared.clone());
        k.thread = std::thread::Builder::new()
            .name("ocak-keep-clock".into())
            .spawn(move || loop {
                {
                    let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                    while !st.1 && Instant::now() >= st.0 {
                        st = shared.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    if st.1 {
                        return;
                    }
                }
                let (cmds, fences) = ([cmd], [fence]);
                let si = [vk::SubmitInfo::default().command_buffers(&cmds)];
                let done = dev
                    .queue_submit(queue, &si, fence)
                    .and_then(|_| dev.wait_for_fences(&fences, true, u64::MAX))
                    .and_then(|_| dev.reset_fences(&fences));
                if let Err(e) = done {
                    eprintln!("ocak: the GPU clock is no longer held: {e}");
                    return;
                }
                shared.jobs.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(PAUSE);
            })
            .inspect_err(|e| eprintln!("ocak: the GPU clock is not held: {e}"))
            .ok();
        Ok(k)
    }

    #[cfg(test)]
    pub(crate) fn jobs(&self) -> u64 {
        self.shared.jobs.load(Ordering::Relaxed)
    }

    pub(crate) fn hold(&self, time: Duration) {
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let idle = now >= st.0;
        st.0 = st.0.max(now + time);
        drop(st);
        if idle {
            self.shared.wake.notify_one();
        }
    }
}

impl Drop for KeepClock {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.shared.wake.notify_one();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        unsafe {
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.pool, None);
            for (b, m) in self.bufs {
                self.device.destroy_buffer(b, None);
                self.device.free_memory(m, None);
            }
        }
    }
}

impl VkContext {
    /// Keeps the GPU at work for `time` from now on (see `keep_clock`), for callers that make it wait for the CPU or the
    /// disk between short pieces of work. Repeated calls extend it. No-op unless
    /// `OCAK_VK_KEEP_CLOCK` is on and the device has a compute queue to spare.
    pub fn hold_clock(&self, time: Duration) {
        let (Some((queue, family)), Some(pd)) = (self.spare_queue, &self.push_desc) else {
            return;
        };
        let keep = self.keep_clock.get_or_init(|| unsafe {
            KeepClock::new(&self.device, &self.mem_props, pd, &self.pipelines.copy_v4, queue, family)
                .inspect_err(|e| eprintln!("ocak: the GPU clock is not held: {e}"))
                .ok()
        });
        if let Some(k) = keep {
            k.hold(time);
        }
    }
}
