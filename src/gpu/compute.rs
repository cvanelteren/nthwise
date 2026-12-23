//! An integer-only wgpu compute pass with Structure-of-Arrays (SoA) storage
//! buffers, 32-lane warp-width workgroups (with hardware subgroup reductions
//! when available), and single-submission multi-signal batching.
//! A host-side u64 reduction avoids atomic overflow.

use super::Matches;
use std::sync::Mutex;
use wgpu::{Buffer, BufferUsages as Usage, Device, DeviceType};

// Serialize Vulkan/Metal instance enumeration and device creation across
// threads; some Linux Vulkan ICDs are not reentrant during concurrent init.
static INIT_LOCK: Mutex<()> = Mutex::new(());

fn adapters() -> Vec<wgpu::Adapter> {
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL;
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let mut list = instance.enumerate_adapters(backends);
    list.retain(|a| {
        matches!(
            a.get_info().device_type,
            DeviceType::DiscreteGpu | DeviceType::IntegratedGpu
        )
    });
    list.sort_by_key(|a| a.get_info().device_type != DeviceType::DiscreteGpu);
    list
}

/// Names of the hardware adapters usable with this build.
pub fn devices() -> Vec<String> {
    let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    adapters().iter().map(|a| a.get_info().name).collect()
}

pub(super) struct Engine {
    pub name: String,
    device: Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    buffers: Option<Buffers>,
    batch_staging: BatchStaging,
}

#[derive(Default)]
struct BatchStaging {
    q_range: Vec<[u32; 2]>,
    q_y: Vec<[u32; 2]>,
    q_z: Vec<[u32; 2]>,
    cand_y: Vec<u32>,
    cand_z: Vec<u32>,
}

// wgpu otherwise panics on uncaptured validation and allocation errors.
// Each counter owns its device and submits work exclusively.
fn checked<T>(device: &Device, build: impl FnOnce() -> T) -> Result<T, String> {
    use wgpu::ErrorFilter::*;
    let filters = [Internal, OutOfMemory, Validation];
    for filter in filters {
        device.push_error_scope(filter);
    }
    let value = build();
    let mut error = None;
    for _ in filters {
        error = error.or(pollster::block_on(device.pop_error_scope()));
    }
    match error {
        Some(e) => Err(e.to_string()),
        None => Ok(value),
    }
}

fn build_pipeline(device: &Device, label: &str, wgsl: &str) -> Result<wgpu::ComputePipeline, String> {
    checked(device, || {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("count template matches"),
            layout: None,
            module: &module,
            entry_point: Some("count"),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}

#[inline]
fn sum_u32_to_u64(slice: &[u32]) -> u64 {
    const W: usize = 8;
    let mut acc = [0u64; W];
    let chunks = slice.chunks_exact(W);
    let rem = chunks.remainder();
    for c in chunks {
        for k in 0..W {
            acc[k] += u64::from(c[k]);
        }
    }
    let mut total: u64 = acc.iter().sum();
    for &v in rem {
        total += u64::from(v);
    }
    total
}

impl Engine {
    pub fn new(name: Option<&str>) -> Result<Self, String> {
        let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let adapter = adapters()
            .into_iter()
            .find(|a| name.is_none_or(|s| a.get_info().name == s))
            .ok_or("No matching Vulkan or Metal GPU. Use devices() to list available hardware")?;
        let has_subgroup = adapter.features().contains(wgpu::Features::SUBGROUP)
            && adapter.limits().min_subgroup_size >= 32;
        let required_features = if has_subgroup {
            wgpu::Features::SUBGROUP
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
        }))
        .map_err(|e| e.to_string())?;

        // Prefer hardware subgroupAdd when supported and validated, falling back
        // seamlessly to the portable 32-lane workgroup shared-memory reduction.
        let pipeline = if has_subgroup {
            build_pipeline(&device, "rank comparisons (subgroup)", include_str!("count_subgroup.wgsl"))
                .or_else(|_| {
                    build_pipeline(&device, "rank comparisons", include_str!("count.wgsl"))
                })?
        } else {
            build_pipeline(&device, "rank comparisons", include_str!("count.wgsl"))?
        };

        Ok(Self {
            name: adapter.get_info().name,
            device,
            queue,
            pipeline,
            buffers: None,
            batch_staging: BatchStaging::default(),
        })
    }

    fn max_elements(&self) -> usize {
        // Largest per-element binding is vec2<u32> (8 bytes), and the single
        // readback buffer packs both out_short and out_long (2 * 4 = 8 bytes/el).
        let storage_limit = self.device.limits().max_storage_buffer_binding_size as usize;
        let buffer_limit = self.device.limits().max_buffer_size as usize;
        (storage_limit.min(buffer_limit)) / size_of::<[u32; 2]>()
    }

    pub fn check_size(&self, n: usize) -> Result<(), String> {
        if n > self.max_elements() {
            return Err("The template count exceeds this device's storage buffer limit".into());
        }
        Ok(())
    }

    fn ensure_buffers(&mut self, n: usize) -> Result<(), String> {
        if self.buffers.as_ref().is_none_or(|b| b.capacity < n) {
            let max_el = self.max_elements();
            let capacity = n.next_power_of_two().min(max_el);
            self.buffers = Some(checked(&self.device, || {
                Buffers::new(&self.device, capacity)
            })?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_soa(
        &mut self,
        q_range: &[[u32; 2]],
        q_y: &[[u32; 2]],
        q_z: &[[u32; 2]],
        cand_y: &[u32],
        cand_z: &[u32],
        slices: &[(usize, usize)],
    ) -> Result<Vec<(u64, u64)>, String> {
        let n = q_range.len();
        debug_assert_eq!(q_y.len(), n);
        debug_assert_eq!(q_z.len(), n);
        debug_assert_eq!(cand_y.len(), n);
        debug_assert_eq!(cand_z.len(), n);
        if n == 0 {
            return Ok(vec![(0, 0); slices.len()]);
        }
        self.check_size(n)?;
        self.ensure_buffers(n)?;

        let vec2_bytes = (n * size_of::<[u32; 2]>()) as u64;
        let u32_bytes = (n * size_of::<u32>()) as u64;
        let readback_bytes = 2 * u32_bytes;

        {
            let buffers = self.buffers.as_ref().unwrap();
            checked(&self.device, || {
                self.queue
                    .write_buffer(&buffers.q_range, 0, bytemuck::cast_slice(q_range));
                self.queue
                    .write_buffer(&buffers.q_y, 0, bytemuck::cast_slice(q_y));
                self.queue
                    .write_buffer(&buffers.q_z, 0, bytemuck::cast_slice(q_z));
                self.queue
                    .write_buffer(&buffers.cand_y, 0, bytemuck::cast_slice(cand_y));
                self.queue
                    .write_buffer(&buffers.cand_z, 0, bytemuck::cast_slice(cand_z));

                let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.pipeline.get_bind_group_layout(0),
                    // Bind only the valid prefix. arrayLength in WGSL must reflect
                    // the current input when we reuse a larger allocation.
                    entries: &[
                        binding(0, &buffers.q_range, vec2_bytes),
                        binding(1, &buffers.q_y, vec2_bytes),
                        binding(2, &buffers.q_z, vec2_bytes),
                        binding(3, &buffers.cand_y, u32_bytes),
                        binding(4, &buffers.cand_z, u32_bytes),
                        binding(5, &buffers.out_short, u32_bytes),
                        binding(6, &buffers.out_long, u32_bytes),
                    ],
                });
                let mut encoder = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &bindings, &[]);
                    let max_width = self.device.limits().max_compute_workgroups_per_dimension;
                    let rows = (n as u32).div_ceil(max_width);
                    pass.dispatch_workgroups((n as u32).div_ceil(rows), rows, 1);
                }
                encoder.copy_buffer_to_buffer(&buffers.out_short, 0, &buffers.readback, 0, u32_bytes);
                encoder.copy_buffer_to_buffer(
                    &buffers.out_long,
                    0,
                    &buffers.readback,
                    u32_bytes,
                    u32_bytes,
                );
                self.queue.submit([encoder.finish()])
            })?;
        }

        let poll_res = {
            let buffers = self.buffers.as_ref().unwrap();
            let slice = buffers.readback.slice(..readback_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |status| {
                let _ = tx.send(status);
            });
            self.device
                .poll(wgpu::PollType::wait())
                .map_err(|e| e.to_string())
                .and_then(|_| rx.recv().map_err(|e| e.to_string()))
                .and_then(|r| r.map_err(|e| e.to_string()))
                .map(|()| {
                    let data = slice.get_mapped_range();
                    let all_counts: &[u32] = bytemuck::cast_slice(&data);
                    let (short_all, long_all) = all_counts.split_at(n);
                    slices
                        .iter()
                        .map(|&(start, end)| {
                            (
                                sum_u32_to_u64(&short_all[start..end]),
                                sum_u32_to_u64(&long_all[start..end]),
                            )
                        })
                        .collect::<Vec<_>>()
                })
        };
        match poll_res {
            Ok(totals) => {
                self.buffers.as_ref().unwrap().readback.unmap();
                Ok(totals)
            }
            Err(err) => {
                self.buffers = None;
                Err(err)
            }
        }
    }

    pub fn count(&mut self, input: &Matches) -> Result<(u64, u64), String> {
        let n = input.len();
        let res = self.dispatch_soa(
            &input.q_range,
            &input.q_y,
            &input.q_z,
            &input.cand_y,
            &input.cand_z,
            &[(0, n)],
        )?;
        Ok(res[0])
    }

    /// Count multiple signals in minimal GPU submissions by packing their SoA
    /// query/candidate streams into contiguous chunks that fit device limits.
    pub fn count_batch(&mut self, inputs: &[Matches]) -> Result<Vec<(u64, u64)>, String> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        if inputs.len() == 1 {
            return Ok(vec![self.count(&inputs[0])?]);
        }

        let max_el = self.max_elements();
        for inp in inputs {
            self.check_size(inp.len())?;
        }

        let mut results = Vec::with_capacity(inputs.len());
        let mut cursor = 0;
        let mut slices = Vec::new();
        while cursor < inputs.len() {
            let mut chunk_end = cursor;
            let mut total_n = 0usize;
            while chunk_end < inputs.len() {
                let len = inputs[chunk_end].len();
                if chunk_end > cursor && total_n.saturating_add(len) > max_el {
                    break;
                }
                // Also ensure u32 candidate offsets never overflow.
                if chunk_end > cursor && total_n.saturating_add(len) > u32::MAX as usize {
                    break;
                }
                total_n += len;
                chunk_end += 1;
            }

            if chunk_end - cursor == 1 {
                results.push(self.count(&inputs[cursor])?);
                cursor = chunk_end;
                continue;
            }

            let mut staging = std::mem::take(&mut self.batch_staging);
            staging.q_range.clear();
            staging.q_y.clear();
            staging.q_z.clear();
            staging.cand_y.clear();
            staging.cand_z.clear();
            staging.q_range.reserve(total_n);
            staging.q_y.reserve(total_n);
            staging.q_z.reserve(total_n);
            staging.cand_y.reserve(total_n);
            staging.cand_z.reserve(total_n);
            slices.clear();

            let mut offset = 0usize;
            for inp in &inputs[cursor..chunk_end] {
                let base = offset as u32;
                let len = inp.len();
                staging
                    .q_range
                    .extend(inp.q_range.iter().map(|&[s, e]| [s + base, e + base]));
                staging.q_y.extend_from_slice(&inp.q_y);
                staging.q_z.extend_from_slice(&inp.q_z);
                staging.cand_y.extend_from_slice(&inp.cand_y);
                staging.cand_z.extend_from_slice(&inp.cand_z);
                slices.push((offset, offset + len));
                offset += len;
            }

            let chunk_res = self.dispatch_soa(
                &staging.q_range,
                &staging.q_y,
                &staging.q_z,
                &staging.cand_y,
                &staging.cand_z,
                &slices,
            );
            self.batch_staging = staging;
            results.extend(chunk_res?);
            cursor = chunk_end;
        }
        Ok(results)
    }
}

fn binding(binding: u32, buffer: &Buffer, size: u64) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset: 0,
            size: wgpu::BufferSize::new(size),
        }),
    }
}

struct Buffers {
    capacity: usize,
    q_range: Buffer,
    q_y: Buffer,
    q_z: Buffer,
    cand_y: Buffer,
    cand_z: Buffer,
    out_short: Buffer,
    out_long: Buffer,
    readback: Buffer,
}

impl Buffers {
    fn new(device: &Device, capacity: usize) -> Self {
        let make = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let u32_bytes = (capacity * size_of::<u32>()) as u64;
        let vec2_bytes = (capacity * size_of::<[u32; 2]>()) as u64;
        let input = Usage::STORAGE | Usage::COPY_DST;
        let output = Usage::STORAGE | Usage::COPY_SRC;
        Self {
            capacity,
            q_range: make(vec2_bytes, input),
            q_y: make(vec2_bytes, input),
            q_z: make(vec2_bytes, input),
            cand_y: make(u32_bytes, input),
            cand_z: make(u32_bytes, input),
            out_short: make(u32_bytes, output),
            out_long: make(u32_bytes, output),
            readback: make(2 * u32_bytes, Usage::MAP_READ | Usage::COPY_DST),
        }
    }
}
