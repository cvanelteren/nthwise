//! An integer-only wgpu compute pass. Each workgroup emits two u32
//! counts for one query. A host-side u64 reduction avoids atomic overflow.

use super::Matches;
use wgpu::{Buffer, BufferUsages as Usage, Device, DeviceType};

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
    adapters().iter().map(|a| a.get_info().name).collect()
}

pub(super) struct Engine {
    pub name: String,
    device: Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    buffers: Option<Buffers>,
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

impl Engine {
    pub fn new(name: Option<&str>) -> Result<Self, String> {
        let adapter = adapters()
            .into_iter()
            .find(|a| name.is_none_or(|s| a.get_info().name == s))
            .ok_or("No matching Vulkan or Metal GPU. Use devices() to list available hardware")?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))
            .map_err(|e| e.to_string())?;
        let pipeline = checked(&device, || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("rank comparisons"),
                source: wgpu::ShaderSource::Wgsl(include_str!("count.wgsl").into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("count template matches"),
                layout: None,
                module: &module,
                entry_point: Some("count"),
                compilation_options: Default::default(),
                cache: None,
            })
        })?;
        Ok(Self {
            name: adapter.get_info().name,
            device,
            queue,
            pipeline,
            buffers: None,
        })
    }

    pub fn check_size(&self, n: usize) -> Result<(), String> {
        let limit = self.device.limits().max_storage_buffer_binding_size as usize;
        if n > limit / size_of::<[u32; 6]>() {
            return Err("The template count exceeds this device's storage buffer limit".into());
        }
        Ok(())
    }

    pub fn count(&mut self, input: &Matches) -> Result<(u64, u64), String> {
        let n = input.queries.len();
        debug_assert_eq!(input.candidates.len(), n);
        self.check_size(n)?;
        if self.buffers.as_ref().is_none_or(|b| b.capacity < n) {
            let limit = self.device.limits().max_storage_buffer_binding_size as usize;
            let capacity = n.next_power_of_two().min(limit / size_of::<[u32; 6]>());
            self.buffers = Some(checked(&self.device, || {
                Buffers::new(&self.device, capacity)
            })?);
        }
        let buffers = self.buffers.as_ref().unwrap();
        let size = (n * size_of::<[u32; 2]>()) as u64;
        checked(&self.device, || {
            self.queue
                .write_buffer(&buffers.queries, 0, bytemuck::cast_slice(&input.queries));
            self.queue
                .write_buffer(&buffers.points, 0, bytemuck::cast_slice(&input.candidates));
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipeline.get_bind_group_layout(0),
                // Bind only the valid prefix. arrayLength in WGSL must reflect
                // the current input when we reuse a larger allocation.
                entries: &[
                    binding(0, &buffers.queries, 3 * size),
                    binding(1, &buffers.points, size),
                    binding(2, &buffers.results, size),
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
            encoder.copy_buffer_to_buffer(&buffers.results, 0, &buffers.readback, 0, size);
            self.queue.submit([encoder.finish()])
        })?;
        let poll_res = {
            let buffers = self.buffers.as_ref().unwrap();
            let slice = buffers.readback.slice(..size);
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
                    let counts: &[[u32; 2]] = bytemuck::cast_slice(&data);
                    counts.iter().fold((0, 0), |(a, b), &[x, y]| {
                        (a + u64::from(x), b + u64::from(y))
                    })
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
    queries: Buffer,
    points: Buffer,
    results: Buffer,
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
        let bytes = (capacity * size_of::<[u32; 2]>()) as u64;
        let input = Usage::STORAGE | Usage::COPY_DST;
        Self {
            capacity,
            queries: make(3 * bytes, input),
            points: make(bytes, input),
            results: make(bytes, Usage::STORAGE | Usage::COPY_SRC),
            readback: make(bytes, Usage::MAP_READ | Usage::COPY_DST),
        }
    }
}
