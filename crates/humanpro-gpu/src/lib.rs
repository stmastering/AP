//! WGPU compute backend for HumanPro's non-destructive develop stages.
//!
//! The compute pipeline follows RapidRAW's GPU-first render architecture and
//! ports its per-pixel color processing to HumanPro's recipe model.
use bytemuck::{Pod, Zeroable};
use humanpro_core::{EditState, curve_lut};
use humanpro_imaging::{LinearPixelBuffer, PixelBuffer};
use std::sync::{mpsc, Arc};
use wgpu::util::DeviceExt;

const PIXELS_PER_BATCH: usize = 1_000_000;
const WORKGROUP_SIZE: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DevelopParams {
    dims: [u32; 4],
    tone: [f32; 4],
    tone2: [f32; 4],
    white_balance: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearDevelopParams {
    dims: [u32; 4],
    exposure: [f32; 4],
}

pub struct GpuDevelopEngine {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    linear_pipeline: wgpu::ComputePipeline,
    linear_bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl GpuDevelopEngine {
    /// Reuse eframe's active WGPU device and queue; no second GPU instance is created.
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue, adapter_name: String) -> Self {
        Self::from_shared_device(Arc::new(device), Arc::new(queue), adapter_name)
    }

    /// Build the develop pipelines on a device owned by the application runtime.
    pub fn from_shared_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HumanPro Develop WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("develop.wgsl").into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HumanPro Develop Bind Group Layout"),
            entries: &[
                storage_layout_entry(0, true),
                storage_layout_entry(1, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_layout_entry(3, true),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HumanPro Develop Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("HumanPro Develop Compute Pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let linear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HumanPro Linear Develop WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("linear_develop.wgsl").into()),
        });
        let linear_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HumanPro Linear Develop Bind Group Layout"),
            entries: &[
                storage_layout_entry(0, true),
                storage_layout_entry(1, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let linear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HumanPro Linear Develop Pipeline Layout"),
            bind_group_layouts: &[&linear_bind_group_layout],
            push_constant_ranges: &[],
        });
        let linear_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("HumanPro Linear Develop Compute Pipeline"),
            layout: Some(&linear_layout),
            module: &linear_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { device, queue, pipeline, bind_group_layout, linear_pipeline, linear_bind_group_layout, adapter_name }
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Apply exposure directly to scene-linear float pixels. No display clamp,
    /// gamma encoding, or RGB8 quantization occurs in this render stage.
    pub fn render_linear_exposure(
        &self,
        source: &LinearPixelBuffer,
        exposure_ev: f32,
    ) -> Result<LinearPixelBuffer, String> {
        if source.channels != 3 {
            return Err("Linear GPU develop currently expects packed RGB f32 pixels".into());
        }
        let pixel_count = (source.width as usize).checked_mul(source.height as usize)
            .ok_or_else(|| "Image dimensions overflow".to_string())?;
        let expected = pixel_count.checked_mul(3)
            .ok_or_else(|| "Linear RGB buffer dimensions overflow".to_string())?;
        if source.data.len() != expected {
            return Err("Linear RGB buffer length does not match image dimensions".into());
        }
        if !exposure_ev.is_finite() {
            return Err("Exposure must be a finite number".into());
        }

        let gain = 2.0_f32.powf(exposure_ev.clamp(-20.0, 20.0));
        let mut output = Vec::with_capacity(expected);
        for pixel_batch in source.data.chunks(PIXELS_PER_BATCH * 3) {
            let count = pixel_batch.len() / 3;
            let packed: Vec<[f32; 4]> = pixel_batch.as_chunks::<3>().0.iter()
                .map(|pixel| [pixel[0], pixel[1], pixel[2], 1.0])
                .collect();
            let params = LinearDevelopParams {
                dims: [count as u32, 0, 0, 0],
                exposure: [gain, 0.0, 0.0, 0.0],
            };
            let source_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("HumanPro Linear Develop Input"),
                contents: bytemuck::cast_slice(&packed),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let output_size = (count * std::mem::size_of::<[f32; 4]>()) as u64;
            let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HumanPro Linear Develop Output"),
                size: output_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let uniform_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("HumanPro Linear Develop Parameters"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HumanPro Linear Develop Readback"),
                size: output_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("HumanPro Linear Develop Bind Group"),
                layout: &self.linear_bind_group_layout,
                entries: &[
                    buffer_entry(0, &source_buffer),
                    buffer_entry(1, &output_buffer),
                    buffer_entry(2, &uniform_buffer),
                ],
            });
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("HumanPro Linear Develop Encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("HumanPro Linear Develop Pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.linear_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((count as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_size);
            self.queue.submit(Some(encoder.finish()));

            let slice = readback.slice(..);
            let (sender, receiver) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| { let _ = sender.send(result); });
            self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            }).map_err(|error| format!("Linear GPU readback poll failed: {error}"))?;
            receiver.recv().map_err(|error| format!("Linear GPU readback channel failed: {error}"))?
                .map_err(|error| format!("Linear GPU readback mapping failed: {error}"))?;
            {
                let mapped = slice.get_mapped_range();
                for pixel in bytemuck::cast_slice::<u8, [f32; 4]>(&mapped) {
                    output.extend_from_slice(&pixel[..3]);
                }
            }
            readback.unmap();
        }
        LinearPixelBuffer::new(source.width, source.height, 3, output)
            .map_err(|error| error.to_string())
    }

    pub fn render_color_transform(&self, source: &PixelBuffer, edits: &EditState) -> Result<PixelBuffer, String> {
        self.render_stage(source, edits, 0)
    }

    pub fn render_color_look(&self, source: &PixelBuffer, edits: &EditState) -> Result<PixelBuffer, String> {
        self.render_stage(source, edits, 1)
    }

    fn render_stage(&self, source: &PixelBuffer, edits: &EditState, stage: u32) -> Result<PixelBuffer, String> {
        if source.channels != 3 {
            return Err("GPU develop currently expects packed RGB8 pixels".into());
        }
        let pixel_count = (source.width as usize).checked_mul(source.height as usize)
            .ok_or_else(|| "Image dimensions overflow".to_string())?;
        if source.data.len() != pixel_count * 3 {
            return Err("RGB buffer length does not match image dimensions".into());
        }

        let exposure = 2.0_f32.powf(edits.exposure_ev.clamp(-10.0, 10.0));
        let kelvin = edits.temperature.clamp(2000.0, 50000.0);
        let warmth = (if kelvin >= 6500.0 {
            (kelvin / 6500.0).ln() / (50000.0_f32 / 6500.0).ln()
        } else {
            -(6500.0_f32 / kelvin).ln() / (6500.0_f32 / 2000.0).ln()
        }).clamp(-1.0, 1.0);
        let tint = (edits.tint / 150.0).clamp(-1.0, 1.0);
        let params = DevelopParams {
            dims: [0, stage, 0, 0],
            tone: [
                exposure,
                1.0 + edits.contrast.clamp(-100.0, 100.0) / 100.0,
                edits.highlights / 100.0,
                edits.shadows / 100.0,
            ],
            tone2: [edits.whites / 100.0, edits.blacks / 100.0, 0.0, 0.0],
            white_balance: [
                1.0 + warmth * 0.22,
                1.0 - tint * 0.10,
                1.0 - warmth * 0.22,
                0.0,
            ],
            color: [edits.saturation, edits.vibrance, edits.hue.clamp(-180.0, 180.0), 0.0],
        };

        let mut output = Vec::with_capacity(source.data.len());
        for pixel_batch in source.data.chunks(PIXELS_PER_BATCH * 3) {
            let count = pixel_batch.len() / 3;
            let mut packed = Vec::with_capacity(count);
            for pixel in pixel_batch.as_chunks::<3>().0 {
                packed.push(u32::from(pixel[0]) | (u32::from(pixel[1]) << 8)
                    | (u32::from(pixel[2]) << 16) | (255_u32 << 24));
            }
            let mut batch_params = params;
            batch_params.dims[0] = count as u32;
            let mut lut_words = Vec::with_capacity(1024);
            for curve in [&edits.tone_curves.master, &edits.tone_curves.red,
                &edits.tone_curves.green, &edits.tone_curves.blue] {
                lut_words.extend(curve_lut(curve).into_iter().map(u32::from));
            }

            let source_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("HumanPro Develop Input"),
                contents: bytemuck::cast_slice(&packed),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let output_size = (count * std::mem::size_of::<u32>()) as u64;
            let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HumanPro Develop Output"),
                size: output_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let uniform_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("HumanPro Develop Parameters"),
                contents: bytemuck::bytes_of(&batch_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let lut_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("HumanPro RGB Curve LUTs"),
                contents: bytemuck::cast_slice(&lut_words),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("HumanPro Develop Readback"),
                size: output_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("HumanPro Develop Bind Group"),
                layout: &self.bind_group_layout,
                entries: &[
                    buffer_entry(0, &source_buffer),
                    buffer_entry(1, &output_buffer),
                    buffer_entry(2, &uniform_buffer),
                    buffer_entry(3, &lut_buffer),
                ],
            });
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("HumanPro Develop Encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("HumanPro Develop Pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((count as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback, 0, output_size);
            self.queue.submit(Some(encoder.finish()));

            let slice = readback.slice(..);
            let (sender, receiver) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| { let _ = sender.send(result); });
            self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            }).map_err(|error| format!("GPU readback poll failed: {error}"))?;
            receiver.recv().map_err(|error| format!("GPU readback channel failed: {error}"))?
                .map_err(|error| format!("GPU readback mapping failed: {error}"))?;
            {
                let mapped = slice.get_mapped_range();
                for word in bytemuck::cast_slice::<u8, u32>(&mapped) {
                    output.push((word & 255) as u8);
                    output.push(((word >> 8) & 255) as u8);
                    output.push(((word >> 16) & 255) as u8);
                }
            }
            readback.unmap();
        }
        PixelBuffer::new(source.width, source.height, 3, output).map_err(|error| error.to_string())
    }
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
}



/// Application-owned WGPU runtime for Tauri and other non-eframe hosts.
/// The instance, adapter, device and queue live for the lifetime of the app.
pub struct GpuRuntime {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    develop: GpuDevelopEngine,
    adapter_name: String,
    backend: String,
}

impl GpuRuntime {
    pub async fn initialize() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .map_err(|error| format!("No compatible GPU adapter was found: {error}"))?;
        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend = format!("{:?}", info.backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("HumanPro Processing Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                experimental_features: Default::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|error| format!("Could not open GPU device {adapter_name}: {error}"))?;
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let develop = GpuDevelopEngine::from_shared_device(
            Arc::clone(&device),
            Arc::clone(&queue),
            adapter_name.clone(),
        );
        Ok(Self {
            _instance: instance,
            adapter,
            device,
            queue,
            develop,
            adapter_name,
            backend,
        })
    }

    /// Blocking initializer for worker threads; never call this on the UI thread.
    pub fn initialize_blocking() -> Result<Self, String> {
        pollster::block_on(Self::initialize())
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn backend(&self) -> &str {
        &self.backend
    }

    pub fn render_linear_exposure(
        &self,
        source: &LinearPixelBuffer,
        exposure_ev: f32,
    ) -> Result<LinearPixelBuffer, String> {
        self.develop.render_linear_exposure(source, exposure_ev)
    }

mod texture_develop;

    pub fn device_limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn white_balance_temperature_mapping_is_finite_at_range_limits() {
        for temperature in [2000.0_f32, 6500.0_f32, 50000.0_f32] {
            let kelvin = temperature.clamp(2000.0, 50000.0);
            let warmth = (if kelvin >= 6500.0 {
                (kelvin / 6500.0).ln() / (50000.0_f32 / 6500.0).ln()
            } else {
                -(6500.0_f32 / kelvin).ln() / (6500.0_f32 / 2000.0).ln()
            }).clamp(-1.0, 1.0);
            assert!(warmth.is_finite());
        }
    }
}
