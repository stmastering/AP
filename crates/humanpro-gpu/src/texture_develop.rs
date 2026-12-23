use super::GpuRuntime;
use half::f16;
use humanpro_imaging::LinearPixelBuffer;
use std::sync::mpsc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TextureToneParams {
    dimensions: [u32; 2],
    padding: [u32; 2],
    tone: [f32; 4],
    tone2: [f32; 4],
}

impl GpuRuntime {
    /// Develop linear RGB through an RGBA16Float compute texture.
    /// The intermediate texture retains HDR values; readback is the explicit preview boundary.
    pub fn render_tone_texture(
        &self, source: &LinearPixelBuffer, exposure_ev: f32, contrast: f32,
        highlights: f32, shadows: f32, whites: f32, blacks: f32,
    ) -> Result<LinearPixelBuffer, String> {
        if source.channels != 3 { return Err("Texture develop expects packed linear RGB pixels".into()); }
        let count = (source.width as usize).checked_mul(source.height as usize)
            .ok_or_else(|| "Image dimensions overflow".to_string())?;
        if source.data.len() != count.checked_mul(3).ok_or("Image buffer size overflow")? {
            return Err("Linear RGB buffer length does not match image dimensions".into());
        }
        let controls = [exposure_ev, contrast, highlights, shadows, whites, blacks];
        if controls.iter().any(|v| !v.is_finite()) { return Err("Tone adjustments must be finite".into()); }
        if source.width > self.device.limits().max_texture_dimension_2d
            || source.height > self.device.limits().max_texture_dimension_2d {
            return Err("Image exceeds the GPU 2D texture dimension limit".into());
        }
        let mut rgba = Vec::<u16>::with_capacity(count * 4);
        for rgb in source.data.chunks_exact(3) {
            rgba.extend([f16::from_f32(rgb[0]).to_bits(), f16::from_f32(rgb[1]).to_bits(), f16::from_f32(rgb[2]).to_bits(), f16::ONE.to_bits()]);
        }
        let extent = wgpu::Extent3d { width: source.width, height: source.height, depth_or_array_layers: 1 };
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC;
        let make_texture = |label| self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label), size: extent, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba16Float,
            usage, view_formats: &[],
        });
        let input = make_texture("HumanPro linear RGBA16F input");
        let output = make_texture("HumanPro linear RGBA16F developed output");
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &input, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&rgba),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(source.width * 8), rows_per_image: Some(source.height) },
            extent,
        );
        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HumanPro RGBA16F tone shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("texture_tone.wgsl").into()),
        });
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HumanPro RGBA16F tone layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HumanPro RGBA16F tone pipeline layout"),
            bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("HumanPro RGBA16F tone pipeline"), layout: Some(&pipeline_layout),
            module: &shader, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
        });
        let params = TextureToneParams {
            dimensions: [source.width, source.height], padding: [0; 2],
            tone: [2.0_f32.powf(exposure_ev.clamp(-20.0, 20.0)),
                1.0 + contrast.clamp(-100.0, 100.0) / 100.0,
                highlights.clamp(-100.0, 100.0) / 100.0, shadows.clamp(-100.0, 100.0) / 100.0],
            tone2: [whites.clamp(-100.0, 100.0) / 100.0, blacks.clamp(-100.0, 100.0) / 100.0, 0.0, 0.0],
        };
        let uniform = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("HumanPro RGBA16F tone uniforms"), contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let input_view = input.create_view(&Default::default());
        let output_view = output.create_view(&Default::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HumanPro RGBA16F tone bindings"), layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&input_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&output_view) },
                wgpu::BindGroupEntry { binding: 2, resource: uniform.as_entire_binding() },
            ],
        });
        let row_bytes = source.width.checked_mul(8).ok_or("GPU readback row size overflow")?;
        let padded_row = row_bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HumanPro RGBA16F texture readback"),
            size: u64::from(padded_row) * u64::from(source.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("HumanPro RGBA16F tone encoder") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("HumanPro RGBA16F tone pass"), timestamp_writes: None });
            pass.set_pipeline(&pipeline); pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(source.width.div_ceil(8), source.height.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &output, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &readback, layout: wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some(padded_row), rows_per_image: Some(source.height) } }, extent,
        );
        self.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(30)) })
            .map_err(|e| format!("GPU texture readback poll failed: {e}"))?;
        rx.recv().map_err(|e| format!("GPU texture readback channel failed: {e}"))?
            .map_err(|e| format!("GPU texture readback mapping failed: {e}"))?;
        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity(count * 3);
        for y in 0..source.height as usize {
            let start = y * padded_row as usize;
            let row = &mapped[start..start + row_bytes as usize];
            for px in bytemuck::cast_slice::<u8, [u16; 4]>(row) {
                pixels.extend([f16::from_bits(px[0]).to_f32(), f16::from_bits(px[1]).to_f32(), f16::from_bits(px[2]).to_f32()]);
            }
        }
        drop(mapped); readback.unmap();
        LinearPixelBuffer::new(source.width, source.height, 3, pixels)
            .map_err(|e| format!("GPU texture develop returned invalid pixels: {e}"))
    }
}
