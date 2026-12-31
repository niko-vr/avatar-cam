//! Layered 2D / 2.5D PNG avatar renderer.

use crate::gpu::Gpu;
use anyhow::{Context, Result, anyhow};
use avatar_core::avatar2d::{Avatar2DConfig, Layer2D};
use avatar_core::motion::MotionState;
use avatar_core::vrm_map::map_expressions;
use nalgebra::{Matrix4, Vector3};
use std::path::Path;

const SHADER: &str = r#"
struct LayerUniform {
    transform: mat4x4<f32>,
    color: vec4<f32>,
};
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> layer: LayerUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    var out: VsOut;
    out.pos = layer.transform * vec4<f32>(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(tex, samp, in.uv);
    return vec4<f32>(c.rgb * layer.color.rgb, c.a * layer.color.a);
}
"#;

struct LayerGpu {
    layer: Layer2D,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// GPU state for a layered 2D avatar.
pub struct Avatar2D {
    config: Avatar2DConfig,
    layers: Vec<LayerGpu>,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
}

impl Avatar2D {
    pub fn load(gpu: &Gpu, dir: &Path, format: wgpu::TextureFormat) -> Result<Self> {
        let config = Avatar2DConfig::load(&dir.join("avatar.json")).map_err(|e| anyhow!(e))?;
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("avatar2d-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("avatar2d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("avatar2d-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("avatar2d-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let quad: [[f32; 4]; 4] = [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ];
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("avatar2d-quad"),
            size: std::mem::size_of_val(&quad) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&vertex_buffer, 0, bytemuck_cast(&quad));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("avatar2d-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mut layers = Vec::new();
        for layer in &config.layers {
            let path = dir.join(&layer.file);
            let img = image::open(&path)
                .with_context(|| format!("open layer {}", path.display()))?
                .to_rgba8();
            let (w, h) = img.dimensions();
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&layer.id),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                img.as_raw(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("avatar2d-uniform"),
                size: 80,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("avatar2d-bg"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            });
            layers.push(LayerGpu {
                layer: layer.clone(),
                uniform,
                bind_group,
            });
        }

        Ok(Self {
            config,
            layers,
            pipeline,
            vertex_buffer,
            sampler,
            bind_group_layout,
            format,
        })
    }

    pub fn config(&self) -> &Avatar2DConfig {
        &self.config
    }

    /// Update layer uniforms from the motion state.
    pub fn update(&self, gpu: &Gpu, state: &MotionState, time_s: f32) {
        let expr = map_expressions(&state.blendshapes, &state.voice);
        let (emotion, emotion_weight) = [
            ("happy", expr.happy),
            ("angry", expr.angry),
            ("sad", expr.sad),
            ("surprised", expr.surprised),
            ("relaxed", expr.relaxed),
        ]
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or(("", 0.0));
        let emotion = if emotion_weight > 0.05 { emotion } else { "" };

        let w = self.config.size[0] as f32;
        let h = self.config.size[1] as f32;
        let ortho = Matrix4::new(
            2.0 / w, 0.0, 0.0, -1.0, 0.0, -2.0 / h, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let canvas = Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0));
        let pivot = Vector3::new(self.config.head_pivot[0], self.config.head_pivot[1], 0.0);
        let breath = 1.0 + 0.006 * (time_s * 1.6).sin();

        // The whole picture follows the person; it never lifts its cut lower edge into view.
        let place = state.placement;
        let zoom = place.zoom.clamp(-0.6, 0.45).exp();
        let tilt = state.body.torso.roll * state.body.torso.weight * 0.6;
        let bottom = (h - self.config.head_pivot[1]) * (1.0 - zoom) + tilt.sin().abs() * w * 0.2 * zoom;
        let shift = Vector3::new(place.x.clamp(-0.4, 0.4) * w, (place.y.clamp(-0.4, 0.4) * w).max(bottom), 0.0);
        let hip = Vector3::new(pivot.x, h, 0.0);
        let body = Matrix4::new_translation(&(pivot + shift))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(zoom, zoom, 1.0))
            * Matrix4::new_translation(&(hip - pivot))
            * Matrix4::new_rotation(Vector3::z() * tilt)
            * Matrix4::new_translation(&(-hip));

        for lg in &self.layers {
            let vis = Avatar2DConfig::layer_visibility(
                &lg.layer,
                expr.blink,
                &expr.vowels,
                expr.mouth_open,
                emotion,
                emotion_weight,
            );
            let opacity = (lg.layer.opacity * vis).clamp(0.0, 1.0);
            let dx = state.head.yaw * lg.layer.parallax * 90.0;
            let dy = -state.head.pitch * lg.layer.parallax * 70.0;
            let angle = state.head.roll * lg.layer.sway * 0.7
                + state.head.yaw * lg.layer.sway * 0.12
                + 0.004 * (time_s * 0.9).sin() * lg.layer.sway;
            let trans = Vector3::new(dx, dy, 0.0);
            let rot = Matrix4::new_rotation(Vector3::z() * angle);
            let scale = Matrix4::new_nonuniform_scaling(&Vector3::new(breath, breath, 1.0));
            let m = ortho
                * body
                * Matrix4::new_translation(&(pivot + trans))
                * rot
                * scale
                * Matrix4::new_translation(&(-pivot))
                * canvas;
            let mut data = [0u8; 80];
            let cols = m.as_slice();
            for (i, v) in cols.iter().enumerate() {
                data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            data[64..68].copy_from_slice(&1.0f32.to_le_bytes());
            data[68..72].copy_from_slice(&1.0f32.to_le_bytes());
            data[72..76].copy_from_slice(&1.0f32.to_le_bytes());
            data[76..80].copy_from_slice(&opacity.to_le_bytes());
            gpu.queue.write_buffer(&lg.uniform, 0, &data);
        }
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        for lg in &self.layers {
            pass.set_bind_group(0, &lg.bind_group, &[]);
            pass.draw(0..4, 0..1);
        }
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }
}

fn bytemuck_cast(data: &[[f32; 4]]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}
