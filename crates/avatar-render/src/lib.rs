//! Offscreen wgpu renderer for 2D layered and 3D VRM avatars.

pub mod avatar2d;
pub mod gpu;
pub mod vrm;
pub mod vrm_render;

use anyhow::{Context, Result};
use avatar_core::motion::MotionState;
use avatar2d::Avatar2D;
use gpu::{Gpu, Target};
use std::path::Path;
use vrm::VrmModel;
use vrm_render::VrmRenderer;

const BG_SHADER: &str = r#"
struct Bg {
    color: vec4<f32>,
    params: vec4<f32>, // x = has_texture, y = scale_x, z = scale_y
};
@group(0) @binding(0) var<uniform> bg: Bg;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VsOut {
    let p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var out: VsOut;
    out.pos = vec4<f32>(p[vi], 0.0, 1.0);
    out.uv = vec2<f32>(p[vi].x * 0.5 + 0.5, 1.0 - (p[vi].y * 0.5 + 0.5));
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    if (bg.params.x > 0.5) {
        let uv = (in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(bg.params.y, bg.params.z) + vec2<f32>(0.5, 0.5);
        return textureSample(tex, samp, uv);
    }
    return vec4<f32>(bg.color.rgb, 1.0);
}
"#;

/// Background behind the avatar.
#[derive(Clone, Debug)]
pub enum Background {
    Color([u8; 3]),
    Image(std::path::PathBuf),
}

impl Default for Background {
    fn default() -> Self {
        Self::Color([0, 177, 64])
    }
}

/// Which avatar is currently loaded.
pub enum Avatar {
    None,
    TwoD(Avatar2D),
    Vrm(VrmRenderer),
}

/// Top-level offscreen renderer.
pub struct Renderer {
    gpu: Gpu,
    target: Target,
    bg_pipeline: wgpu::RenderPipeline,
    bg_uniform: wgpu::Buffer,
    bg_bind_group: wgpu::BindGroup,
    bg_bind_group_layout: wgpu::BindGroupLayout,
    bg_sampler: wgpu::Sampler,
    bg_texture: wgpu::Texture,
    bg_texture_view: wgpu::TextureView,
    bg_texture_size: (u32, u32),
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    avatar: Avatar,
    background: Background,
    format: wgpu::TextureFormat,
    time_s: f32,
    last_frame: Vec<u8>,
}

impl Renderer {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let gpu = Gpu::new()?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = Target::new(&gpu.device, width, height);
        let device = &gpu.device;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bg-shader"),
            source: wgpu::ShaderSource::Wgsl(BG_SHADER.into()),
        });
        let bg_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bg-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bg-layout"),
            bind_group_layouts: &[Some(&bg_bind_group_layout)],
            immediate_size: 0,
        });
        let bg_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bg-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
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
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let bg_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bg-uniform"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bg-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bg_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bg-texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let bg_texture_view = bg_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bg_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-bg"),
            layout: &bg_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bg_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bg_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&bg_sampler),
                },
            ],
        });

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("avatar-depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            gpu,
            target,
            bg_pipeline,
            bg_uniform,
            bg_bind_group,
            bg_bind_group_layout,
            bg_sampler,
            bg_texture,
            bg_texture_view,
            bg_texture_size: (1, 1),
            depth_texture,
            depth_view,
            avatar: Avatar::None,
            background: Background::default(),
            format,
            time_s: 0.0,
            last_frame: Vec::new(),
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn size(&self) -> (u32, u32) {
        (self.target.width, self.target.height)
    }

    pub fn adapter_name(&self) -> String {
        self.gpu.adapter_info.name.clone()
    }

    pub fn set_background(&mut self, bg: Background) -> Result<()> {
        if let Background::Image(path) = &bg {
            let img = image::open(path)
                .with_context(|| format!("open background {}", path.display()))?
                .to_rgba8();
            let (w, h) = img.dimensions();
            let tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("bg-image"),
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
            self.gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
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
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.bg_bind_group = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-bg"),
                layout: &self.bg_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.bg_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.bg_sampler),
                    },
                ],
            });
            self.bg_texture = tex;
            self.bg_texture_view = view;
            self.bg_texture_size = (w, h);
        }
        self.background = bg;
        Ok(())
    }

    pub fn load_avatar_2d(&mut self, dir: &Path) -> Result<()> {
        let a = Avatar2D::load(&self.gpu, dir, self.format)?;
        self.avatar = Avatar::TwoD(a);
        Ok(())
    }

    pub fn load_avatar_vrm(&mut self, bytes: &[u8]) -> Result<()> {
        let model = VrmModel::load(bytes)?;
        let r = VrmRenderer::new(&self.gpu, model, self.target.width, self.target.height, self.format)?;
        self.avatar = Avatar::Vrm(r);
        Ok(())
    }

    pub fn avatar(&self) -> &Avatar {
        &self.avatar
    }

    /// Render one frame and return tightly packed RGBA8 bytes.
    pub fn render(&mut self, state: &MotionState, dt: f32) -> Result<&[u8]> {
        self.time_s += dt;
        // Background uniform.
        let (has_tex, sx, sy, color) = match &self.background {
            Background::Color(c) => {
                let lin = |v: u8| (v as f32 / 255.0).powf(2.2);
                (0.0f32, 1.0f32, 1.0f32, [lin(c[0]), lin(c[1]), lin(c[2]), 1.0])
            }
            Background::Image(_) => {
                let (iw, ih) = self.bg_texture_size;
                let ai = iw as f32 / ih.max(1) as f32;
                let at = self.target.width as f32 / self.target.height as f32;
                let (sx, sy) = if ai > at { (at / ai, 1.0) } else { (1.0, ai / at) };
                (1.0f32, sx, sy, [0.0, 0.0, 0.0, 1.0])
            }
        };
        let mut bg_data = [0u8; 48];
        for (i, v) in color.iter().enumerate() {
            bg_data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        bg_data[16..20].copy_from_slice(&has_tex.to_le_bytes());
        bg_data[20..24].copy_from_slice(&sx.to_le_bytes());
        bg_data[24..28].copy_from_slice(&sy.to_le_bytes());
        self.gpu.queue.write_buffer(&self.bg_uniform, 0, &bg_data);

        match &mut self.avatar {
            Avatar::TwoD(a) => a.update(&self.gpu, state, self.time_s),
            Avatar::Vrm(v) => v.update(&self.gpu, state, self.time_s),
            Avatar::None => {}
        }

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("avatar-frame"),
            });
        {
            let depth_attachment = Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("avatar-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: depth_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.bg_pipeline);
            pass.set_bind_group(0, &self.bg_bind_group, &[]);
            pass.draw(0..3, 0..1);
            match &self.avatar {
                Avatar::TwoD(a) => a.draw(&mut pass),
                Avatar::Vrm(v) => v.draw(&mut pass),
                Avatar::None => {}
            }
        }
        self.gpu.queue.submit(Some(encoder.finish()));
        self.last_frame = self.target.read_rgba(&self.gpu.device, &self.gpu.queue)?;
        Ok(&self.last_frame)
    }
}
