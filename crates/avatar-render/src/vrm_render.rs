//! GPU renderer for VRM models: skinning, morph targets, toon shading.

use crate::gpu::Gpu;
use crate::vrm::VrmModel;
use anyhow::Result;
use avatar_core::motion::MotionState;
use avatar_core::vrm_map::map_expressions;
use nalgebra::{Matrix4, UnitQuaternion, Vector3};

const SHADER: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    camera_pos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> joint_mats: array<mat4x4<f32>>;

struct Material {
    base_color: vec4<f32>,
    shade_color: vec4<f32>,
    params: vec4<f32>, // x = toony, y = shift, z = rim, w = has_texture
};
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var tex: texture_2d<f32>;
@group(1) @binding(2) var samp: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs(in: VsIn) -> VsOut {
    var p = vec4<f32>(in.pos, 1.0);
    var n = vec4<f32>(in.normal, 0.0);
    let total_w = in.weights.x + in.weights.y + in.weights.z + in.weights.w;
    var skinned = p;
    var skinned_n = n;
    if (total_w > 0.0) {
        skinned = vec4<f32>(0.0);
        skinned_n = vec4<f32>(0.0);
        for (var i = 0u; i < 4u; i = i + 1u) {
            let w = in.weights[i];
            if (w > 0.0) {
                let m = joint_mats[in.joints[i]];
                skinned += w * (m * p);
                skinned_n += w * (m * n);
            }
        }
    }
    var out: VsOut;
    out.world_pos = skinned.xyz;
    let nl = length(skinned_n.xyz);
    out.normal = select(vec3<f32>(0.0, 1.0, 0.0), skinned_n.xyz / nl, nl > 1e-6);
    out.uv = in.uv;
    out.clip = globals.view_proj * vec4<f32>(skinned.xyz, 1.0);
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    var base = material.base_color;
    if (material.params.w > 0.5) {
        base = base * textureSample(tex, samp, in.uv);
    }
    let n0 = normalize(in.normal);
    let v = normalize(globals.camera_pos.xyz - in.world_pos);
    // Flip normals that face away from the camera so imported models with
    // inverted winding still shade correctly.
    let n = select(n0, -n0, dot(n0, v) < 0.0);
    let l = normalize(globals.light_dir.xyz);
    let ndl = dot(n, l);
    let toony = material.params.x;
    let shift = material.params.y;
    let width = mix(0.5, 0.06, clamp(toony, 0.0, 1.0));
    let lit = smoothstep(shift - width, shift + width, ndl);
    // shade_color is a multiplier applied to the textured base color.
    var color = mix(base.rgb * material.shade_color.rgb, base.rgb, lit);
    let rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0) * material.params.z;
    color = color + vec3<f32>(rim);
    return vec4<f32>(color, base.a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct VrmVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    joints: [u32; 4],
    weights: [f32; 4],
}

struct PrimGpu {
    node: usize,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    material_uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    base_positions: Vec<[f32; 3]>,
    base_normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    joints: Vec<[u32; 4]>,
    weights: Vec<[f32; 4]>,
    morph_positions: Vec<Vec<[f32; 3]>>,
    morph_normals: Vec<Vec<[f32; 3]>>,
    alpha_blend: bool,
    last_weights: Vec<f32>,
}

/// GPU state for one VRM model.
pub struct VrmRenderer {
    model: VrmModel,
    /// Largest eye turn in radians that keeps the iris inside the eye.
    eye_limit: f32,
    prims: Vec<PrimGpu>,
    opaque_pipeline: wgpu::RenderPipeline,
    blend_pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    joints: wgpu::Buffer,
    joints_bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
    skin_offsets: Vec<usize>,
    total_joints: usize,
    // Pose state.
    locals_rot: Vec<UnitQuaternion<f32>>,
    world: Vec<Matrix4<f32>>,
    world_rot: Vec<UnitQuaternion<f32>>,
    // Camera.
    view_proj: Matrix4<f32>,
    camera_pos: Vector3<f32>,
    /// Horizontal scale of the projection matrix.
    projection_x: f32,
    // Scratch.
    joint_data: Vec<f32>,
    vertex_scratch: Vec<VrmVertex>,
}

impl VrmRenderer {
    pub fn new(gpu: &Gpu, model: VrmModel, width: u32, height: u32, format: wgpu::TextureFormat) -> Result<Self> {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vrm-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm-globals-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vrm-material-bgl"),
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
            label: Some("vrm-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&material_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |blend: bool, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<VrmVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x3,
                                offset: 12,
                                shader_location: 1,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x2,
                                offset: 24,
                                shader_location: 2,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Uint32x4,
                                offset: 32,
                                shader_location: 3,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32x4,
                                offset: 48,
                                shader_location: 4,
                            },
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(!blend),
                    depth_compare: Some(wgpu::CompareFunction::Less),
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
                        blend: if blend {
                            Some(wgpu::BlendState {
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
                            })
                        } else {
                            None
                        },
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let opaque_pipeline = make_pipeline(false, "vrm-opaque");
        let blend_pipeline = make_pipeline(true, "vrm-blend");

        // Textures.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vrm-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut texture_views = Vec::new();
        for img in &model.images {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vrm-texture"),
                size: wgpu::Extent3d {
                    width: img.width.max(1),
                    height: img.height.max(1),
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
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &img.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(img.width.max(1) * 4),
                    rows_per_image: Some(img.height.max(1)),
                },
                wgpu::Extent3d {
                    width: img.width.max(1),
                    height: img.height.max(1),
                    depth_or_array_layers: 1,
                },
            );
            texture_views.push(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        }
        // White fallback texture.
        let white = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm-white"),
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
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &white,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let white_view = white.create_view(&wgpu::TextureViewDescriptor::default());

        // Skin offsets into the global joint matrix array.
        let mut skin_offsets = Vec::new();
        let mut total_joints = 0usize;
        for skin in &model.skins {
            skin_offsets.push(total_joints);
            total_joints += skin.joints.len();
        }
        let total_joints = total_joints.max(1);

        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm-globals"),
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let joints = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vrm-joints"),
            size: (total_joints * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vrm-globals-bg"),
            layout: &globals_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: joints.as_entire_binding(),
                },
            ],
        });
        let joints_bind_group = globals_bind_group.clone();

        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vrm-depth"),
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
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

        // Primitives.
        let mut prims = Vec::new();
        for prim in &model.primitives {
            let n = prim.positions.len();
            let mut verts = Vec::with_capacity(n);
            let skin_offset = prim.skin.map(|s| skin_offsets[s]).unwrap_or(0);
            for i in 0..n {
                let j = prim.joints[i];
                let joints = if prim.skin.is_some() {
                    [
                        j[0] as u32 + skin_offset as u32,
                        j[1] as u32 + skin_offset as u32,
                        j[2] as u32 + skin_offset as u32,
                        j[3] as u32 + skin_offset as u32,
                    ]
                } else {
                    [0; 4]
                };
                verts.push(VrmVertex {
                    pos: prim.positions[i],
                    normal: prim.normals[i],
                    uv: prim.uvs[i],
                    joints,
                    weights: if prim.skin.is_some() { prim.weights[i] } else { [0.0; 4] },
                });
            }
            let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vrm-vertices"),
                size: (n * std::mem::size_of::<VrmVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue.write_buffer(&vertex_buffer, 0, as_bytes(&verts));
            let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vrm-indices"),
                size: (prim.indices.len() * 4) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue.write_buffer(&index_buffer, 0, as_bytes(&prim.indices));

            let material_uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vrm-material"),
                size: 48,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut mat_data = [0u8; 48];
            let m = &prim.material;
            for (i, v) in m.base_color.iter().enumerate() {
                mat_data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in m.shade_color.iter().enumerate() {
                mat_data[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            mat_data[32..36].copy_from_slice(&m.toony.to_le_bytes());
            mat_data[36..40].copy_from_slice(&m.shift.to_le_bytes());
            mat_data[40..44].copy_from_slice(&m.rim.to_le_bytes());
            mat_data[44..48].copy_from_slice(&(if m.base_texture.is_some() { 1.0f32 } else { 0.0f32 }).to_le_bytes());
            gpu.queue.write_buffer(&material_uniform, 0, &mat_data);

            let tex_view = m
                .base_texture
                .and_then(|t| texture_views.get(t))
                .unwrap_or(&white_view);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vrm-material-bg"),
                layout: &material_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: material_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            });

            prims.push(PrimGpu {
                node: prim.node,
                vertex_buffer,
                vertex_capacity: n,
                index_buffer,
                index_count: prim.indices.len() as u32,
                material_uniform,
                bind_group,
                base_positions: prim.positions.clone(),
                base_normals: prim.normals.clone(),
                uvs: prim.uvs.clone(),
                joints: verts.iter().map(|v| v.joints).collect(),
                weights: verts.iter().map(|v| v.weights).collect(),
                morph_positions: prim.morph_positions.clone(),
                morph_normals: prim.morph_normals.clone(),
                alpha_blend: prim.material.alpha_blend,
                last_weights: vec![0.0; prim.morph_positions.len()],
            });
        }

        // Camera framing from the rest pose.
        let head_pos = model
            .bone("head")
            .map(|i| mat_translation(&model.rest_world[i]))
            .unwrap_or_else(|| Vector3::new(0.0, 1.4, 0.0));
        let hips_pos = model
            .bone("hips")
            .map(|i| mat_translation(&model.rest_world[i]))
            .unwrap_or_else(|| Vector3::new(0.0, 0.9, 0.0));
        let body_h = (head_pos.y - hips_pos.y).abs().max(0.2);
        // Top of the head from the rest-pose mesh bounds (works for chibi
        // models with big heads as well as for regular proportions).
        let max_y = model
            .primitives
            .iter()
            .flat_map(|p| p.positions.iter())
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        let top_y = if max_y.is_finite() && max_y > head_pos.y {
            max_y
        } else {
            head_pos.y + body_h * 0.2
        };
        let chest_y = model
            .bone("upperChest")
            .or_else(|| model.bone("chest"))
            .or_else(|| model.bone("neck"))
            .map(|i| mat_translation(&model.rest_world[i]).y)
            .or_else(|| {
                model
                    .bone("leftUpperArm")
                    .map(|i| mat_translation(&model.rest_world[i]).y - body_h * 0.08)
            })
            .unwrap_or(hips_pos.y + body_h * 0.6);
        let frame_h = ((top_y - chest_y) * 1.5).max(body_h * 0.75).max(0.3);
        let center_y = top_y - frame_h * 0.5 - frame_h * 0.012;
        let fov = 30.0f32.to_radians();
        // Perspective makes the front of the head (closer to the camera) look
        // larger; pull the camera back by that depth so the face is not cropped.
        let front_z = model
            .primitives
            .iter()
            .flat_map(|p| p.positions.iter())
            .filter(|p| p[1] >= chest_y - 0.1)
            .map(|p| p[2])
            .fold(0.0f32, f32::max);
        let dist = (frame_h * 0.5) / (fov * 0.5).tan() + front_z.min(1.0);
        let eye = Vector3::new(0.0, center_y, dist);
        let target = Vector3::new(0.0, center_y, 0.0);
        let view = Matrix4::look_at_rh(
            &nalgebra::Point3::from(eye),
            &nalgebra::Point3::from(target),
            &Vector3::y(),
        );
        let aspect = width as f32 / height as f32;
        let f = 1.0 / (fov * 0.5).tan();
        let znear = 0.05f32;
        let zfar = 50.0f32;
        let proj = Matrix4::new(
            f / aspect, 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, zfar / (znear - zfar), znear * zfar / (znear - zfar),
            0.0, 0.0, -1.0, 0.0,
        );
        let view_proj = proj * view;

        let locals_rot: Vec<UnitQuaternion<f32>> = model.nodes.iter().map(|n| n.rotation).collect();
        let world = model.rest_world.clone();
        let world_rot = model.rest_world_rot.clone();

        let eye_limit = eye_limit(&model);

        Ok(Self {
            model,
            eye_limit,
            prims,
            opaque_pipeline,
            blend_pipeline,
            globals,
            globals_bind_group,
            joints,
            joints_bind_group,
            depth_view,
            skin_offsets,
            total_joints,
            locals_rot,
            world,
            world_rot,
            view_proj,
            camera_pos: eye,
            projection_x: f / aspect,
            joint_data: vec![0.0; total_joints * 16],
            vertex_scratch: Vec::new(),
        })
    }

    pub fn model(&self) -> &VrmModel {
        &self.model
    }

    /// Apply the motion state, update joint matrices and morph targets.
    pub fn update(&mut self, gpu: &Gpu, state: &MotionState, time_s: f32) {
        self.apply_pose(state, time_s);
        self.compute_world();
        self.place(state);
        self.write_joints(gpu);
        self.write_globals(gpu);
        self.update_morphs(gpu, state);
    }

    /// Shift the whole model so its head sits where the head of the person is in the picture.
    fn place(&mut self, state: &MotionState) {
        let Some(head) = self.model.bone("head") else { return };
        let p = state.placement;
        let rest = mat_translation(&self.model.rest_world[head]);
        let eye = self.camera_pos;
        let rest_distance = eye.z - rest.z;
        // The same shift on screen needs less world movement up close.
        let distance = rest_distance * (-p.zoom.clamp(MIN_ZOOM, MAX_ZOOM)).exp();
        let frame_width = 2.0 / self.projection_x;
        let x = (rest.x - eye.x) / rest_distance + p.x.clamp(-MAX_SHIFT, MAX_SHIFT) * frame_width;
        let y = (rest.y - eye.y) / rest_distance - p.y.clamp(-MAX_SHIFT, MAX_SHIFT) * frame_width;
        let target = Vector3::new(eye.x + x * distance, eye.y + y * distance, eye.z - distance);
        let offset = Matrix4::new_translation(&(target - mat_translation(&self.world[head])));
        for m in &mut self.world {
            *m = offset * *m;
        }
    }

    fn apply_pose(&mut self, state: &MotionState, time_s: f32) {
        for (i, n) in self.model.nodes.iter().enumerate() {
            self.locals_rot[i] = n.rotation;
        }
        self.world_rot = self.model.rest_world_rot.clone();

        let head = state.head;
        let r_head = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), head.yaw)
            * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -head.pitch)
            * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -head.roll);
        // The torso follows the shoulders; while they are hidden it is guessed from the head and
        // from leaning aside. Parents go before children.
        let t = state.body.torso;
        let mix = |guess: f32, seen: f32| guess + (seen - guess) * t.weight.clamp(0.0, 1.0);
        let yaw = mix(head.yaw * 0.25, t.yaw);
        let roll = mix(head.roll * 0.2 + state.placement.x.clamp(-0.3, 0.3) * 0.5, t.roll);
        let lean = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw)
            * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -head.pitch * 0.1)
            * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -roll);
        if let Some(hips) = self.model.bone("hips") {
            self.set_world_rotation(hips, UnitQuaternion::identity().slerp(&lean, 0.4));
        }
        if let Some(spine) = self.model.bone("spine") {
            self.set_world_rotation(spine, UnitQuaternion::identity().slerp(&lean, 0.7));
        }
        let breath = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 0.012 * (time_s * 1.6).sin());
        if let Some(chest) = self.model.bone("chest").or_else(|| self.model.bone("upperChest")) {
            self.set_world_rotation(chest, lean * breath);
        }
        if let Some(neck) = self.model.bone("neck") {
            self.set_world_rotation(neck, lean.slerp(&r_head, 0.5));
        }
        if let Some(head_bone) = self.model.bone("head") {
            self.set_world_rotation(head_bone, r_head);
        }
        // Eyes turn inside the head.
        let turn = |gaze: f32| (gaze / FULL_GAZE).clamp(-1.0, 1.0) * self.eye_limit;
        let r_eye = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), turn(state.eyes.yaw))
            * UnitQuaternion::from_axis_angle(&Vector3::x_axis(), -turn(state.eyes.pitch) * 0.7);
        for name in ["leftEye", "rightEye"] {
            if let Some(eye) = self.model.bone(name) {
                self.set_world_rotation(eye, r_head * r_eye);
            }
        }

        // Relaxed arms turn with the torso but keep hanging down when it leans.
        self.apply_arms(state, UnitQuaternion::from_axis_angle(&Vector3::y_axis(), yaw));
    }

    /// Point the arms at the tracked joints, or let them hang where a joint is not visible.
    fn apply_arms(&mut self, state: &MotionState, torso: UnitQuaternion<f32>) {
        for (prefix, side, arm) in [("left", 1.0f32, state.body.left), ("right", -1.0f32, state.body.right)] {
            let bone = |name: &str| self.model.bone(&format!("{prefix}{name}"));
            let (Some(upper), Some(lower), Some(hand)) = (bone("UpperArm"), bone("LowerArm"), bone("Hand")) else {
                continue;
            };
            let rest = |bone: usize| mat_translation(&self.model.rest_world[bone]);
            let rest_upper = rest(lower) - rest(upper);
            let rest_lower = rest(hand) - rest(lower);
            if rest_upper.norm() < 1e-4 || rest_lower.norm() < 1e-4 {
                continue;
            }
            // Rest pose of the hand: along the forearm with the thumb side to the front, unless
            // the model has knuckles that tell more.
            let forward = bone("MiddleProximal").map_or(rest_lower, |b| rest(b) - rest(hand));
            let across = match (bone("IndexProximal"), bone("LittleProximal")) {
                (Some(i), Some(l)) => rest(i) - rest(l),
                _ => Vector3::z(),
            };
            let rest_hand = hand_basis(forward, across);
            let fingers: Vec<(usize, usize, Vector3<f32>)> = FINGERS
                .iter()
                .enumerate()
                .flat_map(|(f, joints)| {
                    let bones: Vec<usize> = joints.iter().filter_map(|j| bone(j)).collect();
                    let dir = match bones[..] {
                        [a, .., b] => rest(b) - rest(a),
                        _ => forward,
                    };
                    bones.into_iter().map(move |b| (f, b, dir))
                })
                .collect();

            let idle_upper = torso * Vector3::new(side * 0.28, -0.95, 0.06).normalize();
            let idle_lower = torso * Vector3::new(side * 0.1, -0.92, 0.3).normalize();
            let dir_upper = blend_direction(idle_upper, Vector3::from(arm.upper), arm.upper_weight);
            let dir_lower = blend_direction(idle_lower, Vector3::from(arm.lower), arm.lower_weight);
            let middle = (rest(upper).x + self.model.bone(if side > 0.0 { "rightUpperArm" } else { "leftUpperArm" })
                .map_or(-rest(upper).x, |b| rest(b).x)) * 0.5;
            let half = (rest(upper).x - middle) * side;
            let across_now = half + side * (dir_upper.x * rest_upper.norm() + dir_lower.x * rest_lower.norm());
            let missing = (arm.outward * half - across_now).max(0.0) * arm.lower_weight;
            let dir_lower = turn_outward(dir_lower, side * missing / rest_lower.norm());
            let r_upper = rotation_between(&rest_upper.normalize(), &dir_upper);
            let r_lower = rotation_between(&rest_lower.normalize(), &dir_lower);
            let mut r_hand = r_lower;
            let mut r_forearm = r_lower;
            let tracked = hand_basis(Vector3::from(arm.hand.forward), Vector3::from(arm.hand.side));
            if let (Some(rest_hand), Some(tracked)) = (rest_hand, tracked) {
                let turn = tracked * rest_hand.inverse() * r_lower.inverse();
                let (swing, twist) = swing_twist(&turn, &dir_lower);
                let swing = UnitQuaternion::identity().slerp(&limit_angle(&swing, MAX_WRIST_BEND), arm.hand.weight);
                let twist = UnitQuaternion::identity().slerp(&twist, arm.hand.weight);
                r_hand = swing * twist * r_lower;
                // The forearm takes half of the twist, as real ones do.
                r_forearm = UnitQuaternion::identity().slerp(&twist, 0.5) * r_lower;
            }
            self.set_world_rotation(upper, r_upper);
            self.set_world_rotation(lower, r_forearm);
            self.set_world_rotation(hand, r_hand);

            let Some(basis) = rest_hand else { continue };
            // Direction the palm faces in the rest pose.
            let palm = basis * Vector3::z() * side;
            let mut joint = [0.0f32; 5];
            for (f, bone, dir) in fingers {
                let curl = IDLE_CURL + (arm.hand.curl[f] - IDLE_CURL) * arm.hand.weight;
                joint[f] += 1.0;
                let max = if f == 0 { MAX_THUMB_BEND } else { MAX_FINGER_BEND };
                let bend = nalgebra::Unit::try_new(dir.cross(&palm), 1e-6)
                    .map_or(UnitQuaternion::identity(), |axis| {
                        UnitQuaternion::from_axis_angle(&axis, curl * max * joint[f])
                    });
                self.set_world_rotation(bone, r_hand * bend);
            }
        }
    }

    /// Rotate a bone so its world rotation becomes `r_world * rest_world_rot[bone]`.
    fn set_world_rotation(&mut self, bone: usize, r_world: UnitQuaternion<f32>) {
        let parent_rot = self
            .model
            .parents[bone]
            .map(|p| self.world_rot[p])
            .unwrap_or(self.model.root_rotation);
        let rest_world = self.model.rest_world_rot[bone];
        let new_local = parent_rot.inverse() * r_world * rest_world;
        self.locals_rot[bone] = new_local;
        self.world_rot[bone] = r_world * rest_world;
    }

    fn compute_world(&mut self) {
        fn rec(
            i: usize,
            model: &VrmModel,
            locals_rot: &[UnitQuaternion<f32>],
            out: &mut [Matrix4<f32>],
        ) {
            let n = &model.nodes[i];
            let local = Matrix4::new_translation(&n.translation)
                * locals_rot[i].to_homogeneous()
                * Matrix4::new_nonuniform_scaling(&n.scale);
            match model.parents[i] {
                Some(p) => out[i] = out[p] * local,
                None => out[i] = model.root_rotation.to_homogeneous() * local,
            }
            for (j, p) in model.parents.iter().enumerate() {
                if *p == Some(i) {
                    rec(j, model, locals_rot, out);
                }
            }
        }
        for i in 0..self.model.nodes.len() {
            if self.model.parents[i].is_none() {
                rec(i, &self.model, &self.locals_rot, &mut self.world);
            }
        }
    }

    fn write_joints(&mut self, gpu: &Gpu) {
        for (si, skin) in self.model.skins.iter().enumerate() {
            let offset = self.skin_offsets[si];
            for (ji, &joint) in skin.joints.iter().enumerate() {
                let ibm = skin
                    .inverse_binds
                    .get(ji)
                    .copied()
                    .unwrap_or_else(Matrix4::identity);
                let m = self.world[joint] * ibm;
                let base = (offset + ji) * 16;
                for (k, v) in m.as_slice().iter().enumerate() {
                    self.joint_data[base + k] = *v;
                }
            }
        }
        gpu.queue.write_buffer(&self.joints, 0, as_bytes(&self.joint_data));
    }

    fn write_globals(&self, gpu: &Gpu) {
        let mut data = [0u8; 96];
        for (i, v) in self.view_proj.as_slice().iter().enumerate() {
            data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let light: Vector3<f32> = Vector3::new(0.35, 0.55, 0.75).normalize();
        data[64..68].copy_from_slice(&light.x.to_le_bytes());
        data[68..72].copy_from_slice(&light.y.to_le_bytes());
        data[72..76].copy_from_slice(&light.z.to_le_bytes());
        data[80..84].copy_from_slice(&self.camera_pos.x.to_le_bytes());
        data[84..88].copy_from_slice(&self.camera_pos.y.to_le_bytes());
        data[88..92].copy_from_slice(&self.camera_pos.z.to_le_bytes());
        gpu.queue.write_buffer(&self.globals, 0, &data);
    }

    fn update_morphs(&mut self, gpu: &Gpu, state: &MotionState) {
        let expr = map_expressions(&state.blendshapes, &state.voice);
        let names: Vec<(&str, f32)> = if self.model.is_vrm1 {
            expr.vrm1().to_vec()
        } else {
            expr.vrm0().to_vec()
        };
        // Models list both a two-eye blink and one per eye; driving all of them adds up.
        let has = |name: &str| self.model.expressions.get(name).is_some_and(|binds| !binds.is_empty());
        let per_eye = (has("blinkLeft") && has("blinkRight")) || (has("blink_l") && has("blink_r"));
        let mut names = names;
        names.retain(|(name, _)| if per_eye { *name != "blink" } else { !name.starts_with("blink") || *name == "blink" });
        // Optional in-between shape that keeps a half closed lid on the surface of the eye.
        for (full, half) in [("blinkLeft", "blinkLeftHalf"), ("blinkRight", "blinkRightHalf")] {
            if let Some(w) = names.iter().find(|(name, _)| *name == full).map(|(_, w)| *w) {
                names.push((half, 4.0 * w * (1.0 - w)));
            }
        }
        for prim in &mut self.prims {
            let nt = prim.morph_positions.len();
            if nt == 0 {
                continue;
            }
            let mut weights = vec![0.0f32; nt];
            for (name, w) in &names {
                if *w <= 0.001 {
                    continue;
                }
                if let Some(binds) = self.model.expressions.get(*name) {
                    for b in binds {
                        if b.node == prim.node && b.index < nt {
                            weights[b.index] += w * b.weight;
                        }
                    }
                }
            }
            weights.iter_mut().for_each(|w| *w = w.min(1.0));
            let changed = weights
                .iter()
                .zip(prim.last_weights.iter())
                .any(|(a, b)| (a - b).abs() > 0.002);
            if !changed {
                continue;
            }
            prim.last_weights = weights.clone();
            let n = prim.base_positions.len();
            self.vertex_scratch.clear();
            self.vertex_scratch.reserve(n);
            for i in 0..n {
                let mut p = prim.base_positions[i];
                let mut nn = prim.base_normals[i];
                for (t, w) in weights.iter().enumerate() {
                    if *w <= 0.001 {
                        continue;
                    }
                    let dp = prim.morph_positions[t][i];
                    p[0] += dp[0] * w;
                    p[1] += dp[1] * w;
                    p[2] += dp[2] * w;
                    let dn = prim.morph_normals[t][i];
                    nn[0] += dn[0] * w;
                    nn[1] += dn[1] * w;
                    nn[2] += dn[2] * w;
                }
                let len = (nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]).sqrt();
                if len > 1e-6 {
                    nn[0] /= len;
                    nn[1] /= len;
                    nn[2] /= len;
                }
                self.vertex_scratch.push(VrmVertex {
                    pos: p,
                    normal: nn,
                    uv: prim.uvs[i],
                    joints: prim.joints[i],
                    weights: prim.weights[i],
                });
            }
            gpu.queue.write_buffer(&prim.vertex_buffer, 0, as_bytes(&self.vertex_scratch));
        }
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_bind_group(0, &self.globals_bind_group, &[]);
        for blend in [false, true] {
            pass.set_pipeline(if blend { &self.blend_pipeline } else { &self.opaque_pipeline });
            for prim in &self.prims {
                if prim.alpha_blend != blend {
                    continue;
                }
                pass.set_bind_group(1, &prim.bind_group, &[]);
                pass.set_vertex_buffer(0, prim.vertex_buffer.slice(..));
                pass.set_index_buffer(prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..prim.index_count, 0, 0..1);
            }
        }
    }

    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    pub fn joints_bind_group(&self) -> &wgpu::BindGroup {
        &self.joints_bind_group
    }

    pub fn total_joints(&self) -> usize {
        self.total_joints
    }

    pub fn prim_count(&self) -> usize {
        self.prims.len()
    }

    pub fn vertex_capacity(&self) -> usize {
        self.prims.first().map(|p| p.vertex_capacity).unwrap_or(0)
    }
}

/// Human arm segment lengths relative to the shoulder width.
/// Humanoid bones of each finger from the palm outward, in the order of `HandPose::curl`.
const FINGERS: [[&str; 3]; 5] = [
    ["ThumbMetacarpal", "ThumbProximal", "ThumbDistal"],
    ["IndexProximal", "IndexIntermediate", "IndexDistal"],
    ["MiddleProximal", "MiddleIntermediate", "MiddleDistal"],
    ["RingProximal", "RingIntermediate", "RingDistal"],
    ["LittleProximal", "LittleIntermediate", "LittleDistal"],
];
/// Bend of every finger joint in a fist, radians.
const MAX_FINGER_BEND: f32 = 1.35;
const MAX_THUMB_BEND: f32 = 0.5;
/// Relaxed fingers of a hand that is not tracked.
const IDLE_CURL: f32 = 0.2;
/// Further than this a wrist does not go; more means a wrong measurement.
const MAX_WRIST_BEND: f32 = 1.3;

/// Rotation whose x axis is the hand direction and y axis points to the index finger side.
fn hand_basis(forward: Vector3<f32>, across: Vector3<f32>) -> Option<UnitQuaternion<f32>> {
    let x = forward.try_normalize(1e-5)?;
    let y = (across - x * x.dot(&across)).try_normalize(1e-5)?;
    let m = nalgebra::Matrix3::from_columns(&[x, y, x.cross(&y)]);
    Some(UnitQuaternion::from_matrix(&m))
}

/// Split `q` into `swing * twist` with the twist around `axis`.
fn swing_twist(q: &UnitQuaternion<f32>, axis: &Vector3<f32>) -> (UnitQuaternion<f32>, UnitQuaternion<f32>) {
    let along = axis * q.imag().dot(axis);
    let twist = nalgebra::Quaternion::from_parts(q.w, along);
    let twist = UnitQuaternion::try_new(twist, 1e-4).unwrap_or_else(UnitQuaternion::identity);
    (q * twist.inverse(), twist)
}

fn limit_angle(q: &UnitQuaternion<f32>, max: f32) -> UnitQuaternion<f32> {
    let angle = q.angle();
    if angle <= max { *q } else { UnitQuaternion::identity().slerp(q, max / angle) }
}

/// Turn a forearm around the vertical axis so its x changes by `dx`, swinging it to the front.
/// Forearms that point well behind the body are left alone.
fn turn_outward(dir: Vector3<f32>, dx: f32) -> Vector3<f32> {
    let k = ((dir.z + 0.5) / 0.4).clamp(0.0, 1.0);
    let flat = dir.x.hypot(dir.z);
    if k <= 0.0 || flat < 1e-4 || dx.abs() < 1e-5 {
        return dir;
    }
    let x = (dir.x + dx * k).clamp(-flat, flat);
    let z = (flat * flat - x * x).max(0.0).sqrt();
    let turned = Vector3::new(x, dir.y, z);
    // Without a correction z keeps its own value, so ease in with the size of the change.
    let ease = (dx.abs() * k / 0.15).min(1.0);
    blend_direction(dir, turned, ease)
}

fn blend_direction(idle: Vector3<f32>, tracked: Vector3<f32>, weight: f32) -> Vector3<f32> {
    let Some(tracked) = tracked.try_normalize(1e-5) else {
        return idle;
    };
    (idle * (1.0 - weight) + tracked * weight).try_normalize(1e-3).unwrap_or(idle)
}

fn rotation_between(a: &Vector3<f32>, b: &Vector3<f32>) -> UnitQuaternion<f32> {
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot > 0.9999 {
        return UnitQuaternion::identity();
    }
    if dot < -0.9999 {
        // 180 degrees: pick any orthogonal axis.
        let axis = if a.x.abs() < 0.9 {
            a.cross(&Vector3::x_axis())
        } else {
            a.cross(&Vector3::y_axis())
        };
        return UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(axis), std::f32::consts::PI);
    }
    let axis = a.cross(b);
    let axis = nalgebra::Unit::new_normalize(axis);
    UnitQuaternion::from_axis_angle(&axis, dot.acos())
}

/// Gaze value (blendshape units) at which the eyes reach their limit.
/// Limits of the avatar shift (frame widths) and of the log size change.
const MAX_SHIFT: f32 = 0.4;
const MIN_ZOOM: f32 = -0.6;
const MAX_ZOOM: f32 = 0.45;
const FULL_GAZE: f32 = 0.6;

/// Models put the eye pivot anywhere from the eyeball center to deep inside the
/// head, so the same angle moves the iris by very different amounts. Limit the
/// turn by how far the iris travels relative to its own size.
fn eye_limit(model: &VrmModel) -> f32 {
    let mut limit = 0.35f32;
    for name in ["leftEye", "rightEye"] {
        let Some(bone) = model.bone(name) else { continue };
        let pivot = mat_translation(&model.rest_world[bone]);
        let (mut min_x, mut max_x, mut front) = (f32::MAX, f32::MIN, 0.0f32);
        for p in &model.primitives {
            let Some(skin) = p.skin.map(|s| &model.skins[s]) else { continue };
            let Some(joint) = skin.joints.iter().position(|j| *j == bone) else { continue };
            let m = model.rest_world[bone] * skin.inverse_binds[joint];
            for ((pos, joints), weights) in p.positions.iter().zip(&p.joints).zip(&p.weights) {
                let weight: f32 = (0..4).filter(|k| joints[*k] as usize == joint).map(|k| weights[k]).sum();
                if weight > 0.5 {
                    let v = m.transform_point(&nalgebra::Point3::from(*pos));
                    min_x = min_x.min(v.x);
                    max_x = max_x.max(v.x);
                    front = front.max(v.z - pivot.z);
                }
            }
        }
        if max_x > min_x && front > 1e-4 {
            limit = limit.min(0.7 * (max_x - min_x) * 0.5 / front);
        }
    }
    limit
}

fn mat_translation(m: &Matrix4<f32>) -> Vector3<f32> {
    Vector3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)])
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}
