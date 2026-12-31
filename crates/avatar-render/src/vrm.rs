//! VRM 0.x / 1.0 model loader (glTF + VRM extensions).

use anyhow::{Context, Result, anyhow};
use nalgebra::{Matrix4, Quaternion, UnitQuaternion, Vector3};
use serde_json::Value;
use std::collections::HashMap;

/// One glTF node with its rest local transform.
#[derive(Clone, Debug)]
pub struct VrmNode {
    pub name: String,
    pub translation: Vector3<f32>,
    pub rotation: UnitQuaternion<f32>,
    pub scale: Vector3<f32>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
}

/// A morph target bind: apply `weight` of morph target `index` on `node`.
#[derive(Clone, Debug)]
pub struct MorphBind {
    pub node: usize,
    pub index: usize,
    pub weight: f32,
}

/// Material parameters used by the toon shader.
#[derive(Clone, Debug)]
pub struct VrmMaterial {
    pub base_color: [f32; 4],
    pub shade_color: [f32; 3],
    pub toony: f32,
    pub shift: f32,
    pub rim: f32,
    pub rim_power: f32,
    pub base_texture: Option<usize>,
    pub alpha_blend: bool,
    pub double_sided: bool,
}

/// One primitive (draw call) of a VRM mesh.
#[derive(Clone, Debug)]
pub struct VrmPrimitive {
    pub node: usize,
    pub skin: Option<usize>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub joints: Vec<[u32; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    /// Morph target position deltas, one vector per target, each with `positions.len()` entries.
    pub morph_positions: Vec<Vec<[f32; 3]>>,
    pub morph_normals: Vec<Vec<[f32; 3]>>,
    pub material: VrmMaterial,
}

/// Decoded texture image (RGBA8).
#[derive(Clone, Debug)]
pub struct VrmImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A fully parsed VRM model ready for GPU upload.
pub struct VrmModel {
    pub nodes: Vec<VrmNode>,
    pub parents: Vec<Option<usize>>,
    pub humanoid: HashMap<String, usize>,
    pub primitives: Vec<VrmPrimitive>,
    pub expressions: HashMap<String, Vec<MorphBind>>,
    pub images: Vec<VrmImage>,
    pub is_vrm1: bool,
    pub meta_name: String,
    /// Root rotation applied to face +Z (VRM 0.x models face -Z in glTF).
    pub root_rotation: UnitQuaternion<f32>,
    /// Rest global transforms.
    pub rest_world: Vec<Matrix4<f32>>,
    pub rest_world_rot: Vec<UnitQuaternion<f32>>,
    /// Skin joint node indices and inverse bind matrices.
    pub skins: Vec<VrmSkin>,
}

#[derive(Clone, Debug)]
pub struct VrmSkin {
    pub joints: Vec<usize>,
    pub inverse_binds: Vec<Matrix4<f32>>,
}

impl VrmModel {
    pub fn load(bytes: &[u8]) -> Result<Self> {
        let (doc, buffers, import_images) = gltf::import_slice(bytes).context("parse VRM/glTF")?;
        let doc = &doc;
        let buffers = &buffers;
        let ext = doc.extensions().cloned().unwrap_or_default();

        let vrm1 = ext.get("VRMC_vrm").cloned();
        let vrm0 = ext.get("VRM").cloned();
        let is_vrm1 = vrm1.is_some();
        let vrm = vrm1.as_ref().or(vrm0.as_ref()).ok_or_else(|| anyhow!("not a VRM file: no VRM extension"))?;

        // Nodes.
        let mut nodes = Vec::new();
        for node in doc.nodes() {
            let (t, r, s) = match node.transform() {
                gltf::scene::Transform::Matrix { matrix } => {
                    let m = Matrix4::from_fn(|r, c| matrix[c][r]);
                    let t = Vector3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]);
                    let sx = Vector3::new(m[(0, 0)], m[(1, 0)], m[(2, 0)]);
                    let sy = Vector3::new(m[(0, 1)], m[(1, 1)], m[(2, 1)]);
                    let sz = Vector3::new(m[(0, 2)], m[(1, 2)], m[(2, 2)]);
                    let s = Vector3::new(sx.norm(), sy.norm(), sz.norm());
                    let rot = nalgebra::Matrix3::from_columns(&[
                        sx / s.x.max(1e-6),
                        sy / s.y.max(1e-6),
                        sz / s.z.max(1e-6),
                    ]);
                    let q = UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(rot));
                    (t, q, s)
                }
                gltf::scene::Transform::Decomposed {
                    translation,
                    rotation,
                    scale,
                } => (
                    Vector3::from(translation),
                    UnitQuaternion::new_normalize(Quaternion::new(
                        rotation[3], rotation[0], rotation[1], rotation[2],
                    )),
                    Vector3::from(scale),
                ),
            };
            nodes.push(VrmNode {
                name: node.name().unwrap_or("").to_string(),
                translation: t,
                rotation: r,
                scale: s,
                mesh: node.mesh().map(|m| m.index()),
                skin: node.skin().map(|s| s.index()),
            });
        }
        let mut parents = vec![None; nodes.len()];
        for node in doc.nodes() {
            for child in node.children() {
                parents[child.index()] = Some(node.index());
            }
        }

        let root_rotation = if is_vrm1 {
            UnitQuaternion::identity()
        } else {
            // VRM 0.x models face -Z in glTF; rotate to face +Z.
            UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f32::consts::PI)
        };

        // Rest world transforms.
        let mut rest_world = vec![Matrix4::identity(); nodes.len()];
        let mut rest_world_rot = vec![UnitQuaternion::identity(); nodes.len()];
        fn compute_world(
            i: usize,
            nodes: &[VrmNode],
            parents: &[Option<usize>],
            root_rot: &UnitQuaternion<f32>,
            out: &mut [Matrix4<f32>],
            out_rot: &mut [UnitQuaternion<f32>],
        ) {
            let n = &nodes[i];
            let local = Matrix4::new_translation(&n.translation)
                * n.rotation.to_homogeneous()
                * Matrix4::new_nonuniform_scaling(&n.scale);
            match parents[i] {
                Some(p) => {
                    out[i] = out[p] * local;
                    out_rot[i] = out_rot[p] * n.rotation;
                }
                None => {
                    out[i] = root_rot.to_homogeneous() * local;
                    out_rot[i] = *root_rot * n.rotation;
                }
            }
            for (j, p) in parents.iter().enumerate() {
                if *p == Some(i) {
                    compute_world(j, nodes, parents, root_rot, out, out_rot);
                }
            }
        }
        for i in 0..nodes.len() {
            if parents[i].is_none() {
                compute_world(i, &nodes, &parents, &root_rotation, &mut rest_world, &mut rest_world_rot);
            }
        }

        // Humanoid bones.
        let mut humanoid = HashMap::new();
        if is_vrm1 {
            if let Some(bones) = vrm.pointer("/humanoid/humanBones").and_then(|v| v.as_object()) {
                for (name, v) in bones {
                    if let Some(idx) = v.get("node").and_then(|n| n.as_u64()) {
                        humanoid.insert(name.clone(), idx as usize);
                    }
                }
            }
        } else if let Some(bones) = vrm.pointer("/humanoid/humanBones").and_then(|v| v.as_array()) {
            for b in bones {
                let name = b.get("bone").and_then(|v| v.as_str()).unwrap_or("");
                let idx = b.get("node").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if !name.is_empty() {
                    humanoid.insert(name.to_string(), idx);
                }
            }
        }

        // Expressions.
        let mut expressions: HashMap<String, Vec<MorphBind>> = HashMap::new();
        if is_vrm1 {
            for group in ["/expressions/custom", "/expressions/preset"] {
                for (name, expr) in vrm.pointer(group).and_then(|v| v.as_object()).into_iter().flatten() {
                    let mut binds = Vec::new();
                    if let Some(arr) = expr.get("morphTargetBinds").and_then(|v| v.as_array()) {
                        for b in arr {
                            let node = b.get("node").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let index = b.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                            let weight = b.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                            binds.push(MorphBind { node, index, weight });
                        }
                    }
                    expressions.insert(name.clone(), binds);
                }
            }
        } else if let Some(groups) = vrm.pointer("/blendShapeMaster/blendShapeGroups").and_then(|v| v.as_array()) {
            // Map glTF mesh index -> node indices that reference it.
            let mut mesh_nodes: HashMap<usize, Vec<usize>> = HashMap::new();
            for (ni, n) in nodes.iter().enumerate() {
                if let Some(m) = n.mesh {
                    mesh_nodes.entry(m).or_default().push(ni);
                }
            }
            for g in groups {
                let name = g.get("presetName").and_then(|v| v.as_str()).unwrap_or("");
                if name.is_empty() || name == "unknown" {
                    continue;
                }
                let mut binds = Vec::new();
                if let Some(arr) = g.get("binds").and_then(|v| v.as_array()) {
                    for b in arr {
                        let mesh = b.get("mesh").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let index = b.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let weight = b.get("weight").and_then(|v| v.as_f64()).unwrap_or(100.0) as f32 / 100.0;
                        if let Some(ns) = mesh_nodes.get(&mesh) {
                            for &node in ns {
                                binds.push(MorphBind { node, index, weight });
                            }
                        }
                    }
                }
                expressions.insert(name.to_string(), binds);
            }
        }

        // Skins.
        let mut skins = Vec::new();
        for skin in doc.skins() {
            let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            let ibm = skin
                .reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()))
                .read_inverse_bind_matrices()
                .map(|it| {
                    it.map(|m| Matrix4::from_fn(|r, c| m[c][r]))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            skins.push(VrmSkin {
                joints,
                inverse_binds: ibm,
            });
        }

        // Images.
        let mut images = Vec::new();
        for img in &import_images {
            let rgba = match img.format {
                gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
                gltf::image::Format::R8G8B8 => {
                    let mut out = Vec::with_capacity(img.pixels.len() / 3 * 4);
                    for px in img.pixels.chunks(3) {
                        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                    }
                    out
                }
                _ => {
                    // Decode with the image crate for other formats.
                    let dyn_img = image::load_from_memory(&img.pixels)
                        .map(|i| i.to_rgba8())
                        .unwrap_or_else(|_| image::RgbaImage::new(1, 1));
                    let (w, h) = dyn_img.dimensions();
                    images.push(VrmImage {
                        width: w,
                        height: h,
                        rgba: dyn_img.into_raw(),
                    });
                    continue;
                }
            };
            images.push(VrmImage {
                width: img.width,
                height: img.height,
                rgba,
            });
        }

        // Material properties (VRM 0.x MToon parameters).
        let mut vrm0_materials: Vec<Value> = Vec::new();
        if !is_vrm1 {
            if let Some(arr) = vrm.pointer("/materialProperties").and_then(|v| v.as_array()) {
                vrm0_materials = arr.clone();
            }
        }

        // Primitives.
        let mut primitives = Vec::new();
        for node in doc.nodes() {
            let Some(mesh) = node.mesh() else { continue };
            for prim in mesh.primitives() {
                let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
                let positions: Vec<[f32; 3]> = reader
                    .read_positions()
                    .map(|it| it.collect())
                    .unwrap_or_default();
                if positions.is_empty() {
                    continue;
                }
                let n = positions.len();
                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|it| it.collect())
                    .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; n]);
                let uvs: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|it| it.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; n]);
                let joints: Vec<[u32; 4]> = reader
                    .read_joints(0)
                    .map(|it| {
                        it.into_u16()
                            .map(|j| [j[0] as u32, j[1] as u32, j[2] as u32, j[3] as u32])
                            .collect()
                    })
                    .unwrap_or_else(|| vec![[0; 4]; n]);
                let weights: Vec<[f32; 4]> = reader
                    .read_weights(0)
                    .map(|it| it.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0; 4]; n]);
                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|it| it.into_u32().collect())
                    .unwrap_or_else(|| (0..n as u32).collect());

                let mut morph_positions = Vec::new();
                let mut morph_normals = Vec::new();
                for (pos_disp, norm_disp, _) in reader.read_morph_targets() {
                    let mut p = vec![[0.0f32; 3]; n];
                    if let Some(d) = pos_disp {
                        for (i, v) in d.enumerate().take(n) {
                            p[i] = v;
                        }
                    }
                    let mut nn = vec![[0.0f32; 3]; n];
                    if let Some(d) = norm_disp {
                        for (i, v) in d.enumerate().take(n) {
                            nn[i] = v;
                        }
                    }
                    morph_positions.push(p);
                    morph_normals.push(nn);
                }

                let material = prim.material();
                let pbr = material.pbr_metallic_roughness();
                let base_color = pbr.base_color_factor();
                let base_texture = pbr.base_color_texture().map(|t| t.texture().source().index());
                let alpha_blend = matches!(material.alpha_mode(), gltf::material::AlphaMode::Blend);
                // Shade multiplier (applied to the textured base color in the shader).
                let mut shade_color = [0.72f32, 0.72f32, 0.72f32];
                let mut toony = 0.9f32;
                let mut shift = -0.05f32;
                let mut rim = 0.0f32;
                let mut rim_power = 5.0f32;
                if is_vrm1 {
                    if let Some(mtoon) = material.extensions().and_then(|e| e.get("VRMC_materials_mtoon")) {
                        if let Some(c) = mtoon.get("shadeColorFactor").and_then(|v| v.as_array()) {
                            if c.len() >= 3 {
                                shade_color = [
                                    c[0].as_f64().unwrap_or(0.0) as f32,
                                    c[1].as_f64().unwrap_or(0.0) as f32,
                                    c[2].as_f64().unwrap_or(0.0) as f32,
                                ];
                            }
                        }
                        toony = mtoon.get("shadingToonyFactor").and_then(|v| v.as_f64()).unwrap_or(0.9) as f32;
                        shift = mtoon.get("shadingShiftFactor").and_then(|v| v.as_f64()).unwrap_or(-0.05) as f32;
                        if let Some(c) = mtoon.get("parametricRimColorFactor").and_then(|v| v.as_array()) {
                            if c.len() >= 3 {
                                rim = (c[0].as_f64().unwrap_or(0.0) + c[1].as_f64().unwrap_or(0.0) + c[2].as_f64().unwrap_or(0.0)) as f32 / 3.0;
                            }
                        }
                        rim_power = mtoon.get("parametricRimFresnelPowerFactor").and_then(|v| v.as_f64()).unwrap_or(5.0) as f32;
                    }
                } else if let Some(m) = vrm0_materials.get(material.index().unwrap_or(0)) {
                    if let Some(v) = m.pointer("/vectorProperties/_ShadeColor").and_then(|v| v.as_array()) {
                        if v.len() >= 3 {
                            shade_color = [
                                v[0].as_f64().unwrap_or(0.0) as f32,
                                v[1].as_f64().unwrap_or(0.0) as f32,
                                v[2].as_f64().unwrap_or(0.0) as f32,
                            ];
                        }
                    }
                    if let Some(v) = m.pointer("/floatProperties/_ShadeToony").and_then(|v| v.as_f64()) {
                        toony = v as f32;
                    }
                    if let Some(v) = m.pointer("/floatProperties/_ShadeShift").and_then(|v| v.as_f64()) {
                        shift = v as f32;
                    }
                }
                primitives.push(VrmPrimitive {
                    node: node.index(),
                    skin: node.skin().map(|s| s.index()),
                    positions,
                    normals,
                    uvs,
                    joints,
                    weights,
                    indices,
                    morph_positions,
                    morph_normals,
                    material: VrmMaterial {
                        base_color,
                        shade_color,
                        toony,
                        shift,
                        rim,
                        rim_power,
                        base_texture: base_texture,
                        alpha_blend,
                        double_sided: material.double_sided(),
                    },
                });
            }
        }

        let meta_name = vrm
            .pointer("/meta/name")
            .or_else(|| vrm.pointer("/meta/title"))
            .and_then(|v| v.as_str())
            .unwrap_or("VRM")
            .to_string();

        Ok(Self {
            nodes,
            parents,
            humanoid,
            primitives,
            expressions,
            images,
            is_vrm1,
            meta_name,
            root_rotation,
            rest_world,
            rest_world_rot,
            skins,
        })
    }

    pub fn bone(&self, name: &str) -> Option<usize> {
        self.humanoid.get(name).copied()
    }
}
