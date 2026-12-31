//! Convert a Source engine model (.mdl + .vvd + .vtx + .vtf) into a GLB for `vrm_pack`.
//!
//! usage: mdl_import <model.mdl> <texture dir> <spec.json> <out.glb>
//!
//! The avatar spec carries an extra `source` section:
//! {
//!   "height": 1.6,                          // metres, measured over the kept meshes
//!   "bodygroups": { "Scarf": 1 },           // choice per group, 0 when omitted
//!   "skip_materials": ["Blush"],
//!   "textures": { "eyes1": "eye1" },        // material -> .vtf stem, same name when omitted
//!   "unlit": ["eyes1"],
//!   "split": ["Blinks"],                    // also emit <name>_L and <name>_R halves
//!   "texture_size": 2048
//! }
//! Only the morph targets named in `expressions` are exported.

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use vformats::{Limits, mdl, vtf};

/// The model is Z-up and faces -Y; glTF is Y-up and VRM faces +Z.
fn axes(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Little-endian reads for what `vformats` lacks: flexes and the v49 .vtx layout.
struct Raw<'a>(&'a [u8]);

impl<'a> Raw<'a> {
    fn bytes<const N: usize>(&self, at: usize) -> Result<[u8; N]> {
        let slice = self.0.get(at..at + N).context("offset outside the file")?;
        Ok(slice.try_into().unwrap())
    }
    fn i32(&self, at: usize) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes(at)?))
    }
    fn size(&self, at: usize) -> Result<usize> {
        usize::try_from(self.i32(at)?).context("negative offset")
    }
    fn u16(&self, at: usize) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(at)?))
    }
    /// Half-precision float.
    fn f16(&self, at: usize) -> Result<f32> {
        let bits = self.u16(at)?;
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let (exponent, fraction) = ((bits >> 10 & 31) as i32, (bits & 1023) as f32 / 1024.0);
        Ok(sign * if exponent == 0 { fraction * 2f32.powi(-14) } else { (1.0 + fraction) * 2f32.powi(exponent - 15) })
    }
    fn text(&self, at: usize) -> Result<String> {
        let tail = self.0.get(at..).context("string outside the file")?;
        let end = tail.iter().position(|b| *b == 0).unwrap_or(tail.len());
        Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
    }
    /// Structures reference their name relative to their own start.
    fn name(&self, at: usize) -> Result<String> {
        self.text(at + self.size(at)?)
    }
}

#[derive(Clone, Copy)]
struct Delta {
    vertex: usize,
    position: [f32; 3],
    normal: [f32; 3],
}

/// Vertex deltas of one mesh, keyed by flex name.
fn read_flexes(raw: &Raw, mesh: usize, names: &[String]) -> Result<HashMap<String, Vec<Delta>>> {
    let mut out: HashMap<String, Vec<Delta>> = HashMap::new();
    let (count, start) = (raw.size(mesh + 16)?, mesh + raw.size(mesh + 20)?);
    for f in 0..count {
        let flex = start + f * 60;
        let (left, right) = (raw.size(flex)?, raw.size(flex + 28)?);
        let (verts, data) = (raw.size(flex + 20)?, flex + raw.size(flex + 24)?);
        let stride = if raw.bytes::<1>(flex + 32)?[0] == 1 { 18 } else { 16 };
        for v in 0..verts {
            let at = data + v * stride;
            let read = |o: usize| -> Result<[f32; 3]> {
                Ok([raw.f16(at + o)?, raw.f16(at + o + 2)?, raw.f16(at + o + 4)?])
            };
            let delta = Delta {
                vertex: raw.u16(at)? as usize,
                position: read(4)?,
                normal: read(10)?,
            };
            let side = raw.bytes::<1>(at + 3)?[0] as f32 / 255.0;
            let mut push = |desc: usize, k: f32| {
                if let Some(name) = names.get(desc) {
                    out.entry(name.clone()).or_default().push(Delta {
                        position: delta.position.map(|c| c * k),
                        normal: delta.normal.map(|c| c * k),
                        ..delta
                    });
                }
            };
            if right == 0 {
                push(left, 1.0);
            } else {
                push(left, 1.0 - side);
                push(right, side);
            }
        }
    }
    Ok(out)
}

/// Triangle list of one mesh at full detail, as mesh-local vertex numbers.
fn read_triangles(vtx: &Raw, part: usize, model: usize, mesh: usize, version: i32) -> Result<Vec<usize>> {
    // Version 49 appended two topology fields to every strip group.
    let group_size = if version >= 49 { 33 } else { 25 };
    let part = vtx.size(32)? + part * 8;
    let model = part + vtx.size(part + 4)? + model * 8;
    let lod = model + vtx.size(model + 4)?;
    let mesh = lod + vtx.size(lod + 4)? + mesh * 9;
    let mut out = Vec::new();
    for g in 0..vtx.size(mesh)? {
        let group = mesh + vtx.size(mesh + 4)? + g * group_size;
        let (vertices, indices) = (group + vtx.size(group + 4)?, group + vtx.size(group + 12)?);
        for i in 0..vtx.size(group + 8)? {
            let vertex = vtx.u16(indices + i * 2)? as usize;
            out.push(vtx.u16(vertices + vertex * 9 + 4)? as usize);
        }
    }
    Ok(out)
}

/// GLB buffer under construction.
#[derive(Default)]
struct Buffer {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Buffer {
    fn view(&mut self, bytes: &[u8]) -> usize {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0);
        }
        self.views.push(json!({ "buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len() }));
        self.bin.extend_from_slice(bytes);
        self.views.len() - 1
    }
    fn accessor(&mut self, bytes: &[u8], component: u32, kind: &str, count: usize) -> usize {
        let view = self.view(bytes);
        self.accessors
            .push(json!({ "bufferView": view, "componentType": component, "type": kind, "count": count }));
        self.accessors.len() - 1
    }
    fn floats<const N: usize>(&mut self, data: &[[f32; N]], kind: &str) -> usize {
        let bytes: Vec<u8> = data.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
        self.accessor(&bytes, 5126, kind, data.len())
    }
    fn positions(&mut self, data: &[[f32; 3]]) -> usize {
        let id = self.floats(data, "VEC3");
        let edge = |f: fn(f32, f32) -> f32, init: f32| {
            data.iter().fold([init; 3], |m, p| [f(m[0], p[0]), f(m[1], p[1]), f(m[2], p[2])])
        };
        self.accessors[id]["min"] = json!(edge(f32::min, f32::INFINITY));
        self.accessors[id]["max"] = json!(edge(f32::max, f32::NEG_INFINITY));
        id
    }
    /// Morph deltas: only the vertices that move are stored.
    fn sparse(&mut self, data: &[[f32; 3]]) -> usize {
        let mut moved: Vec<usize> = (0..data.len()).filter(|&i| data[i] != [0.0; 3]).collect();
        if moved.is_empty() {
            // glTF readers reject an accessor without any data.
            moved.push(0);
        }
        let indices: Vec<u8> = moved.iter().flat_map(|&i| (i as u32).to_le_bytes()).collect();
        let values: Vec<u8> = moved.iter().flat_map(|&i| data[i]).flat_map(f32::to_le_bytes).collect();
        let edge = |f: fn(f32, f32) -> f32| {
            data.iter().fold([0.0; 3], |m, p| [f(m[0], p[0]), f(m[1], p[1]), f(m[2], p[2])])
        };
        let (indices, values) = (self.view(&indices), self.view(&values));
        self.accessors.push(json!({
            "componentType": 5126, "type": "VEC3", "count": data.len(),
            "min": edge(f32::min), "max": edge(f32::max),
            "sparse": {
                "count": moved.len(),
                "indices": { "bufferView": indices, "componentType": 5125 },
                "values": { "bufferView": values }
            }
        }));
        self.accessors.len() - 1
    }
}

struct Part {
    name: String,
    material: String,
    vertices: Vec<mdl::VvdVertex>,
    indices: Vec<u32>,
    morphs: Vec<(String, Vec<[f32; 3]>, Vec<[f32; 3]>)>,
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

fn load_texture(dir: &Path, stem: &str, size: u32) -> Result<Vec<u8>> {
    let path = dir.join(format!("{}.vtf", stem.to_lowercase()));
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let img = vtf::parse(&bytes, &Limits::default())?.decode_rgba(0, 0, 0, &Limits::default())?;
    let mut img = image::RgbaImage::from_raw(img.width, img.height, img.rgba).context("texture size mismatch")?;
    // Source keeps masks in the alpha channel of opaque textures.
    img.pixels_mut().for_each(|p| p[3] = 255);
    if img.width() > size {
        let h = img.height() * size / img.width();
        img = image::imageops::resize(&img, size, h, image::imageops::FilterType::Triangle);
    }
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img).to_rgb8().write_to(&mut png, image::ImageFormat::Png)?;
    Ok(png.into_inner())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        bail!("usage: mdl_import <model.mdl> <texture dir> <spec.json> <out.glb>");
    }
    let path = Path::new(&args[1]);
    let textures = Path::new(&args[2]);
    let spec: Value = serde_json::from_str(&fs::read_to_string(&args[3])?)?;
    let source = &spec["source"];

    let limits = Limits::default();
    let bytes = fs::read(path)?;
    let model = mdl::parse_mdl(&bytes, &limits)?;
    let vvd = mdl::parse_vvd(&fs::read(path.with_extension("vvd"))?, &limits)?;
    let strips = fs::read(path.with_extension("dx90.vtx"))?;
    let vtx = Raw(&strips);
    let checksum = vtx.i32(16)? as u32;
    ensure!(model.checksum == vvd.checksum && model.checksum == checksum, "files belong to different models");

    let raw = Raw(&bytes);
    let flex_names = (0..raw.size(260)?)
        .map(|i| raw.name(raw.size(264)? + i * 4))
        .collect::<Result<Vec<_>>>()?;
    let wanted: BTreeSet<String> = spec["expressions"]
        .as_object()
        .into_iter()
        .flat_map(|e| e.values())
        .flat_map(|binds| binds.as_array().cloned().unwrap_or_default())
        .filter_map(|b| b[0].as_str().map(String::from))
        .collect();
    let split = strings(&source["split"]);
    let skip = strings(&source["skip_materials"]);
    let unlit = strings(&source["unlit"]);

    let mut parts: Vec<Part> = Vec::new();
    for (g, group) in model.body_parts.iter().enumerate() {
        let at = raw.size(236)? + g * 16;
        let name = raw.name(at)?;
        let choice = source["bodygroups"][&name].as_u64().unwrap_or(0) as usize;
        ensure!(choice < group.models.len(), "{name}: no choice {choice}");
        let model_at = at + raw.size(at + 12)? + choice * 148;
        let first_vertex = raw.size(model_at + 84)? / 48;
        for m in 0..raw.size(model_at + 72)? {
            let mesh_at = model_at + raw.size(model_at + 76)? + m * 116;
            let material = model.textures[raw.size(mesh_at)?].clone();
            if skip.contains(&material) {
                continue;
            }
            let base = first_vertex + raw.size(mesh_at + 12)?;
            let mut part = Part {
                name: format!("{name} {material}"),
                material,
                vertices: Vec::new(),
                indices: Vec::new(),
                morphs: Vec::new(),
            };
            let mut remap: HashMap<usize, u32> = HashMap::new();
            for local in read_triangles(&vtx, g, choice, m, model.version)? {
                let id = *remap.entry(local).or_insert_with(|| {
                    part.vertices.push(vvd.vertices[base + local].clone());
                    part.vertices.len() as u32 - 1
                });
                part.indices.push(id);
            }
            // The axis change keeps handedness, but Source winds triangles clockwise.
            part.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));

            let mut flexes = read_flexes(&raw, mesh_at, &flex_names)?;
            for name in &split {
                let Some(all) = flexes.get(name).cloned() else { continue };
                // The character's left is +X in the model.
                let half = |sign: f32| -> Vec<Delta> {
                    all.iter()
                        .filter(|d| vvd.vertices[base + d.vertex].position[0] * sign > 0.0)
                        .copied()
                        .collect()
                };
                flexes.insert(format!("{name}_L"), half(1.0));
                flexes.insert(format!("{name}_R"), half(-1.0));
            }
            // Bulging eyes would hide lids that are half way down, so they sink as the lids close.
            if let Some(sink) = source["sink"][&part.material].as_f64() {
                for (suffix, side) in [("", 0.0), ("_L", 1.0), ("_R", -1.0f32)] {
                    let deltas = remap
                        .keys()
                        .filter(|&&v| vvd.vertices[base + v].position[0] * side >= 0.0)
                        .map(|&vertex| Delta { vertex, position: [0.0, sink as f32, 0.0], normal: [0.0; 3] })
                        .collect();
                    flexes.insert(format!("Blinks{suffix}"), deltas);
                }
                let edge = |f: fn(f32, f32) -> f32| {
                    part.vertices.iter().map(|v| v.position).reduce(|a, b| [0, 1, 2].map(|i| f(a[i], b[i])))
                };
                println!("  {}: {:?} .. {:?}", part.material, edge(f32::min), edge(f32::max));
            }
            for name in &wanted {
                let Some(deltas) = flexes.get(name) else { continue };
                let mut p = vec![[0.0; 3]; part.vertices.len()];
                let mut n = p.clone();
                for d in deltas {
                    if let Some(&id) = remap.get(&d.vertex) {
                        p[id as usize] = d.position;
                        n[id as usize] = d.normal;
                    }
                }
                let peak = p.iter().flatten().fold(0.0f32, |a, b| a.max(b.abs()));
                println!("  {name}: {} deltas, largest {peak:.2}", deltas.len());
                part.morphs.push((name.clone(), p, n));
            }
            parts.push(part);
        }
    }

    // A morph moves lids along a straight line, through the eyeball. The extra "_half" shape
    // lifts them back onto the eye; the renderer adds it in the middle of a blink.
    let eyes: Vec<[f32; 3]> = parts
        .iter()
        .filter(|p| source["sink"][&p.material].is_number())
        .flat_map(|p| p.vertices.iter().map(|v| v.position))
        .collect();
    for (suffix, side) in [("_L", 1.0), ("_R", -1.0f32)] {
        let own = || eyes.iter().copied().filter(|p| p[0] * side > 0.0);
        let (Some(a), Some(b)) = (
            own().reduce(|a, b| [0, 1, 2].map(|i| a[i].min(b[i]))),
            own().reduce(|a, b| [0, 1, 2].map(|i| a[i].max(b[i]))),
        ) else {
            continue;
        };
        let center = [0, 1, 2].map(|i| (a[i] + b[i]) / 2.0);
        let length = |v: [f32; 3]| v.iter().map(|c| c * c).sum::<f32>().sqrt();
        for part in parts.iter_mut().filter(|p| !source["sink"][&p.material].is_number()) {
            let Some((_, deltas, _)) = part.morphs.iter().find(|m| m.0 == format!("Blinks{suffix}")) else { continue };
            let lift: Vec<[f32; 3]> = part
                .vertices
                .iter()
                .zip(deltas)
                .map(|(v, d)| {
                    let travel = length(*d);
                    if travel < 1e-4 {
                        return [0.0; 3];
                    }
                    let start = [0, 1, 2].map(|i| v.position[i] - center[i]);
                    let end = [0, 1, 2].map(|i| start[i] + d[i]);
                    let middle = [0, 1, 2].map(|i| start[i] + d[i] / 2.0);
                    // The front of the model is -Y; the nudge decides which way round to go.
                    let toward = [middle[0], middle[1] - travel * 0.2, middle[2]];
                    let radius = (length(start) + length(end)) / 2.0 / length(toward).max(1e-4);
                    [0, 1, 2].map(|i| toward[i] * radius - middle[i])
                })
                .collect();
            let still = vec![[0.0; 3]; lift.len()];
            part.morphs.push((format!("Blinks{suffix}_half"), lift, still));
        }
    }

    let heights = || parts.iter().flat_map(|p| p.vertices.iter().map(|v| v.position[2]));
    let (low, high) = (heights().fold(f32::INFINITY, f32::min), heights().fold(f32::NEG_INFINITY, f32::max));
    let scale = source["height"].as_f64().unwrap_or(1.6) as f32 / (high - low);
    let place = |p: [f32; 3]| axes([p[0], p[1], p[2] - low]).map(|c| c * scale);

    // Bones become plain translations: VRM wants unrotated joints in the rest pose.
    let bone_at: Vec<[f32; 3]> = model
        .bones
        .iter()
        .map(|b| {
            let m = &b.pose_to_bone;
            place([0, 1, 2].map(|c| -(0..3).map(|r| m[r][c] * m[r][3]).sum::<f32>()))
        })
        .collect();
    let mut buf = Buffer::default();
    let mut nodes: Vec<Value> = Vec::new();
    let mut roots: Vec<usize> = Vec::new();
    for (i, b) in model.bones.iter().enumerate() {
        let parent = usize::try_from(b.parent).ok();
        let from = parent.map_or([0.0; 3], |p| bone_at[p]);
        let children: Vec<usize> =
            model.bones.iter().enumerate().filter(|(_, c)| c.parent == i as i32).map(|(c, _)| c).collect();
        let t = [0, 1, 2].map(|c| bone_at[i][c] - from[c]);
        let mut node = json!({ "name": b.name, "translation": t });
        if !children.is_empty() {
            node["children"] = json!(children);
        }
        nodes.push(node);
        if parent.is_none() {
            roots.push(i);
        }
    }
    let binds: Vec<[f32; 16]> = bone_at
        .iter()
        .map(|p| [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -p[0], -p[1], -p[2], 1.])
        .collect();
    let inverse = buf.floats(&binds, "MAT4");

    let size = source["texture_size"].as_u64().unwrap_or(2048) as u32;
    let (mut materials, mut images, mut meshes) = (Vec::new(), Vec::new(), Vec::new());
    let mut material_ids: HashMap<String, usize> = HashMap::new();
    for part in &parts {
        let material = match material_ids.get(&part.material) {
            Some(&id) => id,
            None => {
                let stem = source["textures"][&part.material].as_str().unwrap_or(&part.material);
                let view = buf.view(&load_texture(textures, stem, size)?);
                images.push(json!({ "bufferView": view, "mimeType": "image/png", "name": stem }));
                let shade = if unlit.contains(&part.material) { 1.0 } else { 0.72 };
                materials.push(json!({
                    "name": part.material,
                    "doubleSided": true,
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": images.len() - 1 }, "metallicFactor": 0.0
                    },
                    "extensions": { "VRMC_materials_mtoon": {
                        "specVersion": "1.0", "shadeColorFactor": [shade, shade, shade],
                        "shadingToonyFactor": 0.9, "shadingShiftFactor": -0.05
                    } }
                }));
                material_ids.insert(part.material.clone(), materials.len() - 1);
                materials.len() - 1
            }
        };
        let v = &part.vertices;
        let position = buf.positions(&v.iter().map(|v| place(v.position)).collect::<Vec<_>>());
        let normal = buf.floats(&v.iter().map(|v| axes(v.normal)).collect::<Vec<_>>(), "VEC3");
        let uv = buf.floats(&v.iter().map(|v| v.uv).collect::<Vec<_>>(), "VEC2");
        let (mut joints, mut weights) = (Vec::new(), Vec::new());
        for v in v {
            let n = (v.bone_count as usize).clamp(1, 3);
            let total: f32 = v.weights[..n].iter().sum::<f32>().max(1e-6);
            for k in 0..4 {
                let used = k < n;
                joints.extend_from_slice(&(if used { v.bones[k] as u16 } else { 0 }).to_le_bytes());
                weights.extend_from_slice(&(if used { v.weights[k] / total } else { 0.0 }).to_le_bytes());
            }
        }
        let joints = buf.accessor(&joints, 5123, "VEC4", v.len());
        let weights = buf.accessor(&weights, 5126, "VEC4", v.len());
        let index: Vec<u8> = part.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index = buf.accessor(&index, 5125, "SCALAR", part.indices.len());
        let mut primitive = json!({
            "attributes": {
                "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv, "JOINTS_0": joints, "WEIGHTS_0": weights
            },
            "indices": index, "material": material
        });
        let mut mesh = json!({ "name": part.name });
        if !part.morphs.is_empty() {
            let mut targets = Vec::new();
            for (_, p, n) in &part.morphs {
                let p = buf.sparse(&p.iter().map(|d| axes(*d).map(|c| c * scale)).collect::<Vec<_>>());
                let n = buf.sparse(&n.iter().map(|d| axes(*d)).collect::<Vec<_>>());
                targets.push(json!({ "POSITION": p, "NORMAL": n }));
            }
            primitive["targets"] = json!(targets);
            mesh["extras"] = json!({ "targetNames": part.morphs.iter().map(|m| &m.0).collect::<Vec<_>>() });
        }
        mesh["primitives"] = json!([primitive]);
        meshes.push(mesh);
        roots.push(nodes.len());
        nodes.push(json!({ "name": part.name, "mesh": meshes.len() - 1, "skin": 0 }));
        println!(
            "{:32} {:6} vertices {:6} triangles {:3} morphs",
            part.name,
            v.len(),
            part.indices.len() / 3,
            part.morphs.len()
        );
    }

    let doc = json!({
        "asset": { "version": "2.0", "generator": "avatar-cam mdl_import" },
        "scene": 0,
        "scenes": [{ "nodes": roots }],
        "nodes": nodes,
        "meshes": meshes,
        "skins": [{ "joints": (0..model.bones.len()).collect::<Vec<_>>(), "inverseBindMatrices": inverse }],
        "materials": materials,
        "textures": (0..images.len()).map(|i| json!({ "source": i })).collect::<Vec<_>>(),
        "images": images,
        "accessors": buf.accessors,
        "bufferViews": buf.views,
        "buffers": [{ "byteLength": buf.bin.len() }],
        "extensionsUsed": ["VRMC_materials_mtoon"]
    });
    let mut text = serde_json::to_vec(&doc)?;
    text.resize(text.len().next_multiple_of(4), b' ');
    buf.bin.resize(buf.bin.len().next_multiple_of(4), 0);
    let mut out = Vec::new();
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((28 + text.len() + buf.bin.len()) as u32).to_le_bytes());
    for (kind, data) in [(b"JSON", &text), (b"BIN\0", &buf.bin)] {
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
    }
    fs::write(&args[4], &out)?;
    println!("wrote {} ({} bytes)", args[4], out.len());
    Ok(())
}
