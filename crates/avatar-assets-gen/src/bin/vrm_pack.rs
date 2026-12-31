//! Wrap a GLB exported from Blender into a VRM 1.0 file (VRMC_vrm extension).
//!
//! usage: vrm_pack <in.glb> <spec.json> <out.vrm>
//!
//! Spec format:
//! {
//!   "meta": { "name": "...", "version": "1.0", "authors": ["..."], "licenseUrl": "..." },
//!   "humanoid": { "hips": "pelvis", "spine": "spine", ... },
//!   "expressions": { "aa": [["a", 1.0]], "happy": [[":)", 1.0], ["SmileEyes", 1.0]] },
//!   "recolor": "twm"   // optional: The World Machine palette of the Niko v6 model
//! }

use anyhow::{Context, Result, anyhow, bail};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::fs;

const GLB_MAGIC: u32 = 0x4654_6C67;
const CHUNK_JSON: u32 = 0x4E4F_534A;
const CHUNK_BIN: u32 = 0x004E_4942;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: vrm_pack <in.glb> <spec.json> <out.vrm>");
        std::process::exit(2);
    }
    let glb = fs::read(&args[1]).with_context(|| format!("read {}", args[1]))?;
    let spec: Value = serde_json::from_str(&fs::read_to_string(&args[2])?)?;
    let out = pack(&glb, &spec)?;
    fs::write(&args[3], out)?;
    println!("wrote {} ({} bytes)", args[3], fs::metadata(&args[3])?.len());
    Ok(())
}

fn pack(glb: &[u8], spec: &Value) -> Result<Vec<u8>> {
    if glb.len() < 12 {
        bail!("file too small for GLB");
    }
    let magic = u32::from_le_bytes(glb[0..4].try_into().unwrap());
    if magic != GLB_MAGIC {
        bail!("not a GLB file");
    }
    let total = u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize;
    let mut offset = 12usize;
    let mut json_bytes: &[u8] = &[];
    let mut bin_bytes: std::borrow::Cow<[u8]> = (&[][..]).into();
    while offset + 8 <= total && offset + 8 <= glb.len() {
        let len = u32::from_le_bytes(glb[offset..offset + 4].try_into().unwrap()) as usize;
        let kind = u32::from_le_bytes(glb[offset + 4..offset + 8].try_into().unwrap());
        let data = &glb[offset + 8..offset + 8 + len];
        match kind {
            CHUNK_JSON => json_bytes = data,
            CHUNK_BIN => bin_bytes = data.into(),
            _ => {}
        }
        offset += 8 + len;
    }
    if json_bytes.is_empty() {
        bail!("GLB has no JSON chunk");
    }
    let mut doc: Value = serde_json::from_slice(json_bytes).context("parse GLB JSON")?;

    // Node name -> index.
    let nodes = doc
        .get("nodes")
        .and_then(|n| n.as_array())
        .ok_or_else(|| anyhow!("GLB has no nodes"))?;
    let mut node_by_name: HashMap<String, usize> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        if let Some(name) = n.get("name").and_then(|v| v.as_str()) {
            node_by_name.entry(name.to_string()).or_insert(i);
        }
    }

    // Morph target name -> every (node, index) that has it: one shape can span several meshes.
    let meshes = doc.get("meshes").and_then(|m| m.as_array()).cloned().unwrap_or_default();
    let mut targets: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    for (ni, n) in nodes.iter().enumerate() {
        let Some(mi) = n.get("mesh").and_then(|m| m.as_u64()) else { continue };
        let Some(names) = meshes
            .get(mi as usize)
            .and_then(|m| m.pointer("/extras/targetNames"))
            .and_then(|t| t.as_array())
        else {
            continue;
        };
        for (ti, name) in names.iter().enumerate() {
            if let Some(s) = name.as_str() {
                targets.entry(s.to_string()).or_default().push((ni, ti));
            }
        }
    }

    // Nodes that are skin joints (preferred when a mesh object shares a bone name).
    let mut joint_nodes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    if let Some(skins) = doc.get("skins").and_then(|s| s.as_array()) {
        for skin in skins {
            if let Some(joints) = skin.get("joints").and_then(|j| j.as_array()) {
                for j in joints {
                    if let Some(i) = j.as_u64() {
                        joint_nodes.insert(i as usize);
                    }
                }
            }
        }
    }
    let find_bone_node = |name: &str| -> Option<usize> {
        let mut first: Option<usize> = None;
        for (i, n) in nodes.iter().enumerate() {
            if n.get("name").and_then(|v| v.as_str()) == Some(name) {
                if joint_nodes.contains(&i) {
                    return Some(i);
                }
                if first.is_none() {
                    first = Some(i);
                }
            }
        }
        first
    };

    // Humanoid.
    let mut human_bones = Map::new();
    let humanoid = spec
        .get("humanoid")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("spec has no humanoid"))?;
    for (bone, node_name) in humanoid {
        let name = node_name.as_str().ok_or_else(|| anyhow!("bone {bone} is not a string"))?;
        let Some(idx) = find_bone_node(name) else {
            bail!("humanoid bone {bone}: node '{name}' not found in GLB");
        };
        human_bones.insert(bone.clone(), json!({ "node": idx }));
    }

    // Expressions.
    const PRESETS: [&str; 18] = [
        "happy", "angry", "sad", "relaxed", "surprised", "aa", "ih", "ou", "ee", "oh", "blink", "blinkLeft",
        "blinkRight", "lookUp", "lookDown", "lookLeft", "lookRight", "neutral",
    ];
    let (mut preset, mut custom) = (Map::new(), Map::new());
    if let Some(exprs) = spec.get("expressions").and_then(|v| v.as_object()) {
        for (expr, binds) in exprs {
            let mut out_binds = Vec::new();
            let Some(arr) = binds.as_array() else { continue };
            for bind in arr {
                let Some(pair) = bind.as_array() else { continue };
                let Some(tname) = pair.first().and_then(|v| v.as_str()) else { continue };
                let weight = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(1.0);
                let Some(found) = targets.get(tname) else {
                    bail!("expression {expr}: morph target '{tname}' not found (available: {:?})", targets.keys().collect::<Vec<_>>());
                };
                for (node, index) in found {
                    out_binds.push(json!({ "node": node, "index": index, "weight": weight }));
                }
            }
            let group = if PRESETS.contains(&expr.as_str()) { &mut preset } else { &mut custom };
            group.insert(expr.clone(), json!({ "morphTargetBinds": out_binds, "isBinary": false }));
        }
    }

    // Optional material overrides: { "<material name>": { "baseColorFactor": [r,g,b,a], ... } }
    if let Some(overrides) = spec.get("materials").and_then(|v| v.as_object()) {
        if let Some(mats) = doc.get_mut("materials").and_then(|m| m.as_array_mut()) {
            for m in mats.iter_mut() {
                let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if let Some(ov) = overrides.get(&name).and_then(|v| v.as_object()) {
                    for (k, v) in ov {
                        if k == "alphaMode" || k == "doubleSided" {
                            m.as_object_mut().unwrap().insert(k.clone(), v.clone());
                        } else {
                            let pbr = m
                                .as_object_mut()
                                .unwrap()
                                .entry("pbrMetallicRoughness")
                                .or_insert_with(|| json!({}));
                            pbr.as_object_mut().unwrap().insert(k.clone(), v.clone());
                        }
                    }
                }
            }
        }
    }

    match spec.get("recolor").and_then(|v| v.as_str()) {
        None => {}
        Some("twm") => bin_bytes = recolor_images(&mut doc, &bin_bytes, twm_color)?.into(),
        Some(other) => bail!("unknown recolor '{other}'"),
    }

    let meta = spec.get("meta").cloned().unwrap_or_else(|| json!({ "name": "avatar", "version": "1.0" }));
    let vrm = json!({
        "specVersion": "1.0",
        "meta": meta,
        "humanoid": { "humanBones": human_bones },
        "expressions": { "preset": preset, "custom": custom },
    });

    // Write extension into the document.
    let obj = doc.as_object_mut().ok_or_else(|| anyhow!("GLB JSON is not an object"))?;
    let used = obj.entry("extensionsUsed").or_insert_with(|| json!([]));
    if let Some(arr) = used.as_array_mut() {
        if !arr.iter().any(|v| v.as_str() == Some("VRMC_vrm")) {
            arr.push(json!("VRMC_vrm"));
        }
    }
    let ext = obj.entry("extensions").or_insert_with(|| json!({}));
    if let Some(e) = ext.as_object_mut() {
        e.insert("VRMC_vrm".to_string(), vrm);
    }

    // Rebuild GLB.
    let mut new_json = serde_json::to_vec(&doc)?;
    while new_json.len() % 4 != 0 {
        new_json.push(b' ');
    }
    let mut out = Vec::with_capacity(12 + 8 + new_json.len() + 8 + bin_bytes.len());
    let total_len = 12 + 8 + new_json.len() + if bin_bytes.is_empty() { 0 } else { 8 + bin_bytes.len() };
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(new_json.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&new_json);
    if !bin_bytes.is_empty() {
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bin_bytes);
    }
    Ok(out)
}

/// Recolour every embedded image and rebuild the binary chunk around the new sizes.
fn recolor_images(doc: &mut Value, bin: &[u8], color: fn([f32; 3]) -> [f32; 3]) -> Result<Vec<u8>> {
    let image_views: Vec<usize> = doc
        .get("images")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|i| i.get("bufferView")?.as_u64())
        .map(|i| i as usize)
        .collect();
    let views = doc
        .get_mut("bufferViews")
        .and_then(|v| v.as_array_mut())
        .ok_or_else(|| anyhow!("GLB has no bufferViews"))?;
    let mut out = Vec::with_capacity(bin.len());
    for (i, view) in views.iter_mut().enumerate() {
        let start = view.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let len = view.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let data = bin.get(start..start + len).ok_or_else(|| anyhow!("bufferView {i} out of range"))?;
        while out.len() % 4 != 0 {
            out.push(0);
        }
        view["byteOffset"] = json!(out.len());
        if image_views.contains(&i) {
            let mut img = image::load_from_memory(data)?.to_rgba8();
            for p in img.pixels_mut() {
                let c = color([0, 1, 2].map(|k| to_linear(p[k] as f32 / 255.0))).map(to_srgb);
                for k in 0..3 {
                    p[k] = (c[k] * 255.0).round() as u8;
                }
            }
            let mut png = std::io::Cursor::new(Vec::new());
            img.write_to(&mut png, image::ImageFormat::Png)?;
            view["byteLength"] = json!(png.get_ref().len());
            out.extend_from_slice(png.get_ref());
        } else {
            out.extend_from_slice(data);
        }
    }
    while out.len() % 4 != 0 {
        out.push(0);
    }
    for image in doc.get_mut("images").and_then(|v| v.as_array_mut()).into_iter().flatten() {
        image["mimeType"] = json!("image/png");
    }
    doc["buffers"][0]["byteLength"] = json!(out.len());
    Ok(out)
}

fn to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// "TWM mode" of the source material: the texture desaturated and darkened, mixed with a
/// purple ramp driven by brightness, then the scanline overlay at its average strength.
fn twm_color(c: [f32; 3]) -> [f32; 3] {
    const RAMP: [(f32, [f32; 3]); 3] = [
        (0.0, [0.018, 0.005, 0.019]),
        (0.214, [0.182, 0.087, 0.204]),
        (0.695, [0.755, 0.586, 0.698]),
    ];
    const OVERLAY: [f32; 3] = [0.632, 0.521, 0.638];
    let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let max = c[0].max(c[1]).max(c[2]);
    let mut ramp = RAMP[2].1;
    for pair in RAMP.windows(2) {
        if lum < pair[1].0 {
            let t = (lum - pair[0].0) / (pair[1].0 - pair[0].0);
            ramp = [0, 1, 2].map(|k| pair[0].1[k] + (pair[1].1[k] - pair[0].1[k]) * t);
            break;
        }
    }
    [0, 1, 2].map(|k| {
        let dark = (max + (c[k] - max) * 0.3) * 0.3;
        let base = dark + (ramp[k] - dark) * 0.266_666_7;
        let over = if base < 0.5 {
            2.0 * base * OVERLAY[k]
        } else {
            1.0 - 2.0 * (1.0 - base) * (1.0 - OVERLAY[k])
        };
        (base + over) * 0.5
    })
}