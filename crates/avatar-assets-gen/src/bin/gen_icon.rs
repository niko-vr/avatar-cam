//! Build the application icon (assets/icon.ico + assets/icon.png) from a rendered
//! avatar image.
//!
//! usage: gen_icon <source.png> [x y w h] [out.ico]
//! Crops a square around the face, rounds the corners and writes a multi-size ICO.

use anyhow::{Context, Result};
use image::imageops::FilterType;
use image::{Rgba, RgbaImage};
use std::path::Path;

const MASTER: u32 = 256;
const CORNER_RADIUS: f32 = 52.0;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: gen_icon <source.png> [x y w h] [out.ico]");
        std::process::exit(2);
    }
    let src = image::open(&args[1]).context("open source image")?.to_rgba8();
    let (sw, sh) = src.dimensions();
    let (cx, cy, cw, ch) = if args.len() >= 6 {
        (
            args[2].parse::<u32>()?,
            args[3].parse::<u32>()?,
            args[4].parse::<u32>()?,
            args[5].parse::<u32>()?,
        )
    } else {
        (0, 0, sw, sh)
    };
    let cw = cw.min(sw - cx);
    let ch = ch.min(sh - cy);
    let side = cw.min(ch);
    let cropped = image::imageops::crop_imm(&src, cx, cy, side, side).to_image();
    let mut master = image::imageops::resize(&cropped, MASTER, MASTER, FilterType::Lanczos3);

    // Rounded-corner alpha mask (anti-aliased with 4x4 supersampling).
    let r = CORNER_RADIUS;
    let size = MASTER as f32;
    for y in 0..MASTER {
        for x in 0..MASTER {
            let mut inside = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = x as f32 + (sx as f32 + 0.5) / 4.0;
                    let py = y as f32 + (sy as f32 + 0.5) / 4.0;
                    // distance to the nearest corner circle center (0 inside the middle)
                    let dx = (r - px).max(px - (size - r)).max(0.0);
                    let dy = (r - py).max(py - (size - r)).max(0.0);
                    let d = (dx * dx + dy * dy).sqrt();
                    if d <= r {
                        inside += 1;
                    }
                }
            }
            let a = (inside as f32 / 16.0 * 255.0).round() as u8;
            let p = master.get_pixel_mut(x, y);
            *p = Rgba([p[0], p[1], p[2], a]);
        }
    }

    let ico_path = args.get(6).cloned().unwrap_or_else(|| "assets/icon.ico".to_string());
    let ico_path = Path::new(&ico_path);
    if let Some(parent) = ico_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    master.save(ico_path.with_extension("png"))?;

    let sizes = [16u32, 24, 32, 48, 64, 128, 256];
    let mut pngs: Vec<(u32, Vec<u8>)> = Vec::new();
    for s in sizes {
        let img = if s == MASTER {
            master.clone()
        } else {
            image::imageops::resize(&master, s, s, FilterType::Lanczos3)
        };
        let mut bytes = Vec::new();
        let enc = image::codecs::png::PngEncoder::new(&mut bytes);
        image::ImageEncoder::write_image(enc, img.as_raw(), s, s, image::ExtendedColorType::Rgba8)?;
        pngs.push((s, bytes));
    }

    let mut ico = Vec::new();
    ico.extend_from_slice(&0u16.to_le_bytes());
    ico.extend_from_slice(&1u16.to_le_bytes());
    ico.extend_from_slice(&(pngs.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * pngs.len() as u32;
    for (s, png) in &pngs {
        let dim = if *s >= 256 { 0u8 } else { *s as u8 };
        ico.push(dim);
        ico.push(dim);
        ico.push(0);
        ico.push(0);
        ico.extend_from_slice(&1u16.to_le_bytes());
        ico.extend_from_slice(&32u16.to_le_bytes());
        ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
        ico.extend_from_slice(&offset.to_le_bytes());
        offset += png.len() as u32;
    }
    for (_, png) in &pngs {
        ico.extend_from_slice(png);
    }
    std::fs::write(ico_path, &ico)?;
    println!(
        "wrote {} ({} bytes) + {} (master {}x{})",
        ico_path.display(),
        ico.len(),
        ico_path.with_extension("png").display(),
        MASTER,
        MASTER
    );
    Ok(())
}
