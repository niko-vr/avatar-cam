//! Render an avatar to a PNG for visual inspection.
//!
//! usage: render_probe <avatar.vrm | avatar_dir> <out.png> [width height] [yaw_deg pitch_deg roll_deg blink mouth x y zoom torso_yaw_deg torso_roll_deg]

use avatar_core::motion::MotionState;
use avatar_render::{Background, Renderer};
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: render_probe <avatar.vrm | avatar_dir> <out.png> [width height] [yaw pitch roll]");
        std::process::exit(2);
    }
    let path = Path::new(&args[1]);
    let out = &args[2];
    let width: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1280);
    let height: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(720);
    let yaw: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let pitch: f32 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let roll: f32 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(0.0);

    let mut renderer = Renderer::new(width, height)?;
    println!("adapter: {}", renderer.adapter_name());
    renderer.set_background(Background::Color([40, 44, 52]))?;
    let t0 = Instant::now();
    if path.is_dir() {
        renderer.load_avatar_2d(path)?;
    } else {
        let bytes = std::fs::read(path)?;
        renderer.load_avatar_vrm(&bytes)?;
    }
    println!("loaded in {:?}", t0.elapsed());

    let blink: f32 = args.get(8).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let mouth: f32 = args.get(9).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let mut state = MotionState::default();
    state.head.yaw = yaw.to_radians();
    state.head.pitch = pitch.to_radians();
    state.head.roll = roll.to_radians();
    state.blendshapes[avatar_core::blendshape::EYE_BLINK_LEFT] = blink;
    state.blendshapes[avatar_core::blendshape::EYE_BLINK_RIGHT] = blink;
    state.blendshapes[avatar_core::blendshape::JAW_OPEN] = mouth;

    let extra = |i: usize| args.get(i).and_then(|s| s.parse::<f32>().ok());
    state.placement.x = extra(10).unwrap_or(0.0);
    state.placement.y = extra(11).unwrap_or(0.0);
    state.placement.zoom = extra(12).unwrap_or(0.0);
    if let (Some(yaw), Some(roll)) = (extra(13), extra(14)) {
        state.body.torso.yaw = yaw.to_radians();
        state.body.torso.roll = roll.to_radians();
        state.body.torso.weight = 1.0;
    }

    // Warm up, then time a few frames.
    let _ = renderer.render(&state, 0.016)?;
    let t1 = Instant::now();
    let mut frame = Vec::new();
    for _ in 0..5 {
        frame = renderer.render(&state, 0.016)?.to_vec();
    }
    println!("avg render+readback: {:?}", t1.elapsed() / 5);

    let img = image::RgbaImage::from_raw(width, height, frame)
        .ok_or_else(|| anyhow::anyhow!("frame size mismatch"))?;
    img.save(out)?;
    println!("saved {out}");
    Ok(())
}
