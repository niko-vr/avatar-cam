//! Offline check of the whole pipeline on recorded video.
//!
//! Prepare input with: `ffmpeg -i clip.mp4 -pix_fmt rgba -f rawvideo clip.rgba`

use crate::assets::{assets_dir, list_avatars};
use crate::engine::load_avatar;
use crate::tracking::runtime;
use anyhow::{Context, Result};
use avatar_core::blendshape;
use avatar_core::motion::MotionState;
use avatar_render::{Background, Renderer};
use avatar_tracker::frame::Frame;
use avatar_tracker::tracker::{BodyStage, FaceStage};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    /// Raw RGBA video.
    video: PathBuf,
    width: u32,
    height: u32,
    #[arg(long, default_value_t = 30.0)]
    fps: f32,
    #[arg(long, default_value = "niko")]
    avatar: String,
    /// Write camera and avatar side by side as PNG files here.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Save every n-th frame.
    #[arg(long, default_value_t = 5)]
    every: usize,
    #[arg(long)]
    mirror: bool,
}

pub fn run(args: &Args) -> Result<()> {
    let assets = assets_dir();
    let models = assets.join("models");
    let env = runtime(&assets)?;
    let mut face = FaceStage::load(env, &models)?;
    let mut body = BodyStage::load(env, &models)?;
    let (w, h) = (args.width, args.height);

    let mut renderer = None;
    if let Some(dir) = &args.out {
        std::fs::create_dir_all(dir)?;
        let mut r = Renderer::new(w, h)?;
        r.set_background(Background::Color([27, 34, 51]))?;
        let entry = list_avatars(&assets)
            .into_iter()
            .find(|a| a.id() == args.avatar)
            .context("avatar not found")?;
        load_avatar(&mut r, &entry)?;
        renderer = Some(r);
    }

    let data = std::fs::read(&args.video)?;
    let size = (w * h * 4) as usize;
    let mut smooth = MotionState::default();
    let (mut face_ms, mut body_ms, mut found, mut count) = (0.0f32, 0.0f32, 0usize, 0usize);
    println!("frame face body   yaw pitch  roll  eyeX  eyeY blinkL blinkR  jaw smile armL armR   posX  posY  zoom torsoY torsoR handL handR");
    for (i, chunk) in data.chunks_exact(size).enumerate() {
        let t_ms = (i as f32 * 1000.0 / args.fps) as u64;
        let mut frame = Frame::new(w, h, chunk.to_vec());
        if args.mirror {
            frame.mirror();
        }
        let mut state = MotionState::default();
        let t0 = Instant::now();
        let f = face.process(&frame, t_ms)?;
        face_ms += t0.elapsed().as_secs_f32() * 1000.0;
        let t1 = Instant::now();
        state.body = body.process(&frame, t_ms)?;
        body_ms += t1.elapsed().as_secs_f32() * 1000.0;
        f.write_to(&mut state);
        found += f.found as usize;
        count += 1;
        let b = &state.blendshapes;
        println!(
            "{i:5} {:4} {:4} {:5.1} {:5.1} {:5.1} {:5.2} {:5.2} {:6.2} {:6.2} {:4.2} {:5.2} {:4.2} {:4.2} {:6.3} {:5.3} {:5.2} {:6.1} {:6.1} {:5.2} {:5.2}",
            f.found as u8,
            state.body.found as u8,
            state.head.yaw.to_degrees(),
            state.head.pitch.to_degrees(),
            state.head.roll.to_degrees(),
            state.eyes.yaw,
            state.eyes.pitch,
            b[blendshape::EYE_BLINK_LEFT],
            b[blendshape::EYE_BLINK_RIGHT],
            b[blendshape::JAW_OPEN],
            b[blendshape::MOUTH_SMILE_LEFT],
            state.body.left.upper_weight,
            state.body.right.upper_weight,
            state.placement.x,
            state.placement.y,
            state.placement.zoom,
            state.body.torso.yaw.to_degrees(),
            state.body.torso.roll.to_degrees(),
            state.body.left.hand.weight,
            state.body.right.hand.weight,
        );
        if let (Some(r), Some(dir)) = (&mut renderer, &args.out) {
            let dt = 1.0 / args.fps;
            smooth.approach(&state, dt);
            let avatar = r.render(&smooth, dt)?.to_vec();
            if i % args.every.max(1) == 0 {
                let mut cam = image::RgbaImage::from_raw(w, h, frame.rgba.clone()).context("frame size")?;
                for p in face.landmarks() {
                    let (x, y) = ((p[0] * w as f32) as i32, (p[1] * h as f32) as i32);
                    if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
                        cam.put_pixel(x as u32, y as u32, image::Rgba([0, 255, 160, 255]));
                    }
                }
                let (pose, hands) = body.joints();
                let mut dot = |p: [f32; 2], sure: bool| {
                    let color = if sure { [255, 210, 0, 255] } else { [255, 40, 40, 255] };
                    for (dx, dy) in (-3..=3).flat_map(|x| (-3..=3).map(move |y| (x, y))) {
                        let (x, y) = ((p[0] * w as f32) as i32 + dx, (p[1] * w as f32) as i32 + dy);
                        if x >= 0 && y >= 0 && x < w as i32 && y < h as i32 {
                            cam.put_pixel(x as u32, y as u32, image::Rgba(color));
                        }
                    }
                };
                if let Some(pose) = pose {
                    (11..17).for_each(|j| dot(pose.landmarks[j], pose.confidence[j] > 0.7));
                }
                for hand in hands.iter().flatten() {
                    hand.iter().for_each(|p| dot([p[0], p[1]], true));
                }
                let avatar = image::RgbaImage::from_raw(w, h, avatar).context("frame size")?;
                let mut pair = image::RgbaImage::new(w * 2, h);
                image::imageops::replace(&mut pair, &cam, 0, 0);
                image::imageops::replace(&mut pair, &avatar, w as i64, 0);
                pair.save(dir.join(format!("{i:04}.png")))?;
            }
        }
    }
    let n = count.max(1) as f32;
    println!(
        "frames={count} face_found={found} face={:.1} ms body={:.1} ms",
        face_ms / n,
        body_ms / n
    );
    Ok(())
}
