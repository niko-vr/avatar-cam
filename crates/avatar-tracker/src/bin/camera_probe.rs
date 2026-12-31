//! Probe cameras: list devices, grab one frame and save it as raw RGBA.

use avatar_tracker::camera::{CameraCapture, list_cameras};

fn main() -> anyhow::Result<()> {
    let cams = list_cameras()?;
    for c in &cams {
        println!("camera {}: {}", c.index, c.name);
    }
    let index: u32 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut cam = CameraCapture::open(index)?;
    println!("opened camera {index}: {}x{}", cam.width(), cam.height());
    let frame = cam.frame()?;
    println!("frame {}x{} {} bytes", frame.width, frame.height, frame.rgba.len());
    let out = std::env::args().nth(2).unwrap_or_else(|| "cam_frame.rgba".into());
    std::fs::write(&out, &frame.rgba)?;
    println!("saved {out}");
    Ok(())
}
