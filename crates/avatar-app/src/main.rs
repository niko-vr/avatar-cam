//! Avatar Cam: camera-driven avatar for the OBS virtual camera.

// No console window when started from Explorer; CLI commands attach to the calling terminal.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod assets;
mod engine;
mod lang;
mod probe;
mod tracking;

use anyhow::{Context, Result};
use assets::{assets_dir, list_avatars};
use avatar_core::motion::MotionState;
use avatar_render::{Background, Renderer};
use avatar_tracker::camera::list_cameras;
use avatar_tracker::mic::list_microphones;
use avatar_vcam::VirtualCamera;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "avatar-cam", version, about = "Camera-driven avatar for the OBS virtual camera")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Open the desktop UI (default).
    Gui,
    /// List bundled avatars, cameras and microphones.
    List,
    /// Test the virtual camera with a test pattern.
    ProbeVcam {
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 30)]
        fps: u32,
        #[arg(long, default_value_t = 60)]
        frames: u32,
    },
    /// Run tracking on a raw RGBA video and print the motion of every frame.
    ProbeTrack(probe::Args),
    /// Render an avatar to a PNG.
    Render {
        /// Avatar .vrm file or 2D avatar directory.
        avatar: PathBuf,
        out: PathBuf,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 0.0)]
        yaw: f32,
        #[arg(long, default_value_t = 0.0)]
        pitch: f32,
        #[arg(long, default_value_t = 0.0)]
        roll: f32,
    },
}

fn main() -> Result<()> {
    attach_parent_console();
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    match cli.command.unwrap_or(Command::Gui) {
        Command::Gui => run_gui().inspect_err(show_error),
        Command::List => cmd_list(),
        Command::ProbeVcam { width, height, fps, frames } => cmd_probe_vcam(width, height, fps, frames),
        Command::ProbeTrack(args) => probe::run(&args),
        Command::Render { avatar, out, width, height, yaw, pitch, roll } => {
            cmd_render(&avatar, &out, width, height, yaw, pitch, roll)
        }
    }
}

/// Reuse the console of the calling terminal, if there is one.
fn attach_parent_console() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn show_error(e: &anyhow::Error) {
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("Avatar Cam")
        .set_description(format!("{}\n\n{e:#}", lang::tr("Avatar Cam did not start.", "Avatar Cam не запустился.")))
        .show();
}

fn run_gui() -> Result<()> {
    lang::init(&avatar_core::config::AppConfig::load().language);
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 780.0])
            .with_min_inner_size([980.0, 620.0])
            .with_title("Avatar Cam"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "Avatar Cam",
        options,
        Box::new(|cc| Ok(Box::new(app::AvatarApp::new(cc)?))),
    )
    .map_err(|e| anyhow::anyhow!("eframe: {e}"))
}

fn cmd_list() -> Result<()> {
    let assets = assets_dir();
    println!("assets: {}", assets.display());
    println!("avatars:");
    for a in list_avatars(&assets) {
        println!("  {}  ({})", a.name, a.path.display());
    }
    println!("cameras:");
    for c in list_cameras().unwrap_or_default() {
        println!("  {}: {}", c.index, c.name);
    }
    println!("microphones:");
    for (i, m) in list_microphones().iter().enumerate() {
        println!("  {i}: {m}");
    }
    #[cfg(target_os = "linux")]
    {
        match avatar_vcam::device_path() {
            Some(path) => println!("virtual camera: {}", path.display()),
            None => println!(
                "virtual camera: not available (load v4l2loopback, see README)"
            ),
        }
    }
    #[cfg(not(target_os = "linux"))]
    println!("OBS Virtual Camera installed: {}", avatar_vcam::obs_installed());
    Ok(())
}

fn cmd_probe_vcam(width: u32, height: u32, fps: u32, frames: u32) -> Result<()> {
    let mut vcam = VirtualCamera::new(width, height, fps as f32).context("open virtual camera")?;
    println!("vcam opened {width}x{height}@{fps}");
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for f in 0..frames {
        // Moving gradient test pattern.
        for y in 0..height {
            for x in 0..width {
                let i = ((y * width + x) * 4) as usize;
                rgba[i] = ((x * 255 / width + f * 4) % 256) as u8;
                rgba[i + 1] = ((y * 255 / height) % 256) as u8;
                rgba[i + 2] = 128;
                rgba[i + 3] = 255;
            }
        }
        vcam.send_rgba(&rgba).context("send frame")?;
        std::thread::sleep(std::time::Duration::from_millis(1000 / fps.max(1) as u64));
    }
    let st = vcam.debug_state();
    println!("vcam state: write_idx={} read_idx={} state={} cx={} cy={}", st.0, st.1, st.2, st.3, st.4);
    vcam.close();
    Ok(())
}

fn cmd_render(avatar: &PathBuf, out: &PathBuf, width: u32, height: u32, yaw: f32, pitch: f32, roll: f32) -> Result<()> {
    let mut renderer = Renderer::new(width, height)?;
    renderer.set_background(Background::Color([40, 44, 52]))?;
    if avatar.is_dir() {
        renderer.load_avatar_2d(avatar)?;
    } else {
        let bytes = std::fs::read(avatar)?;
        renderer.load_avatar_vrm(&bytes)?;
    }
    let mut state = MotionState::default();
    state.head.yaw = yaw.to_radians();
    state.head.pitch = pitch.to_radians();
    state.head.roll = roll.to_radians();
    let _ = renderer.render(&state, 0.016)?;
    let frame = renderer.render(&state, 0.016)?.to_vec();
    let img = image::RgbaImage::from_raw(width, height, frame).context("frame size")?;
    img.save(out)?;
    println!("saved {}", out.display());
    Ok(())
}
