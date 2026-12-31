//! Output engine: renders the avatar and feeds the virtual camera at a fixed rate.
//!
//! It lives on its own thread because the window stops repainting when it is minimised,
//! while the virtual camera must keep running.

use crate::lang::tr;
use crate::assets::{AvatarEntry, AvatarKind};
use avatar_core::motion::MotionState;
use avatar_render::{Background, Renderer};
use avatar_vcam::VirtualCamera;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub enum Command {
    Avatar(AvatarEntry),
    Background(Background),
    VirtualCamera(bool),
    Quit,
}

#[derive(Default)]
struct Shared {
    frame: Mutex<Option<Arc<Vec<u8>>>>,
    seq: AtomicU64,
    /// Last frame the window picked up; rendering pauses when nobody watches.
    seen: AtomicU64,
    vcam_on: AtomicBool,
    error: Mutex<Option<String>>,
}

pub struct Engine {
    tx: Sender<Command>,
    shared: Arc<Shared>,
    join: Option<JoinHandle<()>>,
    pub size: (u32, u32),
}

impl Engine {
    pub fn start(
        size: (u32, u32),
        fps: u32,
        motion: Arc<Mutex<MotionState>>,
        wake: impl Fn() + Send + 'static,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = channel();
        let shared = Arc::new(Shared::default());
        let s = shared.clone();
        let join = std::thread::Builder::new().name("output".into()).spawn(move || {
            let result = Renderer::new(size.0, size.1)
                .and_then(|renderer| run(renderer, size, fps.clamp(10, 60), &rx, &s, &motion, &wake));
            if let Err(e) = result {
                *s.error.lock().unwrap() = Some(format!("{}{e}", tr("Output stopped: ", "Вывод остановлен: ")));
                s.vcam_on.store(false, Ordering::Relaxed);
                wake();
            }
        })?;
        Ok(Self { tx, shared, join: Some(join), size })
    }

    pub fn send(&self, command: Command) {
        let _ = self.tx.send(command);
    }

    /// Newest rendered frame if it differs from `last`.
    pub fn frame_after(&self, last: u64) -> Option<(u64, Arc<Vec<u8>>)> {
        let seq = self.shared.seq.load(Ordering::Acquire);
        if seq == last {
            return None;
        }
        self.shared.seen.store(seq, Ordering::Relaxed);
        self.shared.frame.lock().unwrap().clone().map(|f| (seq, f))
    }

    pub fn vcam_on(&self) -> bool {
        self.shared.vcam_on.load(Ordering::Relaxed)
    }

    pub fn take_error(&self) -> Option<String> {
        self.shared.error.lock().unwrap().take()
    }

    pub fn shutdown(&mut self) {
        let _ = self.tx.send(Command::Quit);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn run(
    mut renderer: Renderer,
    size: (u32, u32),
    fps: u32,
    rx: &Receiver<Command>,
    s: &Shared,
    motion: &Mutex<MotionState>,
    wake: &dyn Fn(),
) -> anyhow::Result<()> {
    let period = Duration::from_secs_f64(1.0 / fps as f64);
    let mut vcam: Option<VirtualCamera> = None;
    let mut smooth = MotionState::default();
    let mut last = Instant::now();
    let mut next = Instant::now();
    loop {
        loop {
            let command = match rx.try_recv() {
                Ok(c) => c,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Ok(()),
            };
            let result = match command {
                Command::Avatar(entry) => load_avatar(&mut renderer, &entry)
                    .map_err(|e| format!("{}{e}", tr("The avatar did not load: ", "Аватар не загрузился: "))),
                Command::Background(bg) => {
                    renderer.set_background(bg).map_err(|e| format!("{}{e}", tr("The background did not load: ", "Фон не загрузился: ")))
                }
                Command::VirtualCamera(true) if vcam.is_none() => {
                    match VirtualCamera::new(size.0, size.1, fps as f32) {
                        Ok(v) => {
                            vcam = Some(v);
                            Ok(())
                        }
                        Err(e) => Err(format!("{}{e}", tr("The virtual camera did not start: ", "Виртуальная камера не включилась: "))),
                    }
                }
                Command::VirtualCamera(true) => Ok(()),
                Command::VirtualCamera(false) => {
                    if let Some(mut v) = vcam.take() {
                        v.close();
                    }
                    Ok(())
                }
                Command::Quit => {
                    if let Some(mut v) = vcam.take() {
                        v.close();
                    }
                    return Ok(());
                }
            };
            s.vcam_on.store(vcam.is_some(), Ordering::Relaxed);
            if let Err(e) = result {
                *s.error.lock().unwrap() = Some(e);
                wake();
            }
        }

        let watched = s.seen.load(Ordering::Relaxed) == s.seq.load(Ordering::Relaxed);
        if vcam.is_some() || watched {
            let dt = last.elapsed().as_secs_f32().clamp(0.001, 0.1);
            last = Instant::now();
            let target = motion.lock().unwrap().clone();
            smooth.approach(&target, dt);
            let frame = renderer.render(&smooth, dt)?;
            if let Some(v) = &mut vcam {
                v.send_rgba(frame).map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            *s.frame.lock().unwrap() = Some(Arc::new(frame.to_vec()));
            s.seq.fetch_add(1, Ordering::Release);
            wake();
        }

        next += period;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        } else {
            next = now;
        }
    }
}

pub fn load_avatar(renderer: &mut Renderer, entry: &AvatarEntry) -> anyhow::Result<()> {
    match entry.kind {
        AvatarKind::TwoD => renderer.load_avatar_2d(&entry.path),
        AvatarKind::Vrm => renderer.load_avatar_vrm(&std::fs::read(&entry.path)?),
    }
}

/// Render square portraits of all avatars in the background.
pub fn spawn_thumbnails(
    avatars: Vec<AvatarEntry>,
    size: u32,
    background: [u8; 3],
    wake: impl Fn() + Send + 'static,
) -> Receiver<(std::path::PathBuf, Vec<u8>)> {
    let (tx, rx) = channel();
    let _ = std::thread::Builder::new().name("thumbnails".into()).spawn(move || {
        let mut renderer = match Renderer::new(size, size) {
            Ok(r) => r,
            Err(e) => return log::warn!("thumbnails: {e}"),
        };
        let _ = renderer.set_background(Background::Color(background));
        for a in avatars {
            let image = load_avatar(&mut renderer, &a).and_then(|_| {
                let state = MotionState::default();
                renderer.render(&state, 0.016)?;
                Ok(renderer.render(&state, 0.016)?.to_vec())
            });
            match image {
                Ok(rgba) => {
                    if tx.send((a.path, rgba)).is_err() {
                        return;
                    }
                    wake();
                }
                Err(e) => log::warn!("thumbnail {}: {e}", a.name),
            }
        }
    });
    rx
}
