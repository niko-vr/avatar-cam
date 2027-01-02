//! Camera, face, body and microphone workers.
//!
//! Every stage runs on its own thread and always takes the newest camera frame, so slow
//! body inference never delays the face.

use crate::lang::tr;
use avatar_core::motion::{BodyPose, MotionState, Placement};
use avatar_tracker::camera::CameraCapture;
use avatar_tracker::frame::Frame;
use avatar_tracker::mic::MicCapture;
use avatar_tracker::onnx::init_runtime;
use avatar_tracker::ort::environment::Environment;
use avatar_tracker::tracker::{BodyStage, FaceStage};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Width of the camera preview handed to the UI.
const PREVIEW_WIDTH: u32 = 320;
/// Consecutive camera errors before the camera is reopened.
const MAX_CAMERA_ERRORS: u32 = 10;
/// Reopen attempts without a single frame before tracking gives up.
const MAX_CAMERA_REOPENS: u32 = 5;

/// The ONNX Runtime can be initialised only once per process.
pub fn runtime(assets: &Path) -> anyhow::Result<&'static Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    let _guard = INIT.lock().unwrap();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = init_runtime(&assets.join("runtime").join(avatar_tracker::onnx::runtime_library_name()))?;
    Ok(ENV.get_or_init(|| env))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    Starting,
    Running,
    Failed(String),
}

#[derive(Clone)]
pub struct TrackingOptions {
    pub camera_index: u32,
    pub microphone: Option<String>,
    pub track_body: bool,
    pub follow_position: bool,
    pub lip_sync: bool,
    pub mirror: bool,
}

/// Small camera picture with face points for the UI.
pub struct Preview {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub landmarks: Vec<[f32; 2]>,
}

struct Shared {
    phase: Mutex<Phase>,
    slot: Mutex<Option<(u64, Arc<Frame>, u64)>>,
    ready: Condvar,
    preview: Mutex<Option<Preview>>,
    body: Mutex<BodyPose>,
    /// Final motion state, shared with the output engine.
    motion: Arc<Mutex<MotionState>>,
    mirror: AtomicBool,
    recalibrate: AtomicBool,
    recalibrate_body: AtomicBool,
    follow_position: AtomicBool,
    calibrating: AtomicBool,
    stop: AtomicBool,
    face_fps: AtomicU32,
    started: Instant,
}

impl Shared {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    fn fail(&self, message: String) {
        log::error!("tracking: {message}");
        *self.phase.lock().unwrap() = Phase::Failed(message);
        self.stop.store(true, Ordering::Relaxed);
        self.ready.notify_all();
    }

    /// Wait for a frame newer than `last`; `None` on timeout or shutdown.
    fn next_frame(&self, last: u64) -> Option<(u64, Arc<Frame>, u64)> {
        let guard = self.slot.lock().unwrap();
        let (guard, _) = self
            .ready
            .wait_timeout_while(guard, Duration::from_millis(100), |s| {
                !self.stopped() && s.as_ref().is_none_or(|(seq, ..)| *seq == last)
            })
            .unwrap();
        guard.as_ref().filter(|(seq, ..)| *seq != last).cloned()
    }
}

pub struct TrackingHandle {
    shared: Arc<Shared>,
    join: Option<JoinHandle<()>>,
}

impl TrackingHandle {
    /// Start all workers and return immediately; watch [`Self::phase`] for the outcome.
    /// `previous` is joined first so that the camera is released before it is reopened.
    pub fn start(
        assets: PathBuf,
        options: TrackingOptions,
        motion: Arc<Mutex<MotionState>>,
        previous: Option<JoinHandle<()>>,
    ) -> anyhow::Result<Self> {
        let shared = Arc::new(Shared {
            phase: Mutex::new(Phase::Starting),
            slot: Mutex::new(None),
            ready: Condvar::new(),
            preview: Mutex::new(None),
            body: Mutex::new(BodyPose::default()),
            motion,
            mirror: AtomicBool::new(options.mirror),
            recalibrate: AtomicBool::new(false),
            recalibrate_body: AtomicBool::new(false),
            follow_position: AtomicBool::new(options.follow_position),
            calibrating: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            face_fps: AtomicU32::new(0),
            started: Instant::now(),
        });
        let s = shared.clone();
        let join = std::thread::Builder::new().name("tracking".into()).spawn(move || {
            if let Some(p) = previous {
                let _ = p.join();
            }
            std::thread::scope(|scope| {
                scope.spawn(|| camera_loop(&s, options.camera_index));
                if options.track_body {
                    scope.spawn(|| body_loop(&s, &assets));
                }
                face_loop(&s, &assets, &options);
            });
        })?;
        Ok(Self { shared, join: Some(join) })
    }

    pub fn phase(&self) -> Phase {
        self.shared.phase.lock().unwrap().clone()
    }

    pub fn face_fps(&self) -> u32 {
        self.shared.face_fps.load(Ordering::Relaxed)
    }

    pub fn calibrating(&self) -> bool {
        self.shared.calibrating.load(Ordering::Relaxed)
    }

    /// Learn the neutral face and head position again.
    pub fn recalibrate(&self) {
        self.shared.recalibrate.store(true, Ordering::Relaxed);
        self.shared.recalibrate_body.store(true, Ordering::Relaxed);
    }

    pub fn set_follow_position(&self, follow: bool) {
        self.shared.follow_position.store(follow, Ordering::Relaxed);
    }

    pub fn set_mirror(&self, mirror: bool) {
        if self.shared.mirror.swap(mirror, Ordering::Relaxed) != mirror {
            self.recalibrate();
        }
    }

    pub fn take_preview(&self) -> Option<Preview> {
        self.shared.preview.lock().unwrap().take()
    }

    /// Signal the workers to stop without blocking; returns the thread to join later.
    pub fn stop(mut self) -> Option<JoinHandle<()>> {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.ready.notify_all();
        // Taking the lock guarantees no late write from the face thread follows this reset.
        *self.shared.motion.lock().unwrap() = MotionState::default();
        self.join.take()
    }
}

fn camera_loop(s: &Shared, index: u32) {
    let mut camera = match CameraCapture::open(index) {
        Ok(c) => Some(c),
        Err(e) => return s.fail(format!("{}({e})", tr("The camera did not open. Another program may be using it. ", "Камера не открылась. Возможно, её занимает другая программа. "))),
    };
    let mut seq = 0u64;
    let mut errors = 0u32;
    let mut reopens = 0u32;
    while !s.stopped() {
        let frame = match camera.as_mut() {
            Some(c) => c.frame(),
            None => CameraCapture::open(index).and_then(|c| camera.insert(c).frame()),
        };
        match frame {
            Ok(mut frame) => {
                errors = 0;
                reopens = 0;
                if s.mirror.load(Ordering::Relaxed) {
                    frame.mirror();
                }
                seq += 1;
                let t = s.started.elapsed().as_millis() as u64;
                *s.slot.lock().unwrap() = Some((seq, Arc::new(frame), t));
                s.ready.notify_all();
            }
            Err(e) => {
                errors += 1;
                if camera.is_some() && errors <= MAX_CAMERA_ERRORS {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
                if reopens == MAX_CAMERA_REOPENS {
                    return s.fail(format!("{}({e})", tr("The camera stopped sending frames. ", "Камера перестала отдавать кадры. ")));
                }
                log::warn!("camera stalled, reopening: {e}");
                // Release the device before opening it again.
                camera = None;
                errors = 0;
                reopens += 1;
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
}

fn face_loop(s: &Shared, assets: &Path, options: &TrackingOptions) {
    let stage = runtime(assets).and_then(|env| FaceStage::load(env, &assets.join("models")));
    let mut stage = match stage {
        Ok(v) => v,
        Err(e) => return s.fail(format!("{}({e})", tr("The tracking models did not load. ", "Модели трекинга не загрузились. "))),
    };
    let mic = options.lip_sync.then(|| MicCapture::open(options.microphone.as_deref()));
    let mic = match mic {
        Some(Ok(m)) => Some(m),
        Some(Err(e)) => {
            log::warn!("microphone unavailable: {e}");
            None
        }
        None => None,
    };

    let mut last = 0u64;
    let mut count = 0u32;
    let mut window = Instant::now();
    let mut running = false;
    while !s.stopped() {
        if s.recalibrate.swap(false, Ordering::Relaxed) {
            stage.recalibrate();
        }
        let voice = mic.as_ref().map(|m| m.voice_state()).unwrap_or_default();
        let Some((seq, frame, t)) = s.next_frame(last) else {
            s.motion.lock().unwrap().voice = voice;
            continue;
        };
        last = seq;
        let face = match stage.process(&frame, t) {
            Ok(f) => f,
            Err(e) => return s.fail(format!("{}({e})", tr("Face tracking failed. ", "Ошибка трекинга лица. "))),
        };
        s.calibrating.store(face.calibrating, Ordering::Relaxed);
        {
            let mut motion = s.motion.lock().unwrap();
            if s.stopped() {
                break;
            }
            face.write_to(&mut motion);
            if !s.follow_position.load(Ordering::Relaxed) {
                motion.placement = Placement::default();
            }
            motion.voice = voice;
            motion.body = s.body.lock().unwrap().clone();
            motion.timestamp_ms = t;
        }
        if !running {
            running = true;
            *s.phase.lock().unwrap() = Phase::Running;
        }
        *s.preview.lock().unwrap() = Some(preview(&frame, stage.landmarks()));
        count += 1;
        let elapsed = window.elapsed().as_secs_f32();
        if elapsed >= 1.0 {
            s.face_fps.store((count as f32 / elapsed).round() as u32, Ordering::Relaxed);
            count = 0;
            window = Instant::now();
        }
    }
}

fn body_loop(s: &Shared, assets: &Path) {
    let stage = runtime(assets).and_then(|env| BodyStage::load(env, &assets.join("models")));
    let mut stage = match stage {
        Ok(v) => v,
        Err(e) => {
            // The face still works without the body.
            log::warn!("body tracking unavailable: {e}");
            return;
        }
    };
    let mut last = 0u64;
    while !s.stopped() {
        if s.recalibrate_body.swap(false, Ordering::Relaxed) {
            stage.recalibrate();
        }
        let Some((seq, frame, t)) = s.next_frame(last) else { continue };
        last = seq;
        match stage.process(&frame, t) {
            Ok(pose) => *s.body.lock().unwrap() = pose,
            Err(e) => {
                log::warn!("body tracking stopped: {e}");
                *s.body.lock().unwrap() = BodyPose::default();
                return;
            }
        }
    }
}

fn preview(frame: &Frame, landmarks: &[[f32; 3]]) -> Preview {
    let width = PREVIEW_WIDTH.min(frame.width).max(1);
    let height = (frame.height * width / frame.width.max(1)).max(1);
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        let row = (y * frame.height / height * frame.width) as usize;
        for x in 0..width {
            let i = (row + (x * frame.width / width) as usize) * 4;
            rgba.extend_from_slice(&frame.rgba[i..i + 3]);
            rgba.push(255);
        }
    }
    Preview {
        width,
        height,
        rgba,
        landmarks: landmarks.iter().map(|p| [p[0], p[1]]).collect(),
    }
}
