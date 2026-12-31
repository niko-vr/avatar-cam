//! Shared motion, smoothing, lip-sync and avatar configuration types for `avatar-cam`.

pub mod avatar2d;
pub mod blendshape;
pub mod config;
pub mod filter;
pub mod lipsync;
pub mod motion;
pub mod vrm_map;

pub use avatar2d::{Avatar2DConfig, Layer2D};
pub use config::AppConfig;
pub use filter::{OneEuroFilter, SmoothValue};
pub use lipsync::LipSync;
pub use motion::{ArmPose, BodyPose, EyeGaze, HandPose, HeadPose, MotionState, VoiceState};
pub use vrm_map::{Expressions, map_expressions};
