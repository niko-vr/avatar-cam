//! Persistent application settings.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Camera device index (nokhwa index).
    pub camera_index: u32,
    /// Microphone device name; `None` picks the system default.
    pub microphone: Option<String>,
    /// Selected avatar id (directory name under `assets/avatars`).
    pub avatar: String,
    /// Enable shoulder and arm tracking (heavier on CPU).
    pub track_body: bool,
    /// Move the whole avatar with the head: sideways, up and down, closer and further.
    pub follow_position: bool,
    /// Enable microphone lip sync.
    pub lip_sync: bool,
    /// Background mode: `"color"`, `"chroma"`, `"image"`.
    pub background: String,
    /// Background color as `#RRGGBB`.
    pub background_color: String,
    /// Optional background image path.
    pub background_image: Option<String>,
    /// Output width for the virtual camera.
    pub output_width: u32,
    /// Output height for the virtual camera.
    pub output_height: u32,
    /// Target frames per second for the virtual camera.
    pub fps: u32,
    /// Move like a mirror: turning right moves the avatar to the right side of the picture.
    pub mirror_motion: bool,
    /// Send the picture to the OBS virtual camera while tracking runs.
    pub use_vcam: bool,
    /// Interface language: `"en"`, `"ru"`, or empty to follow the system.
    pub language: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            camera_index: 0,
            microphone: None,
            avatar: "niko".into(),
            track_body: true,
            follow_position: true,
            lip_sync: true,
            background: "color".into(),
            background_color: "#1b2233".into(),
            background_image: None,
            output_width: 1280,
            output_height: 720,
            fps: 30,
            mirror_motion: true,
            use_vcam: true,
            language: String::new(),
        }
    }
}

impl AppConfig {
    pub fn config_dir() -> PathBuf {
        if let Ok(appdata) = std::env::var("APPDATA") {
            PathBuf::from(appdata).join("avatar-cam")
        } else if cfg!(target_os = "macos") {
            if let Ok(home) = std::env::var("HOME") {
                PathBuf::from(home).join("Library/Application Support/avatar-cam")
            } else {
                PathBuf::from(".avatar-cam")
            }
        } else if cfg!(target_os = "linux") {
            if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
                PathBuf::from(xdg).join("avatar-cam")
            } else if let Ok(home) = std::env::var("HOME") {
                PathBuf::from(home).join(".config/avatar-cam")
            } else {
                PathBuf::from(".avatar-cam")
            }
        } else {
            PathBuf::from(".avatar-cam")
        }
    }

    pub fn config_path() -> PathBuf {
        Self::config_dir().join("config.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        let dir = Self::config_dir();
        std::fs::create_dir_all(&dir)?;
        let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(dir.join("config.json"), text)
    }

    /// Parse `#RRGGBB` into linear-ish sRGB floats in `[0, 1]`.
    pub fn background_rgb(&self) -> [f32; 3] {
        parse_hex_color(&self.background_color).unwrap_or([0.106, 0.133, 0.2])
    }
}

pub fn parse_hex_color(s: &str) -> Option<[f32; 3]> {
    let s = s.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hex_colors() {
        let c = parse_hex_color("#ff8000").unwrap();
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!((c[1] - 0.50196).abs() < 1e-3);
        assert_eq!(c[2], 0.0);
        assert!(parse_hex_color("nope").is_none());
    }

    #[test]
    fn config_roundtrip() {
        let cfg = AppConfig::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let back: AppConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.avatar, cfg.avatar);
        assert_eq!(back.output_width, 1280);
    }
}
