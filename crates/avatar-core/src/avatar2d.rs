//! Configuration format for layered 2D / 2.5D PNG avatars.

use serde::{Deserialize, Serialize};
use std::path::Path;

fn default_opacity() -> f32 {
    1.0
}

/// A layered 2D avatar: every layer is a full-canvas PNG drawn in order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Avatar2DConfig {
    pub name: String,
    /// Canvas size in pixels, e.g. `[1280, 720]`.
    pub size: [u32; 2],
    /// Head pivot in canvas pixels; parallax and sway rotate around it.
    pub head_pivot: [f32; 2],
    pub layers: Vec<Layer2D>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer2D {
    pub id: String,
    /// PNG file name relative to the avatar directory.
    pub file: String,
    /// How strongly this layer shifts with head yaw/pitch (0 = static, 1 = full head).
    #[serde(default)]
    pub parallax: f32,
    /// How strongly this layer swings with head roll and spring sway.
    #[serde(default)]
    pub sway: f32,
    /// `"open"` or `"closed"`: only drawn when the eyes are open/closed.
    #[serde(default)]
    pub blink: Option<String>,
    /// `"neutral"`, `"a"`, `"i"`, `"u"`, `"e"`, `"o"`: mouth shape layer.
    #[serde(default)]
    pub mouth: Option<String>,
    /// `"happy"`, `"angry"`, `"sad"`, `"surprised"`, `"relaxed"`: emotion overlay.
    #[serde(default)]
    pub emotion: Option<String>,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
}

impl Avatar2DConfig {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        if cfg.size[0] == 0 || cfg.size[1] == 0 {
            return Err("avatar canvas size must be non-zero".into());
        }
        Ok(cfg)
    }

    /// Visibility weight for a layer given current expression weights.
    pub fn layer_visibility(layer: &Layer2D, blink: f32, mouth: &[f32; 5], mouth_open: f32, emotion: &str, emotion_weight: f32) -> f32 {
        if let Some(kind) = &layer.blink {
            return match kind.as_str() {
                "open" => (1.0 - blink).clamp(0.0, 1.0),
                "closed" => blink.clamp(0.0, 1.0),
                _ => 1.0,
            };
        }
        if let Some(kind) = &layer.mouth {
            return match kind.as_str() {
                "neutral" => (1.0 - mouth_open).clamp(0.0, 1.0),
                "a" => mouth[0],
                "i" => mouth[1],
                "u" => mouth[2],
                "e" => mouth[3],
                "o" => mouth[4],
                _ => 1.0,
            };
        }
        if let Some(kind) = &layer.emotion {
            return if kind == emotion { emotion_weight.clamp(0.0, 1.0) } else { 0.0 };
        }
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_config() {
        let json = r#"{
            "name": "Test",
            "size": [1280, 720],
            "head_pivot": [640, 300],
            "layers": [
                {"id": "body", "file": "body.png", "parallax": 0.1, "sway": 0.2},
                {"id": "eyes_open", "file": "eyes_open.png", "blink": "open"},
                {"id": "mouth_a", "file": "mouth_a.png", "mouth": "a"}
            ]
        }"#;
        let cfg: Avatar2DConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.layers.len(), 3);
        assert_eq!(cfg.layers[0].opacity, 1.0);
        assert_eq!(cfg.layers[1].blink.as_deref(), Some("open"));
    }

    #[test]
    fn visibility_follows_blink_and_mouth() {
        let open = Layer2D {
            id: "e".into(),
            file: "e.png".into(),
            parallax: 0.0,
            sway: 0.0,
            blink: Some("open".into()),
            mouth: None,
            emotion: None,
            opacity: 1.0,
        };
        assert!((Avatar2DConfig::layer_visibility(&open, 0.25, &[0.0; 5], 0.0, "", 0.0) - 0.75).abs() < 1e-6);
        let mouth_a = Layer2D {
            mouth: Some("a".into()),
            blink: None,
            ..open.clone()
        };
        assert!((Avatar2DConfig::layer_visibility(&mouth_a, 0.0, &[0.6, 0.1, 0.1, 0.1, 0.1], 0.5, "", 0.0) - 0.6).abs() < 1e-6);
    }
}
