//! MediaPipe Hands ONNX pipeline: 21 landmarks for each hand.
//!
//! The body pose tells where each hand is, so the palm detector only looks at a small crop
//! around the wrist and the side of the hand is known. Once found, a hand is followed by its
//! own landmarks until it is lost.

use crate::body::{PoseResult, Roi, output_f32, sigmoid};
use crate::face::blaze_anchors;
use crate::frame::Frame;
use anyhow::{Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

const DET_SIZE: usize = 192;
const LM_SIZE: usize = 224;
const NUM_ANCHORS: usize = 2016;
const STRIDES: [usize; 4] = [8, 16, 16, 16];
/// Box (4 values) followed by seven keypoints, each (x, y).
const DET_VALUES: usize = 18;
const DET_SCORE: f32 = 0.5;
const PRESENCE: f32 = 0.5;
pub const NUM_LANDMARKS: usize = 21;
/// Landmarks that stay put when the fingers bend; they define the next crop.
const PALM: [usize; 12] = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];
/// The palm detector runs on every n-th frame while a hand is missing.
const SEARCH_EVERY: u32 = 2;
/// Pose wrist confidence needed to look for a hand there.
const WRIST_CONFIDENCE: f32 = 0.3;

/// Landmarks of one hand in units of the frame width: x right, y down, smaller z is closer.
pub type HandLandmarks = [[f32; 3]; NUM_LANDMARKS];

pub struct HandTracker {
    detector: Session,
    landmarks: Session,
    anchors: Vec<[f32; 2]>,
    /// Crops for the next frame: left, right.
    rois: [Option<Roi>; 2],
    frame: u32,
    buf: Vec<f32>,
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn xy(p: [f32; 3]) -> [f32; 2] {
    [p[0], p[1]]
}

impl HandTracker {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        let anchors = blaze_anchors(DET_SIZE, &STRIDES, 2);
        if anchors.len() != NUM_ANCHORS {
            return Err(anyhow!("palm anchor mismatch: {}", anchors.len()));
        }
        Ok(Self {
            detector: crate::onnx::load_session(env, &dir.join("hand_detector.onnx"), 2)?,
            landmarks: crate::onnx::load_session(env, &dir.join("hand_landmarks.onnx"), 2)?,
            anchors,
            rois: [None; 2],
            frame: 0,
            buf: Vec::new(),
        })
    }

    /// Track the left and the right hand of the given body.
    pub fn track(&mut self, frame: &Frame, pose: Option<&PoseResult>) -> Result<[Option<HandLandmarks>; 2]> {
        self.frame = self.frame.wrapping_add(1);
        let Some(pose) = pose else {
            self.rois = [None; 2];
            return Ok([None; 2]);
        };
        let w = frame.width as f32;
        let mut hands = [None; 2];
        for side in 0..2 {
            let (shoulder, wrist) = (pose.landmarks[11 + side], pose.landmarks[15 + side]);
            let elbow = pose.landmarks[13 + side];
            let reach = distance(pose.landmarks[11], pose.landmarks[12])
                .max(distance(shoulder, elbow))
                .max(distance(elbow, wrist));
            let sure = pose.confidence[15 + side] >= WRIST_CONFIDENCE;
            let mut roi = self.rois[side].take();
            if roi.is_none() && sure && self.frame % SEARCH_EVERY == 0 {
                let knuckles: [f32; 2] =
                    std::array::from_fn(|k| (pose.landmarks[17 + side][k] + pose.landmarks[19 + side][k]) * 0.5);
                let center = knuckles.map(|v| v * w);
                roi = self.detect(frame, center, reach * 0.6 * w)?;
            }
            let Some(roi) = roi else { continue };
            let Some(hand) = self.detect_landmarks(frame, roi, side)? else { continue };
            // A crop that slipped to something else no longer matches the arm.
            if sure && distance(xy(hand[0]), wrist) > reach * 0.7 {
                self.rois[side] = None;
                continue;
            }
            hands[side] = Some(hand);
        }
        // Both crops on one hand: keep the side whose wrist is closer.
        if let [Some(l), Some(r)] = &hands {
            let size = distance(xy(l[0]), xy(l[9])).max(distance(xy(r[0]), xy(r[9])));
            if distance(xy(l[9]), xy(r[9])) < size * 0.35 {
                let off = |hand: &HandLandmarks, side: usize| distance(xy(hand[0]), pose.landmarks[15 + side]);
                let wrong = if off(l, 0) > off(r, 1) { 0 } else { 1 };
                hands[wrong] = None;
                self.rois[wrong] = None;
            }
        }
        Ok(hands)
    }

    /// Look for a palm in a square crop; returns the crop of the whole hand.
    fn detect(&mut self, frame: &Frame, center: [f32; 2], half: f32) -> Result<Option<Roi>> {
        if !(half >= 16.0) {
            return Ok(None);
        }
        frame.to_rotated_rect_tensor(center, half, half, 0.0, DET_SIZE, 1.0 / 255.0, 0.0, &mut self.buf);
        let input = TensorRef::from_array_view(([1usize, DET_SIZE, DET_SIZE, 3], self.buf.as_slice()))?;
        let outputs = self.detector.run(ort::inputs!["input_1" => input])?;
        let raw = output_f32(&outputs, "Identity", 0)?;
        let logits = output_f32(&outputs, "Identity_1", 1)?;
        if raw.len() < NUM_ANCHORS * DET_VALUES || logits.len() < NUM_ANCHORS {
            return Err(anyhow!("unexpected palm detector output sizes: {} / {}", raw.len(), logits.len()));
        }
        let best = logits[..NUM_ANCHORS].iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        let Some((i, _)) = best.filter(|(_, logit)| sigmoid(*logit) >= DET_SCORE) else {
            return Ok(None);
        };
        let v = &raw[i * DET_VALUES..][..DET_VALUES];
        let unit = half * 2.0 / DET_SIZE as f32;
        let point = |k: usize| -> [f32; 2] {
            std::array::from_fn(|a| (v[k + a] + self.anchors[i][a] * DET_SIZE as f32) * unit - half + center[a])
        };
        let (palm, wrist, middle) = (point(0), point(4), point(4 + 2 * 2));
        Ok(hand_roi(palm, v[2].max(v[3]) * unit, wrist, middle, 0.5, 2.6))
    }

    fn detect_landmarks(&mut self, frame: &Frame, roi: Roi, side: usize) -> Result<Option<HandLandmarks>> {
        frame.to_rotated_rect_tensor(roi.center, roi.half, roi.half, roi.angle, LM_SIZE, 1.0 / 255.0, 0.0, &mut self.buf);
        let input = TensorRef::from_array_view(([1usize, LM_SIZE, LM_SIZE, 3], self.buf.as_slice()))?;
        let outputs = self.landmarks.run(ort::inputs!["input_1" => input])?;
        let raw = output_f32(&outputs, "Identity", 0)?;
        let presence = output_f32(&outputs, "Identity_1", 1)?;
        if raw.len() < NUM_LANDMARKS * 3 {
            return Err(anyhow!("unexpected hand output size {}", raw.len()));
        }
        // The model already outputs a probability here.
        if !raw.iter().all(|v| v.is_finite()) || !presence.first().is_some_and(|p| *p >= PRESENCE) {
            return Ok(None);
        }
        let (sin, cos) = roi.angle.sin_cos();
        let unit = roi.half * 2.0 / LM_SIZE as f32;
        let pixels: HandLandmarks = std::array::from_fn(|i| {
            let x = raw[i * 3] * unit - roi.half;
            let y = raw[i * 3 + 1] * unit - roi.half;
            [x * cos - y * sin + roi.center[0], x * sin + y * cos + roi.center[1], raw[i * 3 + 2] * unit]
        });
        self.rois[side] = next_roi(&pixels);
        let w = frame.width as f32;
        Ok(Some(pixels.map(|p| p.map(|v| v / w))))
    }
}

/// Square crop with the hand pointing up, moved by `shift` and enlarged by `scale` palm sizes.
fn hand_roi(center: [f32; 2], size: f32, wrist: [f32; 2], fingers: [f32; 2], shift: f32, scale: f32) -> Option<Roi> {
    let angle = std::f32::consts::FRAC_PI_2 + (fingers[1] - wrist[1]).atan2(fingers[0] - wrist[0]);
    let (sin, cos) = angle.sin_cos();
    let center = [center[0] + shift * size * sin, center[1] - shift * size * cos];
    let half = size * scale * 0.5;
    (half.is_finite() && half >= 8.0 && angle.is_finite()).then_some(Roi { center, half, angle })
}

fn next_roi(p: &HandLandmarks) -> Option<Roi> {
    let fingers: [f32; 2] = std::array::from_fn(|k| ((p[5][k] + p[13][k]) * 0.5 + p[9][k]) * 0.5);
    let wrist = xy(p[0]);
    let angle = std::f32::consts::FRAC_PI_2 + (fingers[1] - wrist[1]).atan2(fingers[0] - wrist[0]);
    let (sin, cos) = angle.sin_cos();
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for i in PALM {
        let q = [p[i][0] * cos + p[i][1] * sin, -p[i][0] * sin + p[i][1] * cos];
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
    let center = [mid[0] * cos - mid[1] * sin, mid[0] * sin + mid[1] * cos];
    hand_roi(center, (hi[0] - lo[0]).max(hi[1] - lo[1]), wrist, fingers, 0.1, 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_moves_from_the_palm_toward_the_fingers() {
        // Fingers up, then fingers to the right.
        let up = hand_roi([100.0, 100.0], 40.0, [100.0, 120.0], [100.0, 80.0], 0.5, 2.6).unwrap();
        assert!(up.angle.abs() < 1e-5 && (up.center[1] - 80.0).abs() < 1e-3 && (up.half - 52.0).abs() < 1e-3);
        let right = hand_roi([100.0, 100.0], 40.0, [80.0, 100.0], [120.0, 100.0], 0.5, 2.6).unwrap();
        assert!((right.center[0] - 120.0).abs() < 1e-3 && (right.center[1] - 100.0).abs() < 1e-3);
    }
}
