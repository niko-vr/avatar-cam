//! MediaPipe Pose (full) ONNX pipeline: 33 body landmarks.
//!
//! Like MediaPipe, the next crop comes from the auxiliary landmarks of the previous frame;
//! the detector only runs while no body is tracked.

use crate::face::blaze_anchors;
use crate::frame::Frame;
use anyhow::{Result, anyhow};
use ort::environment::Environment;
use ort::session::{Session, SessionOutputs};
use ort::value::TensorRef;
use std::path::Path;

const DET_SIZE: usize = 224;
const LM_SIZE: usize = 256;
const NUM_ANCHORS: usize = 2254;
const STRIDES: [usize; 5] = [8, 16, 32, 32, 32];
/// Box (4 values) followed by four keypoints, each (x, y).
const DET_VALUES: usize = 12;
const DET_SCORE: f32 = 0.5;
const PRESENCE: f32 = 0.5;
const NUM_LANDMARKS: usize = 33;
/// Values per landmark: x, y, z, visibility, presence.
const LM_VALUES: usize = 5;

/// 33 pose landmarks.
#[derive(Clone, Debug)]
pub struct PoseResult {
    /// x and y in units of the frame width, y down.
    pub landmarks: [[f32; 2]; NUM_LANDMARKS],
    /// Depth in units of the frame width; smaller is closer to the camera.
    pub depth: [f32; NUM_LANDMARKS],
    /// Visibility in `[0, 1]`; zero for joints outside the frame.
    pub confidence: [f32; NUM_LANDMARKS],
    /// 3D position in metres: x right in the picture, y up, z toward the camera.
    pub world: [[f32; 3]; NUM_LANDMARKS],
}

/// Oriented square crop in pixels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Roi {
    pub center: [f32; 2],
    pub half: f32,
    pub angle: f32,
}

impl Roi {
    /// Crop around `center` with the body axis pointing at `scale_point`.
    fn from_points(center: [f32; 2], scale_point: [f32; 2]) -> Option<Self> {
        let dx = scale_point[0] - center[0];
        let dy = scale_point[1] - center[1];
        let half = dx.hypot(dy) * 1.25;
        let angle = std::f32::consts::FRAC_PI_2 + dy.atan2(dx);
        (half.is_finite() && half >= 16.0 && angle.is_finite()).then_some(Self { center, half, angle })
    }
}

/// Body tracking pipeline.
pub struct BodyTracker {
    detector: Session,
    landmarks: Session,
    anchors: Vec<[f32; 2]>,
    roi: Option<Roi>,
    buf: Vec<f32>,
}

impl BodyTracker {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        let anchors = blaze_anchors(DET_SIZE, &STRIDES, 2);
        if anchors.len() != NUM_ANCHORS {
            return Err(anyhow!("pose anchor mismatch: {}", anchors.len()));
        }
        Ok(Self {
            detector: crate::onnx::load_session(env, &dir.join("pose_detector.onnx"), 2)?,
            landmarks: crate::onnx::load_session(env, &dir.join("pose_full.onnx"), 2)?,
            anchors,
            roi: None,
            buf: Vec::new(),
        })
    }

    /// Track the body on a camera frame.
    pub fn track(&mut self, frame: &Frame) -> Result<Option<PoseResult>> {
        let roi = match self.roi.take() {
            Some(roi) => Some(roi),
            None => self.detect(frame)?,
        };
        match roi {
            Some(roi) => self.detect_landmarks(frame, roi),
            None => Ok(None),
        }
    }

    fn detect(&mut self, frame: &Frame) -> Result<Option<Roi>> {
        let lb = frame.to_letterboxed_rgb_tensor(DET_SIZE, DET_SIZE, 2.0 / 255.0, -1.0, &mut self.buf);
        let input = TensorRef::from_array_view(([1usize, DET_SIZE, DET_SIZE, 3], self.buf.as_slice()))?;
        let outputs = self.detector.run(ort::inputs!["input_1" => input])?;
        let raw = output_f32(&outputs, "Identity", 0)?;
        let logits = output_f32(&outputs, "Identity_1", 1)?;
        if raw.len() < NUM_ANCHORS * DET_VALUES || logits.len() < NUM_ANCHORS {
            return Err(anyhow!("unexpected pose detector output sizes: {} / {}", raw.len(), logits.len()));
        }
        let Some((i, logit)) = logits[..NUM_ANCHORS]
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return Ok(None);
        };
        if !(sigmoid(logit) >= DET_SCORE) {
            return Ok(None);
        }
        // Keypoint 0 is the crop center, keypoint 1 gives its size and direction.
        let keypoint = |k: usize| {
            let v = &raw[i * DET_VALUES + 4 + k * 2..];
            let size = DET_SIZE as f32;
            [
                (v[0] + self.anchors[i][0] * size - lb.offset_x) / lb.scale,
                (v[1] + self.anchors[i][1] * size - lb.offset_y) / lb.scale,
            ]
        };
        Ok(Roi::from_points(keypoint(0), keypoint(1)))
    }

    fn detect_landmarks(&mut self, frame: &Frame, roi: Roi) -> Result<Option<PoseResult>> {
        frame.to_rotated_rect_tensor(roi.center, roi.half, roi.half, roi.angle, LM_SIZE, 1.0 / 255.0, 0.0, &mut self.buf);
        let input = TensorRef::from_array_view(([1usize, LM_SIZE, LM_SIZE, 3], self.buf.as_slice()))?;
        let outputs = self.landmarks.run(ort::inputs!["input_1" => input])?;
        let raw = output_f32(&outputs, "Identity", 0)?;
        let presence = output_f32(&outputs, "Identity_1", 1)?;
        let world = output_f32(&outputs, "Identity_4", 4)?;
        // The two landmarks after the body joints describe the crop for the next frame.
        if raw.len() < (NUM_LANDMARKS + 2) * LM_VALUES || world.len() < NUM_LANDMARKS * 3 {
            return Err(anyhow!("unexpected pose output size {}", raw.len()));
        }
        if !raw.iter().chain(world).all(|v| v.is_finite()) || !presence.first().is_some_and(|p| *p >= PRESENCE) {
            return Ok(None);
        }
        let (sin, cos) = roi.angle.sin_cos();
        let unit = roi.half * 2.0 / LM_SIZE as f32;
        let point = |i: usize| {
            let x = raw[i * LM_VALUES] * unit - roi.half;
            let y = raw[i * LM_VALUES + 1] * unit - roi.half;
            [x * cos - y * sin + roi.center[0], x * sin + y * cos + roi.center[1]]
        };
        self.roi = Roi::from_points(point(NUM_LANDMARKS), point(NUM_LANDMARKS + 1));

        let (w, h) = (frame.width as f32, frame.height as f32);
        let mut out = PoseResult {
            landmarks: [[0.0; 2]; NUM_LANDMARKS],
            depth: std::array::from_fn(|i| raw[i * LM_VALUES + 2] * unit / w),
            confidence: [0.0; NUM_LANDMARKS],
            // The crop was turned to put the body upright; turn the joints back.
            world: std::array::from_fn(|i| {
                let [x, y, z] = [world[i * 3], world[i * 3 + 1], world[i * 3 + 2]];
                [x * cos - y * sin, -(x * sin + y * cos), -z]
            }),
        };
        for i in 0..NUM_LANDMARKS {
            let p = point(i);
            out.landmarks[i] = [p[0] / w, p[1] / w];
            // The model happily invents joints outside the picture; those must not move the avatar.
            if (0.0..w).contains(&p[0]) && (0.0..h).contains(&p[1]) {
                out.confidence[i] = sigmoid(raw[i * LM_VALUES + 3]).min(sigmoid(raw[i * LM_VALUES + 4]));
            }
        }
        Ok(Some(out))
    }
}

pub(crate) fn output_f32<'a>(outputs: &'a SessionOutputs<'_>, name: &str, idx: usize) -> Result<&'a [f32]> {
    let value = outputs.get(name).unwrap_or_else(|| &outputs[idx]);
    Ok(value.try_extract_tensor::<f32>()?.1)
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
