//! MediaPipe Face Landmarker ONNX pipeline: BlazeFace detection, 478 landmarks,
//! 52 blendshapes and head pose.
//!
//! The tracking loop (crop from the previous landmarks, presence gate, merged detection
//! and landmark filter) is ported from setsumi-vrc/VRC-Openface (MIT), see
//! `licenses/VRC-Openface-MIT.txt`. The detector only runs while no face is tracked.

use crate::frame::Frame;
use crate::head::fit_head;
use anyhow::{Context, Result, anyhow};
use avatar_core::blendshape;
use avatar_core::motion::{EyeGaze, HeadPose};
use ort::environment::Environment;
use ort::session::{Session, SessionOutputs};
use ort::value::TensorRef;
use std::path::Path;

const DET_SIZE: usize = 128;
const LM_SIZE: usize = 256;
const NUM_ANCHORS: usize = 896;
const NUM_LANDMARKS: usize = 478;
const DET_STRIDES: [usize; 4] = [8, 16, 16, 16];
const ANCHORS_PER_CELL: usize = 2;
/// Box centre and size followed by six keypoints, each (x, y).
const DET_VALUES: usize = 16;
const DET_SCORE: f32 = 0.5;
const MERGE_IOU: f32 = 0.3;
/// While no face is tracked the detector runs on one frame in this many.
const SEARCH_EVERY: u32 = 2;

/// Oriented square crop in pixels.
#[derive(Clone, Copy, Debug)]
struct FaceRect {
    center: [f32; 2],
    side: f32,
    angle: f32,
}

impl FaceRect {
    fn is_valid(&self) -> bool {
        self.center.iter().all(|v| v.is_finite()) && self.angle.is_finite() && self.side.is_finite() && self.side >= 16.0
    }
}

/// Full face tracking result for one frame.
#[derive(Clone, Debug)]
pub struct FaceResult {
    /// 478 landmarks: x/y normalized by the frame size, z by the frame width.
    pub landmarks: Vec<[f32; 3]>,
    pub blendshapes: [f32; blendshape::COUNT],
    /// `None` when the landmarks do not fit a face well enough.
    pub head: Option<HeadPose>,
    pub eyes: EyeGaze,
}

/// Face tracking pipeline.
pub struct FaceTracker {
    detector: Session,
    landmarks: Session,
    blendshapes: Session,
    anchors: Vec<[f32; 2]>,
    subset: Vec<usize>,
    canonical: Vec<[f32; 3]>,
    rect: Option<FaceRect>,
    searching: u32,
    frame_size: (u32, u32),
    filter: LandmarkFilter,
    buf: Vec<f32>,
}

impl FaceTracker {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        let subset: Vec<usize> = serde_json::from_str(
            &std::fs::read_to_string(dir.join("blendshape_subset.json")).context("read blendshape_subset.json")?,
        )
        .context("parse blendshape_subset.json")?;
        if subset.len() != 146 || subset.iter().any(|i| *i >= NUM_LANDMARKS) {
            return Err(anyhow!("blendshape subset must have 146 landmark indices"));
        }
        let canonical = load_canonical_obj(&dir.join("canonical_face_model.obj"))?;
        if canonical.len() < 468 {
            return Err(anyhow!("canonical face model has {} vertices, expected 468", canonical.len()));
        }
        Ok(Self {
            detector: crate::onnx::load_session(env, &dir.join("face_detector.onnx"), 1)?,
            landmarks: crate::onnx::load_session(env, &dir.join("face_landmarks_detector.onnx"), 1)?,
            blendshapes: crate::onnx::load_session(env, &dir.join("face_blendshapes.onnx"), 1)?,
            anchors: blaze_anchors(DET_SIZE, &DET_STRIDES, ANCHORS_PER_CELL),
            subset,
            canonical,
            rect: None,
            searching: 0,
            frame_size: (0, 0),
            filter: LandmarkFilter::default(),
            buf: Vec::new(),
        })
    }

    fn lose_track(&mut self) {
        self.rect = None;
        self.filter = LandmarkFilter::default();
    }

    /// Run the full face pipeline on a camera frame taken at `timestamp_ms`.
    pub fn track(&mut self, frame: &Frame, timestamp_ms: u64) -> Result<Option<FaceResult>> {
        if self.frame_size != (frame.width, frame.height) {
            self.lose_track();
            self.frame_size = (frame.width, frame.height);
        }
        let rect = match self.rect {
            Some(rect) => Some(rect),
            None => {
                let skip = !self.searching.is_multiple_of(SEARCH_EVERY);
                self.searching = self.searching.wrapping_add(1);
                if skip {
                    return Ok(None);
                }
                self.detect(frame)?
            }
        };
        let Some(rect) = rect.filter(FaceRect::is_valid) else {
            self.lose_track();
            return Ok(None);
        };
        let Some(mut points) = self.detect_landmarks(frame, rect)? else {
            self.lose_track();
            return Ok(None);
        };
        self.rect = Some(landmarks_rect(&points));
        self.searching = 0;
        self.filter.apply(&mut points, timestamp_ms);

        let blendshapes = self.detect_blendshapes(&points)?;
        let (w, h) = (frame.width as f32, frame.height as f32);
        Ok(Some(FaceResult {
            head: fit_head(&self.canonical, &points),
            eyes: estimate_gaze(&blendshapes),
            blendshapes,
            landmarks: points.iter().map(|p| [p[0] / w, p[1] / h, p[2] / w]).collect(),
        }))
    }

    /// Full-frame detection: the landmark crop for the most confident face.
    fn detect(&mut self, frame: &Frame) -> Result<Option<FaceRect>> {
        let lb = frame.to_letterboxed_rgb_tensor(DET_SIZE, DET_SIZE, 2.0 / 255.0, -1.0, &mut self.buf);
        let input = TensorRef::from_array_view(([1usize, DET_SIZE, DET_SIZE, 3], self.buf.as_slice()))?;
        let outputs = self.detector.run(ort::inputs!["input" => input])?;
        let raw = output_f32(&outputs, "regressors", 0)?;
        let logits = output_f32(&outputs, "classificators", 1)?;
        if raw.len() < NUM_ANCHORS * DET_VALUES || logits.len() < NUM_ANCHORS {
            return Err(anyhow!("unexpected face detector output sizes: {} / {}", raw.len(), logits.len()));
        }

        let mut candidates: Vec<(f32, [f32; DET_VALUES])> = Vec::new();
        for (i, anchor) in self.anchors.iter().enumerate() {
            let score = sigmoid(logits[i]);
            if !(score >= DET_SCORE) {
                continue;
            }
            let values = &raw[i * DET_VALUES..(i + 1) * DET_VALUES];
            // The box size (2, 3) is absolute; every other value is an offset from the anchor.
            candidates.push((
                score,
                std::array::from_fn(|j| values[j] + if j == 2 || j == 3 { 0.0 } else { anchor[j % 2] * DET_SIZE as f32 }),
            ));
        }
        let Some(merged) = merge_best(&candidates) else {
            return Ok(None);
        };
        // Keypoints 0 and 1 are the eyes; their direction gives the roll angle.
        Ok(Some(FaceRect {
            center: [(merged[0] - lb.offset_x) / lb.scale, (merged[1] - lb.offset_y) / lb.scale],
            side: merged[2].max(merged[3]) / lb.scale * 1.5,
            angle: (merged[7] - merged[5]).atan2(merged[6] - merged[4]),
        }))
    }

    /// Landmarks in pixels, or `None` when the crop no longer contains a face.
    fn detect_landmarks(&mut self, frame: &Frame, rect: FaceRect) -> Result<Option<Vec<[f32; 3]>>> {
        let half = rect.side * 0.5;
        frame.to_rotated_rect_tensor(rect.center, half, half, rect.angle, LM_SIZE, 1.0 / 255.0, 0.0, &mut self.buf);
        let input = TensorRef::from_array_view(([1usize, LM_SIZE, LM_SIZE, 3], self.buf.as_slice()))?;
        let outputs = self.landmarks.run(ort::inputs!["input_12" => input])?;
        let raw = output_f32(&outputs, "Identity", 0)?;
        // The face-presence output is a logit: below zero means the crop lost the face.
        let presence = output_f32(&outputs, "Identity_1", 1)?;
        if raw.len() < NUM_LANDMARKS * 3 {
            return Err(anyhow!("unexpected face landmarks output size {}", raw.len()));
        }
        if !raw.iter().all(|v| v.is_finite()) || !presence.first().is_some_and(|p| *p >= 0.0) {
            return Ok(None);
        }
        let (sin, cos) = rect.angle.sin_cos();
        let unit = rect.side / LM_SIZE as f32;
        Ok(Some(
            raw[..NUM_LANDMARKS * 3]
                .chunks_exact(3)
                .map(|p| {
                    let x = p[0] * unit - half;
                    let y = p[1] * unit - half;
                    [x * cos - y * sin + rect.center[0], x * sin + y * cos + rect.center[1], p[2] * unit]
                })
                .collect(),
        ))
    }

    fn detect_blendshapes(&mut self, points: &[[f32; 3]]) -> Result<[f32; blendshape::COUNT]> {
        self.buf.clear();
        for &i in &self.subset {
            self.buf.extend_from_slice(&points[i][..2]);
        }
        let input = TensorRef::from_array_view(([1usize, self.subset.len(), 2], self.buf.as_slice()))?;
        let outputs = self.blendshapes.run(ort::inputs!["serving_default_input_points:0" => input])?;
        let raw = output_f32(&outputs, "StatefulPartitionedCall:0", 0)?;
        if raw.len() < blendshape::COUNT || !raw.iter().all(|v| v.is_finite()) {
            return Err(anyhow!("invalid blendshape output ({} values)", raw.len()));
        }
        let mut out = [0.0f32; blendshape::COUNT];
        out.copy_from_slice(&raw[..blendshape::COUNT]);
        blendshape::clamp_all(&mut out);
        Ok(out)
    }
}

/// Score-weighted average of every box overlapping the best one.
fn merge_best(candidates: &[(f32, [f32; DET_VALUES])]) -> Option<[f32; DET_VALUES]> {
    let (_, best) = candidates.iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
    let bounds = |b: &[f32; DET_VALUES]| [b[0] - b[2] * 0.5, b[1] - b[3] * 0.5, b[0] + b[2] * 0.5, b[1] + b[3] * 0.5];
    let area = |b: &[f32; DET_VALUES]| b[2].max(0.0) * b[3].max(0.0);
    let best_box = bounds(best);
    let mut merged = [0.0f32; DET_VALUES];
    let mut total = 0.0f32;
    for (score, b) in candidates {
        let bb = bounds(b);
        let ix = (bb[2].min(best_box[2]) - bb[0].max(best_box[0])).max(0.0);
        let iy = (bb[3].min(best_box[3]) - bb[1].max(best_box[1])).max(0.0);
        let inter = ix * iy;
        if inter / (area(b) + area(best) - inter).max(1e-8) > MERGE_IOU {
            for (m, v) in merged.iter_mut().zip(b) {
                *m += v * score;
            }
            total += score;
        }
    }
    (total > 0.0).then(|| merged.map(|m| m / total))
}

/// Bounds of the points as `(low, high)` in x and y.
fn bounds_xy(points: &[[f32; 3]]) -> ([f32; 2], [f32; 2]) {
    let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
    for p in points {
        for i in 0..2 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    (lo, hi)
}

/// Next-frame crop: bounding square scaled 1.5x, rotated so the eye corners are level.
fn landmarks_rect(points: &[[f32; 3]]) -> FaceRect {
    let (lo, hi) = bounds_xy(points);
    FaceRect {
        center: [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5],
        side: (hi[0] - lo[0]).max(hi[1] - lo[1]) * 1.5,
        angle: (points[263][1] - points[33][1]).atan2(points[263][0] - points[33][0]),
    }
}

/// One-euro filter over all landmark coordinates. Velocity is normalised by the face size,
/// so the response does not depend on the distance to the camera.
#[derive(Default)]
struct LandmarkFilter {
    raw: Vec<[f32; 3]>,
    filtered: Vec<[f32; 3]>,
    derivative: Vec<[f32; 3]>,
    timestamp: u64,
}

impl LandmarkFilter {
    const MIN_CUTOFF: f32 = 0.05;
    const BETA: f32 = 80.0;
    const DERIVATIVE_CUTOFF: f32 = 1.0;

    fn apply(&mut self, points: &mut [[f32; 3]], timestamp_ms: u64) {
        if self.raw.len() != points.len() {
            self.raw = points.to_vec();
            self.filtered = points.to_vec();
            self.derivative = vec![[0.0; 3]; points.len()];
            self.timestamp = timestamp_ms;
            return;
        }
        let alpha = |frequency: f32, cutoff: f32| 1.0 / (1.0 + frequency / (std::f32::consts::TAU * cutoff));
        let frequency = 1000.0 / timestamp_ms.saturating_sub(self.timestamp).max(1) as f32;
        let (lo, hi) = bounds_xy(points);
        let scale = (((hi[0] - lo[0]) + (hi[1] - lo[1])) * 0.5).max(1e-6);
        let alpha_d = alpha(frequency, Self::DERIVATIVE_CUTOFF);
        for (i, point) in points.iter_mut().enumerate() {
            for (c, value) in point.iter_mut().enumerate() {
                let derivative = (*value - self.raw[i][c]) * frequency / scale;
                let d = &mut self.derivative[i][c];
                *d += alpha_d * (derivative - *d);
                let a = alpha(frequency, Self::MIN_CUTOFF + Self::BETA * d.abs());
                let f = &mut self.filtered[i][c];
                *f += a * (*value - *f);
                self.raw[i][c] = *value;
                *value = *f;
            }
        }
        self.timestamp = timestamp_ms;
    }
}

fn output_f32<'a>(outputs: &'a SessionOutputs<'_>, name: &str, idx: usize) -> Result<&'a [f32]> {
    let value = outputs.get(name).unwrap_or_else(|| &outputs[idx]);
    Ok(value.try_extract_tensor::<f32>()?.1)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Generate fixed-size BlazeFace SSD anchors. Layers that share a stride are merged into one
/// grid with all their anchors in the same cell, as MediaPipe's SsdAnchorsCalculator does.
pub fn blaze_anchors(input_size: usize, strides: &[usize], per_cell: usize) -> Vec<[f32; 2]> {
    let mut anchors = Vec::new();
    for layer in strides.chunk_by(|a, b| a == b) {
        let cells = input_size.div_ceil(layer[0]);
        let center = |i: usize| (i as f32 + 0.5) / cells as f32;
        for y in 0..cells {
            for x in 0..cells {
                anchors.extend(std::iter::repeat_n([center(x), center(y)], per_cell * layer.len()));
            }
        }
    }
    anchors
}

pub(crate) fn load_canonical_obj(path: &Path) -> Result<Vec<[f32; 3]>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    text.lines()
        .filter_map(|line| line.strip_prefix("v "))
        .map(|rest| {
            let v: Vec<f32> = rest.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
            <[f32; 3]>::try_from(v).map_err(|_| anyhow!("bad vertex line: {rest}"))
        })
        .collect()
}

fn estimate_gaze(b: &[f32; blendshape::COUNT]) -> EyeGaze {
    let avg = |i: usize, j: usize| (b[i] + b[j]) * 0.5;
    EyeGaze {
        yaw: avg(blendshape::EYE_LOOK_OUT_LEFT, blendshape::EYE_LOOK_IN_RIGHT)
            - avg(blendshape::EYE_LOOK_IN_LEFT, blendshape::EYE_LOOK_OUT_RIGHT),
        pitch: avg(blendshape::EYE_LOOK_UP_LEFT, blendshape::EYE_LOOK_UP_RIGHT)
            - avg(blendshape::EYE_LOOK_DOWN_LEFT, blendshape::EYE_LOOK_DOWN_RIGHT),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_match_mediapipe_layout() {
        let face = blaze_anchors(128, &DET_STRIDES, 2);
        assert_eq!(face.len(), 896);
        assert_eq!(blaze_anchors(224, &[8, 16, 32, 32, 32], 2).len(), 2254);
        // The 8x8 layers share cells: six identical anchors in a row, then the next cell.
        assert!(face[512..518].iter().all(|a| *a == face[512]));
        assert_ne!(face[518], face[512]);
    }

    #[test]
    fn landmark_filter_calms_noise_and_follows_motion() {
        let base: Vec<[f32; 3]> = (0..NUM_LANDMARKS).map(|i| [(i % 20) as f32 * 10.0, (i / 20) as f32 * 10.0, 0.0]).collect();
        let mut filter = LandmarkFilter::default();
        let mut jitter = 0.0f32;
        for f in 0..90u64 {
            let noise = if f % 2 == 0 { 0.4 } else { -0.4 };
            let mut pts: Vec<_> = base.iter().map(|p| [p[0] + noise, p[1], p[2]]).collect();
            filter.apply(&mut pts, f * 33);
            if f > 30 {
                jitter = jitter.max((pts[5][0] - base[5][0]).abs());
            }
        }
        assert!(jitter < 0.2, "jitter {jitter}");
        let mut last = 0.0;
        for f in 90..96u64 {
            let mut pts: Vec<_> = base.iter().map(|p| [p[0] + 40.0, p[1], p[2]]).collect();
            filter.apply(&mut pts, f * 33);
            last = pts[5][0] - base[5][0];
        }
        assert!(last > 36.0, "lagging: {last}");
    }
}
