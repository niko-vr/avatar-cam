//! Turns raw face and body results into calm, calibrated avatar motion.
//!
//! Face and body are independent stages so each can run on its own thread: a slow body
//! model must never delay the face.

use crate::body::{BodyTracker, PoseResult};
use crate::hand::{HandLandmarks, HandTracker};
use crate::face::FaceTracker;
use crate::frame::Frame;
use anyhow::Result;
use avatar_core::blendshape;
use avatar_core::filter::OneEuroFilter;
use avatar_core::motion::{BodyPose, HandPose, EyeGaze, HeadPose, MotionState, Placement, TorsoPose};
use ort::environment::Environment;
use std::path::Path;

/// Length of the neutral-face calibration.
const CALIBRATION_S: f32 = 1.5;
/// After losing the face the pose is held, then eased to neutral.
const HOLD_S: f32 = 0.4;
const RELEASE_S: f32 = 1.2;
const RETURN_S: f32 = 0.3;
/// Head yaw, pitch, roll, gaze yaw and pitch, then picture position x, y and log size.
const POSE_CHANNELS: usize = 8;
const PLACEMENT: usize = 5;
/// Largest offset the automatic calibration may treat as "looking straight ahead".
const AUTO_CENTER_LIMIT: [f32; POSE_CHANNELS] = [0.44, 0.40, 0.18, 0.5, 0.5, f32::MAX, f32::MAX, f32::MAX];
/// One Euro settings for the torso yaw and roll. Yaw comes from the depth guess of the pose
/// model, which wanders by several degrees on a still person, so it is damped harder.
const TORSO_FILTERS: [(f32, f32); 2] = [(0.35, 0.4), (0.8, 3.0)];
/// Torso yaw below this is treated as noise.
const TORSO_YAW_DEADZONE: f32 = 0.14;

/// One face measurement.
#[derive(Clone, Copy)]
pub struct FaceSample<'a> {
    /// `None` when only the head pose is unreliable.
    pub head: Option<HeadPose>,
    pub eyes: EyeGaze,
    pub placement: Placement,
    pub blendshapes: &'a [f32; blendshape::COUNT],
}

/// Absolute place of the head in the picture. `aspect` is frame height / width.
fn measure_placement(landmarks: &[[f32; 3]], aspect: f32) -> Placement {
    let point = |i: usize| {
        let p = landmarks[i];
        [p[0], p[1] * aspect, p[2]]
    };
    let distance = |a: usize, b: usize| {
        let (a, b) = (point(a), point(b));
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt()
    };
    // The points in front of the ears lie near the turning axis, so turning the head does not
    // look like a step aside. Size uses 3D distances that the mouth cannot change.
    let (l, r) = (point(234), point(454));
    let size = distance(33, 263) + distance(10, 2);
    Placement { x: (l[0] + r[0]) * 0.5, y: (l[1] + r[1]) * 0.5, zoom: size.max(1e-3).ln() }
}

/// Calibrated face motion.
#[derive(Clone, Debug)]
pub struct FaceMotion {
    pub found: bool,
    pub calibrating: bool,
    pub head: HeadPose,
    pub placement: Placement,
    pub eyes: EyeGaze,
    pub blendshapes: [f32; blendshape::COUNT],
}

impl FaceMotion {
    pub fn write_to(&self, state: &mut MotionState) {
        state.face_found = self.found;
        state.head = self.head;
        state.placement = self.placement;
        state.eyes = self.eyes;
        state.blendshapes = self.blendshapes;
    }
}

struct Sample {
    pose: [f32; POSE_CHANNELS],
    blendshapes: [f32; blendshape::COUNT],
}

struct Calibration {
    samples: Vec<Sample>,
    elapsed: f32,
    /// Requested by the user: accept any head pose as the new center.
    manual: bool,
}

/// Smoothing, neutral calibration and loss handling for face results.
pub struct FaceSmoother {
    pose_filters: [OneEuroFilter; POSE_CHANNELS],
    blendshape_filters: Vec<OneEuroFilter>,
    center: [f32; POSE_CHANNELS],
    center_target: [f32; POSE_CHANNELS],
    placed: bool,
    neutral: [f32; blendshape::COUNT],
    neutral_target: [f32; blendshape::COUNT],
    calibration: Option<Calibration>,
    pose: [f32; POSE_CHANNELS],
    blendshapes: [f32; blendshape::COUNT],
    presence: f32,
    last_seen: Option<f32>,
    last_time: Option<f32>,
}

impl Default for FaceSmoother {
    fn default() -> Self {
        Self {
            pose_filters: std::array::from_fn(|i| {
                if i < PLACEMENT { OneEuroFilter::new(1.7, 4.0, 1.0) } else { OneEuroFilter::new(1.2, 8.0, 1.0) }
            }),
            blendshape_filters: (0..blendshape::COUNT).map(|_| OneEuroFilter::new(4.0, 3.0, 1.0)).collect(),
            center: [0.0; POSE_CHANNELS],
            center_target: [0.0; POSE_CHANNELS],
            placed: false,
            neutral: [0.0; blendshape::COUNT],
            neutral_target: [0.0; blendshape::COUNT],
            calibration: Some(Calibration { samples: Vec::new(), elapsed: 0.0, manual: false }),
            pose: [0.0; POSE_CHANNELS],
            blendshapes: [0.0; blendshape::COUNT],
            presence: 0.0,
            last_seen: None,
            last_time: None,
        }
    }
}

impl FaceSmoother {
    /// Take the pose and expression of the next moments as the new neutral.
    pub fn recalibrate(&mut self) {
        self.calibration = Some(Calibration { samples: Vec::new(), elapsed: 0.0, manual: true });
    }

    /// `measured` is `None` when no face was found.
    pub fn update(&mut self, measured: Option<FaceSample>, t: f32) -> FaceMotion {
        let dt = self.last_time.map_or(0.0, |last| (t - last).clamp(0.0, 0.25));
        self.last_time = Some(t);
        let found = measured.is_some();

        if let Some(FaceSample { head, eyes, placement, blendshapes }) = measured {
            if self.last_seen.is_none_or(|seen| t - seen > HOLD_S) {
                self.pose_filters.iter_mut().for_each(OneEuroFilter::reset);
                self.blendshape_filters.iter_mut().for_each(OneEuroFilter::reset);
            }
            self.last_seen = Some(t);
            if let Some(head) = head {
                let raw = [
                    head.yaw,
                    head.pitch,
                    head.roll,
                    eyes.yaw,
                    eyes.pitch,
                    placement.x,
                    placement.y,
                    placement.zoom,
                ];
                if !self.placed {
                    // Until calibration ends the first seen place is the resting place.
                    self.placed = true;
                    self.center[PLACEMENT..].copy_from_slice(&raw[PLACEMENT..]);
                    self.center_target[PLACEMENT..].copy_from_slice(&raw[PLACEMENT..]);
                }
                self.calibrate(&raw, blendshapes, dt);
                for (out, (filter, v)) in self.pose.iter_mut().zip(self.pose_filters.iter_mut().zip(raw)) {
                    *out = filter.filter(v, t);
                }
            }
            for (out, (filter, v)) in
                self.blendshapes.iter_mut().zip(self.blendshape_filters.iter_mut().zip(blendshapes))
            {
                *out = filter.filter(*v, t);
            }
            self.presence = (self.presence + dt / RETURN_S).min(1.0);
        } else if self.last_seen.is_none_or(|seen| t - seen > HOLD_S) {
            self.presence = (self.presence - dt / RELEASE_S).max(0.0);
        }

        let k = 1.0 - (-dt / 0.3).exp();
        for (c, target) in self.center.iter_mut().zip(self.center_target) {
            *c += (target - *c) * k;
        }
        for (n, target) in self.neutral.iter_mut().zip(self.neutral_target) {
            *n += (target - *n) * k;
        }

        let w = self.presence * self.presence * (3.0 - 2.0 * self.presence);
        let p: [f32; POSE_CHANNELS] = std::array::from_fn(|i| (self.pose[i] - self.center[i]) * w);
        FaceMotion {
            found,
            calibrating: found && self.calibration.is_some(),
            head: HeadPose { yaw: p[0], pitch: p[1], roll: p[2] },
            placement: Placement { x: p[5], y: p[6], zoom: p[7] },
            eyes: EyeGaze { yaw: p[3].clamp(-1.0, 1.0), pitch: p[4].clamp(-1.0, 1.0) },
            blendshapes: std::array::from_fn(|i| {
                let n = self.neutral[i];
                ((self.blendshapes[i] - n) / (1.0 - n)).clamp(0.0, 1.0) * w
            }),
        }
    }

    fn calibrate(&mut self, pose: &[f32; POSE_CHANNELS], blendshapes: &[f32; blendshape::COUNT], dt: f32) {
        let Some(calibration) = &mut self.calibration else {
            return;
        };
        calibration.elapsed += dt;
        calibration.samples.push(Sample { pose: *pose, blendshapes: *blendshapes });
        if calibration.elapsed < CALIBRATION_S || calibration.samples.len() < 5 {
            return;
        }
        // The median ignores blinks and short movements.
        let samples = &calibration.samples;
        for i in 0..POSE_CHANNELS {
            let m = median(samples.iter().map(|s| s.pose[i]).collect());
            let limit = if calibration.manual { f32::MAX } else { AUTO_CENTER_LIMIT[i] };
            self.center_target[i] = m.clamp(-limit, limit);
        }
        for i in 0..blendshape::COUNT {
            self.neutral_target[i] =
                median(samples.iter().map(|s| s.blendshapes[i]).collect()).clamp(0.0, neutral_limit(i));
        }
        self.calibration = None;
    }
}

/// How much of a blendshape may be written off as the resting face.
fn neutral_limit(index: usize) -> f32 {
    match index {
        blendshape::EYE_BLINK_LEFT | blendshape::EYE_BLINK_RIGHT => 0.35,
        blendshape::JAW_OPEN => 0.15,
        _ => 0.5,
    }
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// Face stage: camera frame in, calibrated motion out.
pub struct FaceStage {
    tracker: FaceTracker,
    smoother: FaceSmoother,
    landmarks: Vec<[f32; 3]>,
}

impl FaceStage {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        Ok(Self {
            tracker: FaceTracker::load(env, dir)?,
            smoother: FaceSmoother::default(),
            landmarks: Vec::new(),
        })
    }

    pub fn recalibrate(&mut self) {
        self.smoother.recalibrate();
    }

    pub fn process(&mut self, frame: &Frame, timestamp_ms: u64) -> Result<FaceMotion> {
        let result = self.tracker.track(frame, timestamp_ms)?;
        let t = timestamp_ms as f32 / 1000.0;
        let aspect = frame.height as f32 / frame.width.max(1) as f32;
        let sample = result.as_ref().map(|r| FaceSample {
            head: r.head,
            eyes: r.eyes,
            placement: measure_placement(&r.landmarks, aspect),
            blendshapes: &r.blendshapes,
        });
        let motion = self.smoother.update(sample, t);
        self.landmarks = result.map(|r| r.landmarks).unwrap_or_default();
        Ok(motion)
    }

    /// Landmarks of the latest frame, normalized to the frame; empty without a face.
    pub fn landmarks(&self) -> &[[f32; 3]] {
        &self.landmarks
    }
}

/// Seconds a hand keeps its last pose when a frame misses it.
const HAND_HOLD_S: f32 = 0.25;

struct ArmFilters {
    upper: [OneEuroFilter; 3],
    lower: [OneEuroFilter; 3],
    forward: [OneEuroFilter; 3],
    side: [OneEuroFilter; 3],
    curl: [OneEuroFilter; 5],
    outward: [OneEuroFilter; 1],
    hand_seen: Option<f32>,
}

impl Default for ArmFilters {
    fn default() -> Self {
        fn filters<const N: usize>(min_cutoff: f32, beta: f32) -> [OneEuroFilter; N] {
            std::array::from_fn(|_| OneEuroFilter::new(min_cutoff, beta, 1.0))
        }
        Self {
            upper: filters(1.2, 2.5),
            lower: filters(1.2, 2.5),
            forward: filters(1.5, 2.0),
            side: filters(1.5, 2.0),
            curl: filters(2.0, 2.0),
            outward: filters(1.2, 2.5),
            hand_seen: None,
        }
    }
}

fn smooth<const N: usize>(filters: &mut [OneEuroFilter; N], v: [f32; N], t: f32) -> [f32; N] {
    std::array::from_fn(|i| filters[i].filter(v[i], t))
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn unit(v: [f32; 3]) -> Option<[f32; 3]> {
    let n = dot(v, v).sqrt();
    (n > 1e-6).then(|| v.map(|c| c / n))
}

fn angle(a: [f32; 3], b: [f32; 3]) -> f32 {
    match (unit(a), unit(b)) {
        (Some(a), Some(b)) => dot(a, b).clamp(-1.0, 1.0).acos(),
        _ => 0.0,
    }
}

/// Orientation of the palm and how far each finger is bent.
fn measure_hand(p: &HandLandmarks) -> Option<HandPose> {
    let p = p.map(|[x, y, z]| [x, -y, -z]);
    let forward = unit(sub(p[9], p[0]))?;
    let side = sub(p[5], p[17]);
    let along = dot(side, forward);
    let side = unit(std::array::from_fn(|i| side[i] - forward[i] * along))?;
    let bend = |chain: &[usize]| -> f32 {
        chain.windows(3).map(|j| angle(sub(p[j[1]], p[j[0]]), sub(p[j[2]], p[j[1]]))).sum()
    };
    let curl = std::array::from_fn(|f| {
        let (sum, rest, range) = if f == 0 {
            (bend(&[1, 2, 3, 4]), 0.35, 1.1)
        } else {
            let k = 1 + f * 4;
            (bend(&[0, k, k + 1, k + 2, k + 3]), 0.5, 3.2)
        };
        ((sum - rest) / range).clamp(0.0, 1.0)
    });
    Some(HandPose { forward, side, curl, weight: 1.0 })
}

/// Smoothing and visibility handling for body results.
pub struct BodySmoother {
    arms: [ArmFilters; 2],
    torso_filters: [OneEuroFilter; 2],
    torso_center: [f32; 2],
    torso_samples: Option<Vec<[f32; 2]>>,
    calibration_start: Option<f32>,
    pose: BodyPose,
    last_seen: Option<f32>,
}

impl Default for BodySmoother {
    fn default() -> Self {
        Self {
            arms: std::array::from_fn(|_| ArmFilters::default()),
            torso_filters: std::array::from_fn(|i| OneEuroFilter::new(TORSO_FILTERS[i].0, TORSO_FILTERS[i].1, 1.0)),
            torso_center: [0.0; 2],
            torso_samples: Some(Vec::new()),
            calibration_start: None,
            pose: BodyPose::default(),
            last_seen: None,
        }
    }
}

/// Follow a joint only when the model is sure about it.
fn joint_weight(confidence: f32) -> f32 {
    let x = ((confidence - 0.55) / 0.3).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl BodySmoother {
    /// Take the torso rotation of the next moments as straight.
    pub fn recalibrate(&mut self) {
        self.torso_samples = Some(Vec::new());
        self.calibration_start = None;
    }

    fn update_torso(&mut self, result: &PoseResult, t: f32) {
        // Labels are the person's own sides: the left shoulder is on the right of the picture.
        let (l, r) = (result.landmarks[11], result.landmarks[12]);
        let width = l[0] - r[0];
        let sure = joint_weight(result.confidence[11].min(result.confidence[12]));
        if sure <= 0.0 || width < 0.06 {
            self.pose.torso.weight = 0.0;
            return;
        }
        let raw = [(result.depth[11] - result.depth[12]).atan2(width), (l[1] - r[1]).atan2(width)];
        if let Some(samples) = &mut self.torso_samples {
            samples.push(raw);
            let start = *self.calibration_start.get_or_insert(t);
            for i in 0..2 {
                self.torso_center[i] = median(samples.iter().map(|s| s[i]).collect()).clamp(-0.5, 0.5);
            }
            if t - start >= CALIBRATION_S && samples.len() >= 5 {
                self.torso_samples = None;
            }
        }
        let [yaw, roll] =
            std::array::from_fn(|i| self.torso_filters[i].filter(raw[i], t) - self.torso_center[i]);
        let yaw = yaw.signum() * (yaw.abs() - TORSO_YAW_DEADZONE).max(0.0);
        self.pose.torso = TorsoPose { yaw: yaw.clamp(-0.9, 0.9), roll: roll.clamp(-0.6, 0.6), weight: sure };
    }

    pub fn update(
        &mut self,
        measured: Option<&PoseResult>,
        hands: &[Option<HandLandmarks>; 2],
        t: f32,
    ) -> BodyPose {
        let Some(result) = measured else {
            if self.last_seen.is_none_or(|seen| t - seen > HOLD_S) {
                self.pose.found = false;
                self.pose.torso.weight = 0.0;
                for arm in [&mut self.pose.left, &mut self.pose.right] {
                    arm.upper_weight = 0.0;
                    arm.lower_weight = 0.0;
                    arm.hand.weight = 0.0;
                }
            }
            return self.pose;
        };
        self.last_seen = Some(t);
        self.pose.found = true;
        self.update_torso(result, t);
        for (side, arm) in [&mut self.pose.left, &mut self.pose.right].into_iter().enumerate() {
            let filters = &mut self.arms[side];
            let [shoulder, elbow, mut wrist] = [11, 13, 15].map(|j| joint_weight(result.confidence[j + side]));
            if let Some(hand) = hands[side].as_ref().and_then(measure_hand) {
                wrist = 1.0;
                if filters.hand_seen.is_none() {
                    for f in filters.forward.iter_mut().chain(&mut filters.side).chain(&mut filters.curl) {
                        f.reset();
                    }
                }
                filters.hand_seen = Some(t);
                arm.hand = HandPose {
                    forward: smooth(&mut filters.forward, hand.forward, t),
                    side: smooth(&mut filters.side, hand.side, t),
                    curl: smooth(&mut filters.curl, hand.curl, t),
                    weight: 1.0,
                };
            } else if filters.hand_seen.is_some_and(|seen| t - seen > HAND_HOLD_S) {
                filters.hand_seen = None;
                arm.hand.weight = 0.0;
            }
            // At a desk the elbow is usually below the picture. A visible hand is enough to
            // trust the arm the model reconstructs from it.
            arm.upper_weight = wrist.max(shoulder.min(elbow));
            arm.lower_weight = wrist;
            let p = [11, 13, 15].map(|j| result.world[j + side]);
            if arm.lower_weight > 0.0 {
                let (own, other) = (result.landmarks[11 + side][0], result.landmarks[12 - side][0]);
                let half = (own - other) * 0.5;
                if half.abs() > 0.03 {
                    let raw = (result.landmarks[15 + side][0] - (own + other) * 0.5) / half;
                    [arm.outward] = smooth(&mut filters.outward, [raw.clamp(-1.5, 3.0)], t);
                }
            } else {
                filters.outward[0].reset();
            }
            // A hidden limb keeps its last direction while it fades to the idle pose.
            for (out, filter, dir, weight) in [
                (&mut arm.upper, &mut filters.upper, sub(p[1], p[0]), arm.upper_weight),
                (&mut arm.lower, &mut filters.lower, sub(p[2], p[1]), arm.lower_weight),
            ] {
                match unit(dir) {
                    Some(dir) if weight > 0.0 => *out = smooth(filter, dir, t),
                    _ => filter.iter_mut().for_each(OneEuroFilter::reset),
                }
            }
        }
        self.pose
    }
}

/// Body stage: camera frame in, upper-body pose out.
pub struct BodyStage {
    tracker: BodyTracker,
    hands: HandTracker,
    seen_hands: [Option<HandLandmarks>; 2],
    seen_pose: Option<PoseResult>,
    smoother: BodySmoother,
}

impl BodyStage {
    pub fn load(env: &Environment, dir: &Path) -> Result<Self> {
        Ok(Self {
            tracker: BodyTracker::load(env, dir)?,
            hands: HandTracker::load(env, dir)?,
            seen_hands: [None; 2],
            seen_pose: None,
            smoother: BodySmoother::default(),
        })
    }

    pub fn recalibrate(&mut self) {
        self.smoother.recalibrate();
    }

    pub fn process(&mut self, frame: &Frame, timestamp_ms: u64) -> Result<BodyPose> {
        // Hands only need to know roughly where the arms are, so they use the previous pose and
        // run next to the body model instead of after it.
        let previous = self.seen_pose.take();
        let (tracker, hands) = (&mut self.tracker, &mut self.hands);
        let (pose, seen_hands) = std::thread::scope(|s| {
            let hands = s.spawn(|| hands.track(frame, previous.as_ref()));
            (tracker.track(frame), hands.join())
        });
        self.seen_pose = pose?;
        self.seen_hands = seen_hands.map_err(|_| anyhow::anyhow!("hand tracking crashed"))??;
        if self.seen_pose.is_none() {
            self.seen_hands = [None; 2];
        }
        Ok(self.smoother.update(self.seen_pose.as_ref(), &self.seen_hands, timestamp_ms as f32 / 1000.0))
    }

    /// Raw joints of the last frame, for diagnostics.
    pub fn joints(&self) -> (Option<&PoseResult>, &[Option<HandLandmarks>; 2]) {
        (self.seen_pose.as_ref(), &self.seen_hands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FPS: f32 = 30.0;

    fn head(yaw: f32) -> HeadPose {
        HeadPose { yaw, pitch: -0.2, roll: 0.0 }
    }

    const PLACE: Placement = Placement { x: 0.45, y: 0.3, zoom: -1.2 };

    fn sample(yaw: f32, placement: Placement, blendshapes: &[f32; blendshape::COUNT]) -> FaceSample<'_> {
        FaceSample { head: Some(head(yaw)), eyes: EyeGaze::default(), placement, blendshapes }
    }

    #[test]
    fn placement_is_relative_to_the_resting_place() {
        let mut s = FaceSmoother::default();
        let bs = [0.0; blendshape::COUNT];
        for i in 0..90 {
            let p = s.update(Some(sample(0.0, PLACE, &bs)), i as f32 / FPS).placement;
            assert!(p.x.abs() < 1e-3 && p.y.abs() < 1e-3 && p.zoom.abs() < 1e-3, "{i}: {p:?}");
        }
        let moved = Placement { x: 0.6, y: 0.25, zoom: -1.0 };
        let mut p = Placement::default();
        for i in 90..105 {
            p = s.update(Some(sample(0.0, moved, &bs)), i as f32 / FPS).placement;
        }
        assert!((p.x - 0.15).abs() < 0.01 && (p.y + 0.05).abs() < 0.01 && (p.zoom - 0.2).abs() < 0.02, "{p:?}");
    }

    #[test]
    fn torso_follows_shoulders_from_the_calibrated_pose() {
        let mut s = BodySmoother::default();
        let mut pose = PoseResult { landmarks: [[0.0; 2]; 33], depth: [0.0; 33], confidence: [0.95; 33], world: [[0.0; 3]; 33] };
        pose.landmarks[11] = [0.7, 0.42];
        pose.landmarks[12] = [0.3, 0.40];
        let mut torso = TorsoPose::default();
        for i in 0..60 {
            torso = s.update(Some(&pose), &[None; 2], i as f32 / FPS).torso;
        }
        assert!(torso.roll.abs() < 1e-3 && torso.weight > 0.9);
        // The left shoulder drops and moves away from the camera.
        pose.landmarks[11][1] = 0.52;
        pose.depth[11] = 0.2;
        for i in 60..120 {
            torso = s.update(Some(&pose), &[None; 2], i as f32 / FPS).torso;
        }
        assert!(torso.roll > 0.2 && torso.yaw > 0.25, "{torso:?}");
    }

    /// Feed a constant pose for `frames` frames starting at frame `start`.
    fn feed(s: &mut FaceSmoother, yaw: f32, start: usize, frames: usize) -> FaceMotion {
        let bs = [0.1; blendshape::COUNT];
        let mut out = None;
        for i in start..start + frames {
            out = Some(s.update(Some(sample(yaw, PLACE, &bs)), i as f32 / FPS));
        }
        out.expect("at least one frame")
    }

    #[test]
    fn resting_pose_becomes_neutral() {
        let mut s = FaceSmoother::default();
        let m = feed(&mut s, 0.1, 0, 120);
        assert!(!m.calibrating);
        assert!(m.head.yaw.abs() < 0.01 && m.head.pitch.abs() < 0.01, "{:?}", m.head);
        assert!(m.blendshapes.iter().all(|v| *v < 0.01));
    }

    #[test]
    fn recalibrating_twice_keeps_the_center() {
        let mut s = FaceSmoother::default();
        feed(&mut s, 0.0, 0, 120);
        for round in 1..3 {
            s.recalibrate();
            let m = feed(&mut s, 0.6, round * 120, 120);
            assert!(m.head.yaw.abs() < 0.01, "round {round}: {}", m.head.yaw);
        }
    }

    #[test]
    fn turn_is_followed_within_three_frames() {
        let mut s = FaceSmoother::default();
        feed(&mut s, 0.0, 0, 120);
        let m = feed(&mut s, 0.5, 120, 3);
        assert!(m.head.yaw > 0.4, "lagging: {}", m.head.yaw);
    }

    #[test]
    fn lost_face_is_held_then_released() {
        let mut s = FaceSmoother::default();
        feed(&mut s, 0.0, 0, 120);
        feed(&mut s, 0.5, 120, 30);
        let mut at = |frame: usize| s.update(None, frame as f32 / FPS).head.yaw;
        assert!((150..159).map(&mut at).all(|yaw| yaw > 0.45));
        let mut last = 1.0;
        for frame in 159..210 {
            let yaw = at(frame);
            assert!(yaw <= last + 1e-6);
            last = yaw;
        }
        assert!(last.abs() < 1e-3, "{last}");
    }

    #[test]
    fn hidden_joints_do_not_move_arms() {
        let mut s = BodySmoother::default();
        let mut pose = PoseResult {
            landmarks: [[0.0; 2]; 33],
            depth: [0.0; 33],
            confidence: [0.95; 33],
            world: [[0.0; 3]; 33],
        };
        pose.world[13] = [0.3, 0.0, 0.0];
        pose.world[15] = [0.3, 0.2, 0.0];
        pose.confidence[14] = 0.0;
        pose.confidence[16] = 0.0;
        let b = s.update(Some(&pose), &[None; 2], 0.0);
        assert!(b.left.upper_weight > 0.99);
        assert_eq!((b.left.upper, b.left.lower), ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        assert_eq!(b.right.upper_weight, 0.0);
        assert_eq!(b.right.lower_weight, 0.0);
        // The elbow is below the picture but the hand is visible.
        pose.confidence[16] = 0.95;
        assert!(s.update(Some(&pose), &[None; 2], 0.1).right.upper_weight > 0.99);
    }

    /// Flat hand, fingers up; `bend` turns every finger joint toward the camera.
    fn hand(bend: f32) -> HandLandmarks {
        let mut p = [[0.0; 3]; 21];
        for f in 0..5 {
            let x = f as f32 * 0.02 - 0.04;
            let (mut y, mut z, mut a) = (-0.1, 0.0, 0.0f32);
            for j in 0..4 {
                p[1 + f * 4 + j] = [x, y, z];
                a += bend;
                y -= 0.03 * a.cos();
                z -= 0.03 * a.sin();
            }
        }
        p
    }

    #[test]
    fn fingers_curl_and_palm_faces_the_same_way() {
        let (open, fist) = (measure_hand(&hand(0.0)).unwrap(), measure_hand(&hand(1.2)).unwrap());
        assert!(open.curl[1..].iter().all(|c| *c < 0.05), "{open:?}");
        assert!(fist.curl[1..].iter().all(|c| *c > 0.9), "{fist:?}");
        assert!(open.forward[1] > 0.99 && open.side[0] < -0.99);
        assert_eq!(open.forward, fist.forward);
    }
}
