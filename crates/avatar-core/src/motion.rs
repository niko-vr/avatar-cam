//! Versioned motion state shared between tracking, rendering and the virtual camera.

use crate::blendshape;

/// Head rotation in radians. Positive yaw turns the face toward the viewer's right,
/// positive pitch looks up, positive roll tilts the head toward the viewer's right.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeadPose {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

/// Gaze direction in `[-1, 1]`; positive yaw looks toward the viewer's right.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeGaze {
    pub yaw: f32,
    pub pitch: f32,
}

/// Voice activity and vowel estimate used for lip sync.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VoiceState {
    /// Raw RMS amplitude of the microphone signal in `[0, 1]`.
    pub rms: f32,
    /// Noise-gated speaking level in `[0, 1]`.
    pub level: f32,
    /// Vowel weights in the order `a, i, u, e, o`.
    pub vowel: [f32; 5],
    pub speaking: bool,
}

/// One hand. Directions use the same axes as [`ArmPose`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandPose {
    /// From the wrist to the middle knuckle.
    pub forward: [f32; 3],
    /// From the little finger knuckle to the index finger knuckle.
    pub side: [f32; 3],
    /// Thumb, index, middle, ring, little: 0 is straight, 1 is a fist.
    pub curl: [f32; 5],
    /// Zero while the hand is not visible.
    pub weight: f32,
}

/// One arm as seen by the camera: x points right in the picture, y up, z toward the camera.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArmPose {
    /// Direction from the shoulder to the elbow.
    pub upper: [f32; 3],
    /// Direction from the elbow to the wrist.
    pub lower: [f32; 3],
    /// How far the wrist is to its own side: 0 at the middle of the chest, 1 at the shoulder,
    /// negative when the arms cross. Keeps hands apart on avatars with other proportions.
    pub outward: f32,
    /// How far the avatar should follow the elbow and the wrist, `[0, 1]`.
    /// Zero means the joint is hidden and the arm rests in the idle pose.
    pub upper_weight: f32,
    pub lower_weight: f32,
    pub hand: HandPose,
}

/// Where the subject is, relative to the calibrated resting place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Placement {
    /// Shift of the head in the picture in units of the frame width; y points down.
    pub x: f32,
    pub y: f32,
    /// Natural log of the size change; positive means closer to the camera.
    pub zoom: f32,
}

/// Torso rotation in radians, with the same signs as [`HeadPose`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TorsoPose {
    pub yaw: f32,
    pub roll: f32,
    /// Zero while the shoulders are not visible.
    pub weight: f32,
}

/// Upper-body pose of the subject.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyPose {
    pub found: bool,
    pub left: ArmPose,
    pub right: ArmPose,
    pub torso: TorsoPose,
}

/// Complete motion snapshot for one frame.
#[derive(Clone, Debug)]
pub struct MotionState {
    pub head: HeadPose,
    pub placement: Placement,
    pub eyes: EyeGaze,
    pub blendshapes: [f32; blendshape::COUNT],
    pub body: BodyPose,
    pub voice: VoiceState,
    /// True when a face was tracked in the most recent frame.
    pub face_found: bool,
    pub timestamp_ms: u64,
}

impl Default for MotionState {
    fn default() -> Self {
        Self {
            head: HeadPose::default(),
            placement: Placement::default(),
            eyes: EyeGaze::default(),
            blendshapes: [0.0; blendshape::COUNT],
            body: BodyPose::default(),
            voice: VoiceState::default(),
            face_found: false,
            timestamp_ms: 0,
        }
    }
}

/// Time constants for [`MotionState::approach`], in seconds.
const TAU_MOTION: f32 = 0.025;
const TAU_ARM_WEIGHT: f32 = 0.09;
/// The body is heavier than the head.
const TAU_BODY: f32 = 0.05;

fn blend(from: &mut f32, to: f32, k: f32) {
    *from += (to - *from) * k;
}

fn blend_all(from: &mut [f32], to: &[f32], k: f32) {
    for (from, to) in from.iter_mut().zip(to) {
        blend(from, *to, k);
    }
}

impl ArmPose {
    fn approach(&mut self, target: &Self, k: f32, k_weight: f32) {
        // An arm resting in the idle pose has no visible position: start at the target.
        let k_arm = if self.upper_weight < 0.01 { 1.0 } else { k };
        blend_all(&mut self.upper, &target.upper, k_arm);
        blend_all(&mut self.lower, &target.lower, k_arm);
        blend(&mut self.outward, target.outward, k_arm);
        blend(&mut self.upper_weight, target.upper_weight, k_weight);
        blend(&mut self.lower_weight, target.lower_weight, k_weight);
        let k_hand = if self.hand.weight < 0.01 { 1.0 } else { k };
        blend_all(&mut self.hand.forward, &target.hand.forward, k_hand);
        blend_all(&mut self.hand.side, &target.hand.side, k_hand);
        blend_all(&mut self.hand.curl, &target.hand.curl, k_hand);
        blend(&mut self.hand.weight, target.hand.weight, k_weight);
    }
}

impl MotionState {
    /// Move toward a newer tracking result. The camera delivers fewer frames than the
    /// renderer draws, so this fills the gaps with continuous motion.
    pub fn approach(&mut self, target: &Self, dt: f32) {
        let k = 1.0 - (-dt.max(0.0) / TAU_MOTION).exp();
        let k_weight = 1.0 - (-dt.max(0.0) / TAU_ARM_WEIGHT).exp();
        blend(&mut self.head.yaw, target.head.yaw, k);
        blend(&mut self.head.pitch, target.head.pitch, k);
        blend(&mut self.head.roll, target.head.roll, k);
        let k_body = 1.0 - (-dt.max(0.0) / TAU_BODY).exp();
        blend(&mut self.placement.x, target.placement.x, k_body);
        blend(&mut self.placement.y, target.placement.y, k_body);
        blend(&mut self.placement.zoom, target.placement.zoom, k_body);
        blend(&mut self.body.torso.yaw, target.body.torso.yaw, k_body);
        blend(&mut self.body.torso.roll, target.body.torso.roll, k_body);
        blend(&mut self.body.torso.weight, target.body.torso.weight, k_weight);
        blend(&mut self.eyes.yaw, target.eyes.yaw, k);
        blend(&mut self.eyes.pitch, target.eyes.pitch, k);
        for (from, to) in self.blendshapes.iter_mut().zip(target.blendshapes) {
            blend(from, to, k);
        }
        self.body.found = target.body.found;
        self.body.left.approach(&target.body.left, k, k_weight);
        self.body.right.approach(&target.body.right, k, k_weight);
        self.voice = target.voice;
        self.face_found = target.face_found;
        self.timestamp_ms = target.timestamp_ms;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approach_converges_and_eases_arms_in() {
        let mut target = MotionState::default();
        target.head.yaw = 0.5;
        target.body.left.upper = [0.6, -0.8, 0.0];
        target.body.left.upper_weight = 1.0;
        let mut state = MotionState::default();
        state.approach(&target, 1.0 / 60.0);
        assert!(state.head.yaw > 0.15 && state.head.yaw < 0.5);
        assert_eq!(state.body.left.upper, [0.6, -0.8, 0.0]);
        assert!(state.body.left.upper_weight < 0.3);
        for _ in 0..60 {
            state.approach(&target, 1.0 / 60.0);
        }
        assert!((state.head.yaw - 0.5).abs() < 1e-3);
        assert!(state.body.left.upper_weight > 0.98);
    }
}
