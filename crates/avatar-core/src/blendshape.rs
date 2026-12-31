//! The 52 ARKit-compatible blendshape channels produced by MediaPipe Face Landmarker.

pub const COUNT: usize = 52;

/// MediaPipe Face Landmarker blendshape category names, in model output order.
pub const NAMES: [&str; COUNT] = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
];

pub const NEUTRAL: usize = 0;
pub const BROW_DOWN_LEFT: usize = 1;
pub const BROW_DOWN_RIGHT: usize = 2;
pub const BROW_INNER_UP: usize = 3;
pub const BROW_OUTER_UP_LEFT: usize = 4;
pub const BROW_OUTER_UP_RIGHT: usize = 5;
pub const CHEEK_PUFF: usize = 6;
pub const CHEEK_SQUINT_LEFT: usize = 7;
pub const CHEEK_SQUINT_RIGHT: usize = 8;
pub const EYE_BLINK_LEFT: usize = 9;
pub const EYE_BLINK_RIGHT: usize = 10;
pub const EYE_LOOK_DOWN_LEFT: usize = 11;
pub const EYE_LOOK_DOWN_RIGHT: usize = 12;
pub const EYE_LOOK_IN_LEFT: usize = 13;
pub const EYE_LOOK_IN_RIGHT: usize = 14;
pub const EYE_LOOK_OUT_LEFT: usize = 15;
pub const EYE_LOOK_OUT_RIGHT: usize = 16;
pub const EYE_LOOK_UP_LEFT: usize = 17;
pub const EYE_LOOK_UP_RIGHT: usize = 18;
pub const EYE_SQUINT_LEFT: usize = 19;
pub const EYE_SQUINT_RIGHT: usize = 20;
pub const EYE_WIDE_LEFT: usize = 21;
pub const EYE_WIDE_RIGHT: usize = 22;
pub const JAW_FORWARD: usize = 23;
pub const JAW_LEFT: usize = 24;
pub const JAW_OPEN: usize = 25;
pub const JAW_RIGHT: usize = 26;
pub const MOUTH_CLOSE: usize = 27;
pub const MOUTH_DIMPLE_LEFT: usize = 28;
pub const MOUTH_DIMPLE_RIGHT: usize = 29;
pub const MOUTH_FROWN_LEFT: usize = 30;
pub const MOUTH_FROWN_RIGHT: usize = 31;
pub const MOUTH_FUNNEL: usize = 32;
pub const MOUTH_LEFT: usize = 33;
pub const MOUTH_LOWER_DOWN_LEFT: usize = 34;
pub const MOUTH_LOWER_DOWN_RIGHT: usize = 35;
pub const MOUTH_PRESS_LEFT: usize = 36;
pub const MOUTH_PRESS_RIGHT: usize = 37;
pub const MOUTH_PUCKER: usize = 38;
pub const MOUTH_RIGHT: usize = 39;
pub const MOUTH_ROLL_LOWER: usize = 40;
pub const MOUTH_ROLL_UPPER: usize = 41;
pub const MOUTH_SHRUG_LOWER: usize = 42;
pub const MOUTH_SHRUG_UPPER: usize = 43;
pub const MOUTH_SMILE_LEFT: usize = 44;
pub const MOUTH_SMILE_RIGHT: usize = 45;
pub const MOUTH_STRETCH_LEFT: usize = 46;
pub const MOUTH_STRETCH_RIGHT: usize = 47;
pub const MOUTH_UPPER_UP_LEFT: usize = 48;
pub const MOUTH_UPPER_UP_RIGHT: usize = 49;
pub const NOSE_SNEER_LEFT: usize = 50;
pub const NOSE_SNEER_RIGHT: usize = 51;

/// Look up a channel index by its MediaPipe name.
pub fn index_of(name: &str) -> Option<usize> {
    NAMES.iter().position(|n| *n == name)
}

/// Clamp every channel to `[0, 1]`.
pub fn clamp_all(values: &mut [f32; COUNT]) {
    for v in values.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
        *v = v.clamp(0.0, 1.0);
    }
}
