//! Maps ARKit blendshapes and microphone voice state to avatar expression weights.

use crate::blendshape as bs;
use crate::motion::VoiceState;

/// Expression weights in a renderer-neutral form.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Expressions {
    /// Mouth shapes `a, i, u, e, o`.
    pub vowels: [f32; 5],
    /// Overall mouth opening in `[0, 1]`.
    pub mouth_open: f32,
    pub blink: f32,
    pub blink_left: f32,
    pub blink_right: f32,
    pub happy: f32,
    pub angry: f32,
    pub sad: f32,
    pub relaxed: f32,
    pub surprised: f32,
}

impl Expressions {
    /// VRM 1.0 preset expression names and weights.
    pub fn vrm1(&self) -> [(&'static str, f32); 14] {
        [
            ("aa", self.vowels[0]),
            ("ih", self.vowels[1]),
            ("ou", self.vowels[2]),
            ("ee", self.vowels[3]),
            ("oh", self.vowels[4]),
            ("blink", self.blink),
            ("blinkLeft", self.blink_left),
            ("blinkRight", self.blink_right),
            ("happy", self.happy),
            ("angry", self.angry),
            ("sad", self.sad),
            ("relaxed", self.relaxed),
            ("surprised", self.surprised),
            ("neutral", 0.0),
        ]
    }

    /// VRM 0.x preset expression names and weights.
    pub fn vrm0(&self) -> [(&'static str, f32); 14] {
        [
            ("a", self.vowels[0]),
            ("i", self.vowels[1]),
            ("u", self.vowels[2]),
            ("e", self.vowels[3]),
            ("o", self.vowels[4]),
            ("blink", self.blink),
            ("blink_l", self.blink_left),
            ("blink_r", self.blink_right),
            ("happy", self.happy),
            ("angry", self.angry),
            ("sad", self.sad),
            ("relaxed", self.relaxed),
            ("surprised", self.surprised),
            ("neutral", 0.0),
        ]
    }
}

fn avg(a: f32, b: f32) -> f32 {
    (a + b) * 0.5
}

/// Quick blinks peak at about 0.45-0.65 in the model output, a lowered gaze at 0.15.
/// Eyes that differ only slightly close together; a clear difference stays a wink.
fn map_blink(left: f32, right: f32) -> (f32, f32) {
    let remap = |v: f32| ((v - 0.15) / 0.35).clamp(0.0, 1.0);
    let wink = (((left - right).abs() - 0.15) / 0.15).clamp(0.0, 1.0);
    let both = avg(left, right);
    (remap(both + (left - both) * wink), remap(both + (right - both) * wink))
}

/// Convert tracked blendshapes and voice state into expression weights.
pub fn map_expressions(blendshapes: &[f32; bs::COUNT], voice: &VoiceState) -> Expressions {
    let b = blendshapes;
    let speaking = voice.speaking && voice.level > 0.02;
    let v = if speaking { voice.level.clamp(0.0, 1.0) } else { 0.0 };
    let jaw = b[bs::JAW_OPEN].clamp(0.0, 1.0);
    let mouth_open = (jaw * 1.3).min(1.0).max(v * 0.85);

    let vowel_w = |i: usize| if speaking { voice.vowel[i].clamp(0.0, 1.0) } else { 0.0 };

    // Without a voice the camera alone shapes the mouth: an open jaw is an "a".
    let silent = if speaking { 0.0 } else { mouth_open };

    let aa = (silent + 0.85 * mouth_open * vowel_w(0) + 0.12 * b[bs::MOUTH_FUNNEL]).clamp(0.0, 1.0);
    let ih = (0.70 * mouth_open * vowel_w(1)
        + 0.30 * b[bs::MOUTH_STRETCH_LEFT]
        + 0.30 * b[bs::MOUTH_STRETCH_RIGHT])
        .clamp(0.0, 1.0);
    let ou = (0.80 * mouth_open * vowel_w(2)
        + 0.55 * b[bs::MOUTH_PUCKER]
        + 0.30 * b[bs::MOUTH_FUNNEL])
        .clamp(0.0, 1.0);
    let ee = (0.70 * mouth_open * vowel_w(3)
        + 0.25 * avg(b[bs::MOUTH_STRETCH_LEFT], b[bs::MOUTH_STRETCH_RIGHT])
        + 0.20 * avg(b[bs::MOUTH_SMILE_LEFT], b[bs::MOUTH_SMILE_RIGHT]))
        .clamp(0.0, 1.0);
    let oh = (0.80 * mouth_open * vowel_w(4) + 0.40 * b[bs::MOUTH_FUNNEL]).clamp(0.0, 1.0);

    let (blink_left, blink_right) = map_blink(b[bs::EYE_BLINK_LEFT], b[bs::EYE_BLINK_RIGHT]);
    let blink = blink_left.max(blink_right);

    let smile = avg(b[bs::MOUTH_SMILE_LEFT], b[bs::MOUTH_SMILE_RIGHT]);
    let squint = avg(b[bs::CHEEK_SQUINT_LEFT], b[bs::CHEEK_SQUINT_RIGHT]);
    let brow_down = avg(b[bs::BROW_DOWN_LEFT], b[bs::BROW_DOWN_RIGHT]);
    let sneer = avg(b[bs::NOSE_SNEER_LEFT], b[bs::NOSE_SNEER_RIGHT]);
    let frown = avg(b[bs::MOUTH_FROWN_LEFT], b[bs::MOUTH_FROWN_RIGHT]);
    let eye_wide = avg(b[bs::EYE_WIDE_LEFT], b[bs::EYE_WIDE_RIGHT]);
    let brow_outer = avg(b[bs::BROW_OUTER_UP_LEFT], b[bs::BROW_OUTER_UP_RIGHT]);
    let eye_squint = avg(b[bs::EYE_SQUINT_LEFT], b[bs::EYE_SQUINT_RIGHT]);

    let happy = (0.75 * smile + 0.35 * squint).clamp(0.0, 1.0);
    let angry = (0.80 * brow_down + 0.25 * sneer).clamp(0.0, 1.0);
    let sad = (0.60 * b[bs::BROW_INNER_UP] + 0.60 * frown).clamp(0.0, 1.0);
    let relaxed = (0.35 * eye_squint + 0.25 * smile).clamp(0.0, 1.0);
    let surprised = (0.80 * eye_wide + 0.35 * brow_outer).clamp(0.0, 1.0);

    Expressions {
        vowels: [aa, ih, ou, ee, oh],
        mouth_open,
        blink,
        blink_left,
        blink_right,
        happy,
        angry,
        sad,
        relaxed,
        surprised,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_face_is_calm() {
        let e = map_expressions(&[0.0; bs::COUNT], &VoiceState::default());
        assert!(e.vowels.iter().all(|v| *v < 0.01));
        assert!(e.blink < 0.01 && e.happy < 0.01 && e.surprised < 0.01);
    }

    #[test]
    fn smile_and_blink_map_to_expressions() {
        let mut b = [0.0; bs::COUNT];
        b[bs::MOUTH_SMILE_LEFT] = 0.8;
        b[bs::MOUTH_SMILE_RIGHT] = 0.8;
        b[bs::EYE_BLINK_LEFT] = 0.9;
        b[bs::EYE_BLINK_RIGHT] = 0.1;
        let e = map_expressions(&b, &VoiceState::default());
        assert!(e.happy > 0.5, "happy={}", e.happy);
        assert!(e.blink > 0.99 && e.blink_left > 0.99);
        assert!(e.blink_right < 0.01);
    }

    #[test]
    fn uneven_blink_closes_both_eyes() {
        let (l, r) = map_blink(0.7, 0.6);
        assert!(l == r && l > 0.9, "{l} {r}");
    }

    #[test]
    fn open_jaw_opens_mouth_without_voice() {
        let mut b = [0.0; bs::COUNT];
        b[bs::JAW_OPEN] = 0.6;
        let e = map_expressions(&b, &VoiceState::default());
        assert!(e.vowels[0] > 0.7 && e.surprised < 0.01, "{e:?}");
    }

    #[test]
    fn voice_opens_mouth_with_vowel() {
        let voice = VoiceState {
            rms: 0.3,
            level: 0.8,
            vowel: [0.8, 0.05, 0.05, 0.05, 0.05],
            speaking: true,
        };
        let e = map_expressions(&[0.0; bs::COUNT], &voice);
        assert!(e.mouth_open > 0.6);
        assert!(e.vowels[0] > 0.4, "aa={}", e.vowels[0]);
        assert!(e.vowels[0] > e.vowels[1]);
    }

    #[test]
    fn vrm_names_cover_both_versions() {
        let e = Expressions::default();
        assert_eq!(e.vrm1()[0].0, "aa");
        assert_eq!(e.vrm0()[0].0, "a");
        assert_eq!(e.vrm1().len(), 14);
    }
}
