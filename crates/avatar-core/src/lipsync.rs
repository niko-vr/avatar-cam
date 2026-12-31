//! Microphone-driven lip sync: voice activity, loudness and a coarse vowel estimate.

use crate::motion::VoiceState;

const VOWEL_COUNT: usize = 5;

/// Formant targets (F1, F2) in Hz for `a, i, u, e, o`.
const VOWEL_FORMANTS: [[f32; 2]; VOWEL_COUNT] = [
    [800.0, 1200.0],  // a
    [300.0, 2300.0],  // i
    [350.0, 800.0],   // u
    [500.0, 1800.0],  // e
    [500.0, 1000.0],  // o
];

/// Rolling microphone analysis that turns PCM samples into a `VoiceState`.
#[derive(Clone, Debug)]
pub struct LipSync {
    sample_rate: u32,
    window: Vec<f32>,
    window_len: usize,
    noise_floor: f32,
    level: f32,
    vowel: [f32; VOWEL_COUNT],
    speaking: bool,
    silence_frames: u32,
}

impl LipSync {
    pub fn new(sample_rate: u32) -> Self {
        let window_len = ((sample_rate as f32) * 0.032).max(64.0) as usize;
        Self {
            sample_rate: sample_rate.max(8000),
            window: Vec::with_capacity(window_len),
            window_len,
            noise_floor: 0.002,
            level: 0.0,
            vowel: [0.0; VOWEL_COUNT],
            speaking: false,
            silence_frames: 0,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Feed mono PCM samples in `[-1, 1]`. Returns the updated state.
    pub fn push_samples(&mut self, samples: &[f32]) -> VoiceState {
        for &s in samples {
            if !s.is_finite() {
                continue;
            }
            if self.window.len() == self.window_len {
                self.window.remove(0);
            }
            self.window.push(s);
        }
        self.analyze();
        self.state()
    }

    pub fn state(&self) -> VoiceState {
        VoiceState {
            rms: self.level,
            level: self.level,
            vowel: self.vowel,
            speaking: self.speaking,
        }
    }

    fn analyze(&mut self) {
        if self.window.len() < self.window_len / 2 {
            return;
        }
        let n = self.window.len() as f32;
        let rms = (self.window.iter().map(|s| s * s).sum::<f32>() / n).sqrt();
        // Adaptive noise floor: slow rise, fast fall.
        if rms < self.noise_floor {
            self.noise_floor += (rms - self.noise_floor) * 0.05;
        } else {
            self.noise_floor += (rms - self.noise_floor) * 0.0005;
        }
        self.noise_floor = self.noise_floor.clamp(0.0005, 0.05);

        let gate = (self.noise_floor * 2.5).max(0.004);
        let raw = ((rms - gate) / (0.25 - gate).max(0.01)).clamp(0.0, 1.0);
        // Smooth the level so the mouth does not chatter.
        self.level += (raw - self.level) * 0.45;

        if self.level > 0.06 {
            self.speaking = true;
            self.silence_frames = 0;
        } else {
            self.silence_frames += 1;
            if self.silence_frames > 6 {
                self.speaking = false;
            }
        }

        if self.speaking {
            let energies = self.formant_energies();
            let total: f32 = energies.iter().sum::<f32>().max(1e-9);
            for i in 0..VOWEL_COUNT {
                let target = energies[i] / total;
                self.vowel[i] += (target - self.vowel[i]) * 0.35;
            }
        } else {
            for v in self.vowel.iter_mut() {
                *v *= 0.8;
            }
        }
    }

    /// Score each vowel by how well the window's energy matches its formant pair.
    fn formant_energies(&self) -> [f32; VOWEL_COUNT] {
        let mut out = [0.0f32; VOWEL_COUNT];
        let mut total = 0.0f32;
        for (vi, formants) in VOWEL_FORMANTS.iter().enumerate() {
            let e1 = goertzel_power(&self.window, self.sample_rate, formants[0]);
            let e2 = goertzel_power(&self.window, self.sample_rate, formants[1]);
            // Geometric mean rewards matching both formants.
            let score = (e1 * e2).sqrt();
            out[vi] = score;
            total += score;
        }
        if total > 0.0 {
            for v in out.iter_mut() {
                *v /= total;
            }
        }
        out
    }
}

/// Power of a single frequency bin using the Goertzel algorithm.
fn goertzel_power(samples: &[f32], sample_rate: u32, freq: f32) -> f32 {
    let n = samples.len() as f32;
    let omega = 2.0 * std::f32::consts::PI * freq / sample_rate as f32;
    let coeff = 2.0 * omega.cos();
    let (mut s0, mut s1, mut s2) = (0.0f32, 0.0f32, 0.0f32);
    for &x in samples {
        s0 = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n * n).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f32, sr: u32, n: usize, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sr as f32).sin())
            .collect()
    }

    #[test]
    fn silence_stays_quiet() {
        let mut ls = LipSync::new(16000);
        let mut st = ls.state();
        for _ in 0..20 {
            st = ls.push_samples(&vec![0.0; 512]);
        }
        assert!(!st.speaking);
        assert!(st.level < 0.05);
    }

    #[test]
    fn loud_tone_triggers_speaking() {
        let mut ls = LipSync::new(16000);
        let mut st = ls.state();
        for _ in 0..10 {
            st = ls.push_samples(&tone(800.0, 16000, 512, 0.4));
        }
        assert!(st.speaking, "loud tone should speak, level={}", st.level);
        assert!(st.level > 0.3, "level={}", st.level);
    }

    #[test]
    fn vowel_estimate_prefers_matching_formants() {
        let mut ls = LipSync::new(16000);
        // "a" has strong energy near 800 Hz and 1200 Hz.
        let mut samples = tone(800.0, 16000, 512, 0.3);
        let second = tone(1200.0, 16000, 512, 0.3);
        for (a, b) in samples.iter_mut().zip(second) {
            *a += b;
        }
        let mut st = ls.state();
        for _ in 0..10 {
            st = ls.push_samples(&samples);
        }
        let best = st
            .vowel
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(best, 0, "expected 'a', got {:?}", st.vowel);
    }
}
