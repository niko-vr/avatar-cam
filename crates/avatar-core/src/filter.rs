//! Adaptive smoothing filters for tracking signals.

use std::f32::consts::PI;

/// One Euro filter: low jitter at rest, low lag during fast motion.
#[derive(Clone, Debug)]
pub struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    raw_prev: f32,
    dx_prev: f32,
    t_prev: f32,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            raw_prev: 0.0,
            dx_prev: 0.0,
            t_prev: 0.0,
        }
    }

    /// Filter a new sample taken at time `t` in seconds.
    pub fn filter(&mut self, x: f32, t: f32) -> f32 {
        if !x.is_finite() {
            return self.x_prev.unwrap_or(0.0);
        }
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.raw_prev = x;
            self.t_prev = t;
            return x;
        };
        let dt = (t - self.t_prev).max(1e-4);
        // Speed of the raw signal: measured against the filtered value it would never settle.
        let dx = (x - self.raw_prev) / dt;
        let a_d = alpha(self.d_cutoff, dt);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = alpha(cutoff, dt);
        let x_hat = a * x + (1.0 - a) * prev;
        self.x_prev = Some(x_hat);
        self.raw_prev = x;
        self.dx_prev = dx_hat;
        self.t_prev = t;
        x_hat
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
        self.t_prev = 0.0;
    }
}

fn alpha(cutoff: f32, dt: f32) -> f32 {
    let tau = 1.0 / (2.0 * PI * cutoff.max(1e-3));
    1.0 / (1.0 + tau / dt)
}

/// Fixed-rate exponential smoothing with a configurable time constant.
#[derive(Clone, Debug)]
pub struct SmoothValue {
    value: f32,
    tau: f32,
    initialized: bool,
}

impl SmoothValue {
    pub fn new(tau: f32) -> Self {
        Self {
            value: 0.0,
            tau,
            initialized: false,
        }
    }

    pub fn update(&mut self, target: f32, dt: f32) -> f32 {
        if !self.initialized {
            self.value = target;
            self.initialized = true;
            return self.value;
        }
        let k = 1.0 - (-dt.max(0.0) / self.tau.max(1e-4)).exp();
        self.value += (target - self.value) * k;
        self.value
    }

    pub fn value(&self) -> f32 {
        self.value
    }

    pub fn reset(&mut self) {
        self.initialized = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_euro_passes_first_sample_and_smooths_noise() {
        let mut f = OneEuroFilter::new(1.0, 0.0, 1.0);
        assert_eq!(f.filter(0.5, 0.0), 0.5);
        let mut last = 0.5;
        for i in 1..60 {
            last = f.filter(if i % 2 == 0 { 0.52 } else { 0.48 }, i as f32 / 30.0);
        }
        assert!((last - 0.5).abs() < 0.02, "noise should be smoothed, got {last}");
    }

    #[test]
    fn one_euro_follows_fast_steps_quickly() {
        let mut f = OneEuroFilter::new(1.0, 5.0, 1.0);
        f.filter(0.0, 0.0);
        let mut last = 0.0;
        for i in 1..10 {
            last = f.filter(1.0, i as f32 / 30.0);
        }
        assert!(last > 0.85, "fast motion should track, got {last}");
    }

    #[test]
    fn smooth_value_converges() {
        let mut s = SmoothValue::new(0.05);
        assert_eq!(s.update(1.0, 0.016), 1.0);
        s.reset();
        s.update(0.0, 0.016);
        let mut v = 0.0;
        for _ in 0..60 {
            v = s.update(1.0, 0.016);
        }
        assert!(v > 0.95, "got {v}");
    }
}
