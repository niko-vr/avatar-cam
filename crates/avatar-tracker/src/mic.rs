//! Microphone capture and lip-sync analysis (via cpal / WASAPI).

use anyhow::{Context, Result, anyhow};
use avatar_core::LipSync;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use std::sync::{Arc, Mutex};

/// Names of available input devices.
pub fn list_microphones() -> Vec<String> {
    let host = cpal::default_host();
    let mut names = Vec::new();
    if let Ok(devices) = host.input_devices() {
        for d in devices {
            if let Ok(name) = d.name() {
                names.push(name);
            }
        }
    }
    names
}

/// A running microphone stream feeding a shared `LipSync`.
pub struct MicCapture {
    _stream: Stream,
    lip_sync: Arc<Mutex<LipSync>>,
    name: String,
}

impl MicCapture {
    /// Open the default microphone, or the one whose name contains `preferred`.
    pub fn open(preferred: Option<&str>) -> Result<Self> {
        let host = cpal::default_host();
        let device = if let Some(want) = preferred {
            host.input_devices()
                .ok()
                .and_then(|mut it| {
                    it.find(|d| d.name().map(|n| n.contains(want)).unwrap_or(false))
                })
                .or_else(|| host.default_input_device())
        } else {
            host.default_input_device()
        }
        .ok_or_else(|| anyhow!("no microphone found"))?;

        let name = device.name().unwrap_or_else(|_| "microphone".into());
        let supported = device
            .default_input_config()
            .context("query default input config")?;
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let format = supported.sample_format();
        let config: StreamConfig = supported.into();

        let lip_sync = Arc::new(Mutex::new(LipSync::new(sample_rate)));
        let ls = lip_sync.clone();

        let err_fn = |e| log::warn!("microphone stream error: {e}");
        let stream = match format {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _| {
                    let mono = downmix_f32(data, channels);
                    if let Ok(mut ls) = ls.lock() {
                        ls.push_samples(&mono);
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    let mono: Vec<f32> = data
                        .iter()
                        .map(|s| *s as f32 / 32768.0)
                        .collect();
                    let mono = downmix_f32(&mono, channels);
                    if let Ok(mut ls) = ls.lock() {
                        ls.push_samples(&mono);
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    let mono: Vec<f32> = data
                        .iter()
                        .map(|s| (*s as f32 - 32768.0) / 32768.0)
                        .collect();
                    let mono = downmix_f32(&mono, channels);
                    if let Ok(mut ls) = ls.lock() {
                        ls.push_samples(&mono);
                    }
                },
                err_fn,
                None,
            ),
            other => return Err(anyhow!("unsupported microphone sample format: {other:?}")),
        }
        .context("build microphone stream")?;

        stream.play().context("start microphone stream")?;
        Ok(Self {
            _stream: stream,
            lip_sync,
            name,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Current voice state snapshot.
    pub fn voice_state(&self) -> avatar_core::VoiceState {
        self.lip_sync
            .lock()
            .map(|ls| ls.state())
            .unwrap_or_default()
    }
}

fn downmix_f32(data: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return data.to_vec();
    }
    data.chunks(channels)
        .map(|c| c.iter().sum::<f32>() / channels as f32)
        .collect()
}
