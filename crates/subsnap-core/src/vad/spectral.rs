//! Spectral voice-activity detector (pure Rust, via `rustfft`).
//!
//! [`SpectralVad`] consumes 20 ms frames through the streaming
//! [`VadEngine`](super::VadEngine) contract but defers scoring to
//! finalization, because the adaptive noise floor needs temporal context:
//! `process_frame` extracts four compact features per frame and returns no
//! scores yet; `finish()`/`finalize()` runs the pipeline in
//! [`super::segments`] and returns the continuous scores / full output.
//! Raw samples are discarded after feature extraction, so memory stays
//! O(frames) with a tiny constant (4 × `f32` per frame).
//!
//! Per frame (512-point Hann-windowed FFT of the zero-padded frame):
//!
//! 1. speech-band (300–3400 Hz) log-energy,
//! 2. speech-band energy ratio `E_band / E_total`,
//! 3. in-band spectral flatness (geometric/arithmetic mean power),
//! 4. zero-crossing rate.

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::Fft;

use super::segments::{finalize_features, VadOutput};
use super::{VadConfig, VadEngine};
use crate::audio::AudioFrame;
use crate::error::{Result, SubsnapError};

/// FFT size used for feature extraction (zero-padded from one frame).
pub const FFT_SIZE: usize = 512;
/// Lower edge of the speech band, in Hz.
pub const SPEECH_BAND_LOW_HZ: f32 = 300.0;
/// Upper edge of the speech band, in Hz.
pub const SPEECH_BAND_HIGH_HZ: f32 = 3_400.0;

/// Compact spectral features of one frame — all the engine retains.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FrameFeatures {
    /// Speech-band log-energy: `10 * log10(sum of band powers)`.
    pub band_log_energy_db: f32,
    /// Speech-band energy ratio `E(300..3400 Hz) / E(total)`, in `[0, 1]`.
    pub band_ratio: f32,
    /// In-band spectral flatness (Wiener entropy style), in `[0, 1]`:
    /// near 1 for white noise/static, low for tonal speech.
    pub flatness: f32,
    /// Zero-crossing rate of the raw samples, in `[0, 1]`.
    pub zcr: f32,
}

/// Extracts the four spectral features from one frame's samples.
///
/// `scratch` must hold exactly [`FFT_SIZE`] complex values and is reused
/// across calls.
pub fn extract_features(
    samples: &[f32],
    sample_rate_hz: u32,
    fft: &dyn Fft<f32>,
    scratch: &mut [Complex<f32>],
) -> FrameFeatures {
    let frame_len = samples.len().min(FFT_SIZE);
    for (index, slot) in scratch.iter_mut().enumerate() {
        if index < frame_len {
            // Hann window over the available samples; zero-padding beyond.
            let window = if frame_len <= 1 {
                1.0
            } else {
                let phase = 2.0 * std::f32::consts::PI * index as f32 / (frame_len - 1) as f32;
                0.5 - 0.5 * phase.cos()
            };
            *slot = Complex::new(samples[index] * window, 0.0);
        } else {
            *slot = Complex::new(0.0, 0.0);
        }
    }
    fft.process(scratch);

    let bin_hz = sample_rate_hz as f32 / FFT_SIZE as f32;
    let max_bin = (FFT_SIZE / 2).min(scratch.len() / 2);
    let bin_of = |hz: f32| -> usize {
        if bin_hz <= 0.0 {
            return 1;
        }
        (hz / bin_hz).round() as usize
    };
    let band_lo = bin_of(SPEECH_BAND_LOW_HZ).max(1);
    let band_hi = bin_of(SPEECH_BAND_HIGH_HZ).min(max_bin);

    let mut total_energy = 0.0f32;
    let mut band_energy = 0.0f32;
    let mut band_log_sum = 0.0f32;
    let mut band_count = 0usize;
    for (bin, value) in scratch.iter().enumerate().skip(1).take(max_bin) {
        let power = value.norm_sqr();
        total_energy += power;
        if (band_lo..=band_hi).contains(&bin) {
            band_energy += power;
            band_log_sum += (power + 1e-12).ln();
            band_count += 1;
        }
    }

    let band_ratio = if total_energy > 0.0 {
        (band_energy / total_energy).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let flatness = if band_count == 0 || band_energy <= 0.0 {
        1.0
    } else {
        let arithmetic = band_energy / band_count as f32;
        let geometric = (band_log_sum / band_count as f32).exp();
        (geometric / arithmetic).clamp(0.0, 1.0)
    };
    let band_log_energy_db = 10.0 * (band_energy + 1e-12).log10();

    let zcr = if samples.len() < 2 {
        0.0
    } else {
        let mut crossings = 0usize;
        let mut previous_sign = 0.0f32;
        for sample in samples {
            let sign = sample.signum();
            if sign != 0.0 {
                if previous_sign != 0.0 && sign != previous_sign {
                    crossings += 1;
                }
                previous_sign = sign;
            }
        }
        crossings as f32 / (samples.len() - 1) as f32
    };

    FrameFeatures {
        band_log_energy_db,
        band_ratio,
        flatness,
        zcr,
    }
}

/// Streaming spectral VAD engine; see module documentation.
pub struct SpectralVad {
    config: VadConfig,
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex<f32>>,
    features: Vec<FrameFeatures>,
    finalized: Option<VadOutput>,
}

impl std::fmt::Debug for SpectralVad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpectralVad")
            .field("config", &self.config)
            .field("feature_count", &self.features.len())
            .field("finalized", &self.finalized.is_some())
            .finish_non_exhaustive()
    }
}

impl SpectralVad {
    /// Creates an engine for `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] if the config is invalid.
    pub fn new(config: VadConfig) -> Result<Self> {
        config.validate()?;
        let mut planner = rustfft::FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        Ok(Self {
            config,
            fft,
            scratch: vec![Complex::new(0.0, 0.0); FFT_SIZE],
            features: Vec::new(),
            finalized: None,
        })
    }

    /// Creates an engine with [`VadConfig::standard`].
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] if the standard config is invalid.
    pub fn standard() -> Result<Self> {
        Self::new(VadConfig::standard())
    }

    /// Number of frames consumed so far.
    pub fn feature_count(&self) -> usize {
        self.features.len()
    }

    /// Runs adaptive finalization and returns the full [`VadOutput`]
    /// (idempotent: repeated calls return the cached result).
    ///
    /// # Errors
    ///
    /// Currently infallible for validated configs; reserved for engines
    /// that may fail during finalization.
    pub fn finalize(&mut self) -> Result<VadOutput> {
        if self.finalized.is_none() {
            self.finalized = Some(finalize_features(&self.features, &self.config));
        }
        match &self.finalized {
            Some(output) => Ok(output.clone()),
            None => Err(SubsnapError::Vad {
                reason: "VAD finalization produced no output".to_string(),
            }),
        }
    }
}

impl Default for SpectralVad {
    fn default() -> Self {
        // The standard config is valid by construction.
        match Self::standard() {
            Ok(engine) => engine,
            Err(_) => Self {
                config: VadConfig::standard(),
                fft: rustfft::FftPlanner::<f32>::new().plan_fft_forward(FFT_SIZE),
                scratch: vec![Complex::new(0.0, 0.0); FFT_SIZE],
                features: Vec::new(),
                finalized: None,
            },
        }
    }
}

impl VadEngine for SpectralVad {
    fn config(&self) -> &VadConfig {
        &self.config
    }

    /// Extracts features from `frame` and stores them; returns no scores
    /// yet because the adaptive floor needs the whole series (see
    /// [`SpectralVad::finalize`]). Scores are delivered by
    /// [`finish`](VadEngine::finish).
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::Vad`] if the frame's sample rate differs
    /// from the configuration, or if a frame arrives after `finish()`.
    fn process_frame(&mut self, frame: &AudioFrame) -> Result<Vec<f32>> {
        if self.finalized.is_some() {
            return Err(SubsnapError::Vad {
                reason: "received frame after finish(); create a new SpectralVad".to_string(),
            });
        }
        if frame.sample_rate_hz != self.config.sample_rate_hz {
            return Err(SubsnapError::Vad {
                reason: format!(
                    "frame sample rate {} Hz differs from VAD config {} Hz",
                    frame.sample_rate_hz, self.config.sample_rate_hz
                ),
            });
        }
        let features = extract_features(
            &frame.samples,
            frame.sample_rate_hz,
            self.fft.as_ref(),
            &mut self.scratch,
        );
        self.features.push(features);
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<f32>> {
        Ok(self.finalize()?.scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioConfig;
    use crate::types::TimeMs;
    use crate::AudioTrackInfo;

    /// Deterministic tiny PRNG (Numerical Recipes LCG) for synthetic noise.
    struct Lcg(u32);

    impl Lcg {
        fn new(seed: u32) -> Self {
            Self(seed.max(1))
        }

        fn next_unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / 16_777_216.0
        }
    }

    fn render(total_ms: u64, mut sample_at: impl FnMut(f64) -> f32) -> Vec<AudioFrame> {
        let sample_rate = 16_000u64;
        let total_samples = (total_ms * sample_rate / 1_000) as usize;
        let mut frames = Vec::new();
        let mut index = 0usize;
        while index < total_samples {
            let count = (total_samples - index).min(320);
            let mut samples = Vec::with_capacity(count);
            for offset in 0..count {
                let t = (index + offset) as f64 / sample_rate as f64;
                samples.push(sample_at(t).clamp(-1.0, 1.0));
            }
            frames.push(AudioFrame {
                start_time: TimeMs::new((index as i64 * 1_000) / 16_000),
                sample_rate_hz: 16_000,
                samples,
            });
            index += count;
        }
        frames
    }

    fn run_vad(frames: &[AudioFrame]) -> VadOutput {
        let mut vad = SpectralVad::standard().unwrap();
        for frame in frames {
            vad.process_frame(frame).unwrap();
        }
        vad.finalize().unwrap()
    }

    fn assert_boundary(actual_ms: i64, expected_ms: i64) {
        assert!(
            (actual_ms - expected_ms).abs() <= 250,
            "boundary {actual_ms} ms differs from expected {expected_ms} ms by more than 250 ms"
        );
    }

    /// Formant-like speech surrogate: 450 + 1250 + 2300 Hz tones with a
    /// 4 Hz syllable envelope, existing only inside `intervals` (seconds).
    fn speech_like(t: f64, intervals: &[(f64, f64)], noise: f32) -> f32 {
        let mut value = noise;
        for &(start, end) in intervals {
            if (start..end).contains(&t) {
                let fade = ((t - start) / 0.06).min((end - t) / 0.06).clamp(0.0, 1.0);
                let envelope = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 4.0 * t).sin();
                let tones = 0.25 * (2.0 * std::f64::consts::PI * 450.0 * t).sin()
                    + 0.18 * (2.0 * std::f64::consts::PI * 1_250.0 * t).sin()
                    + 0.10 * (2.0 * std::f64::consts::PI * 2_300.0 * t).sin();
                value += (tones * envelope * fade) as f32;
            }
        }
        value
    }

    #[test]
    fn silence_yields_no_segments_and_zero_scores() {
        let frames = render(3_000, |_| 0.0);
        let output = run_vad(&frames);
        assert!(output.segments.is_empty(), "silence: {:?}", output.segments);
        let mean: f32 = output.scores.iter().sum::<f32>() / output.scores.len() as f32;
        assert!(
            mean.abs() < 0.05,
            "mean score {mean} must be ~0 for silence"
        );
        assert!(output.scores.iter().all(|score| *score < 0.1));
    }

    #[test]
    fn sub_bass_hum_is_not_speech() {
        let frames = render(4_000, |t| {
            (2.0 * std::f64::consts::PI * 90.0 * t).sin() as f32 * 0.5
        });
        let output = run_vad(&frames);
        assert!(
            output.segments.is_empty(),
            "90 Hz hum: {:?}",
            output.segments
        );
    }

    #[test]
    fn steady_white_noise_is_rejected() {
        let mut rng = Lcg::new(0x1234_5678);
        let frames = render(6_000, |_| (rng.next_unit() * 2.0 - 1.0) * 0.2);
        let output = run_vad(&frames);
        assert!(
            output.segments.is_empty(),
            "steady white noise must be rejected: {:?}",
            output.segments
        );
    }

    #[test]
    fn speech_bursts_over_noise_are_detected_within_tolerance() {
        let mut rng = Lcg::new(0x2233_4455);
        let intervals = [(2.0, 5.0), (8.0, 11.5)];
        let frames = render(12_000, |t| {
            let noise = (rng.next_unit() * 2.0 - 1.0) * 0.03;
            speech_like(t, &intervals, noise)
        });
        let output = run_vad(&frames);
        assert_eq!(
            output.segments.len(),
            2,
            "expected exactly the two speech bursts: {:?}",
            output.segments
        );
        assert_boundary(output.segments[0].start.as_millis(), 2_000);
        assert_boundary(output.segments[0].end.as_millis(), 5_000);
        assert_boundary(output.segments[1].start.as_millis(), 8_000);
        assert_boundary(output.segments[1].end.as_millis(), 11_500);
        // Mid-burst scores high, pre-speech noise scores low.
        assert!(
            output.scores[175] > 0.5,
            "3.5 s score {}",
            output.scores[175]
        );
        assert!(
            output.scores[25] < 0.3,
            "0.5 s noise score {}",
            output.scores[25]
        );
    }

    #[test]
    fn isolated_click_is_rejected_and_short_pause_is_merged() {
        // 40 ms click at 1.0 s in silence.
        let clicks = [(1.0, 1.04)];
        let frames = render(3_000, |t| speech_like(t, &clicks, 0.0));
        let output = run_vad(&frames);
        assert!(
            output.segments.is_empty(),
            "40 ms click must be rejected: {:?}",
            output.segments
        );

        // Two blocks separated by an 80 ms pause merge into one segment.
        let mut rng = Lcg::new(0x3344_5566);
        let blocks = [(2.0, 3.0), (3.08, 4.0)];
        let frames = render(5_000, |t| {
            let noise = (rng.next_unit() * 2.0 - 1.0) * 0.03;
            speech_like(t, &blocks, noise)
        });
        let output = run_vad(&frames);
        assert_eq!(
            output.segments.len(),
            1,
            "80 ms pause must merge into one segment: {:?}",
            output.segments
        );
        assert_boundary(output.segments[0].start.as_millis(), 2_000);
        assert_boundary(output.segments[0].end.as_millis(), 4_000);
    }

    #[test]
    fn feature_extraction_sanity() {
        let mut planner = rustfft::FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(super::FFT_SIZE);
        let mut scratch = vec![Complex::new(0.0, 0.0); super::FFT_SIZE];

        // Silence: zero band ratio, flatness 1 (no energy), zcr 0.
        let silent = extract_features(&[0.0; 320], 16_000, fft.as_ref(), &mut scratch);
        assert_eq!(silent.band_ratio, 0.0);
        assert_eq!(silent.zcr, 0.0);
        assert!(
            silent.band_log_energy_db < -60.0,
            "{}",
            silent.band_log_energy_db
        );

        // A 1000 Hz tone concentrates energy in the speech band.
        let tone: Vec<f32> = (0..320)
            .map(|i| (2.0 * std::f64::consts::PI * 1_000.0 * i as f64 / 16_000.0).sin() as f32)
            .collect();
        let features = extract_features(&tone, 16_000, fft.as_ref(), &mut scratch);
        assert!(features.band_ratio > 0.8, "ratio {}", features.band_ratio);
        assert!(features.flatness < 0.2, "flatness {}", features.flatness);
        assert!(
            features.band_log_energy_db > silent.band_log_energy_db + 20.0,
            "tone energy {} vs silence {}",
            features.band_log_energy_db,
            silent.band_log_energy_db
        );
    }

    #[test]
    fn sample_rate_mismatch_and_frame_after_finish_are_errors() {
        let mut vad = SpectralVad::standard().unwrap();
        let wrong_rate = AudioFrame {
            start_time: TimeMs::ZERO,
            sample_rate_hz: 48_000,
            samples: vec![0.0; 960],
        };
        assert!(vad.process_frame(&wrong_rate).is_err());

        let frame = AudioFrame {
            start_time: TimeMs::ZERO,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 320],
        };
        assert!(vad.process_frame(&frame).unwrap().is_empty());
        let scores = vad.finish().unwrap();
        assert_eq!(scores.len(), 1);
        assert!(vad.process_frame(&frame).is_err(), "no frames after finish");
    }

    /// Mock stream for `run_vad` tests.
    struct VecStream {
        frames: std::collections::VecDeque<AudioFrame>,
        config: AudioConfig,
        track: AudioTrackInfo,
    }

    impl crate::audio::AudioStream for VecStream {
        fn config(&self) -> &AudioConfig {
            &self.config
        }

        fn track(&self) -> &AudioTrackInfo {
            &self.track
        }

        fn next_frame(&mut self) -> Result<Option<AudioFrame>> {
            Ok(self.frames.pop_front())
        }
    }

    #[test]
    fn run_vad_drives_stream_and_engine() {
        let intervals = [(0.5, 2.0)];
        let frames = render(3_000, |t| speech_like(t, &intervals, 0.0));
        let track = AudioTrackInfo {
            global_index: 1,
            audio_index: 0,
            codec: "pcm_s16le".to_string(),
            language: None,
            title: None,
            channels: 1,
            sample_rate_hz: 16_000,
            duration_ms: None,
            is_default: true,
            is_commentary: false,
            is_dub: false,
            is_hearing_impaired: false,
            is_visual_impaired: false,
            bitrate_bps: None,
        };
        let mut stream = VecStream {
            frames: frames.into(),
            config: AudioConfig::standard(),
            track,
        };
        let mut vad = SpectralVad::standard().unwrap();
        let output = super::super::run_vad(&mut stream, &mut vad).unwrap();
        assert_eq!(output.scores.len(), 150);
        assert_eq!(output.segments.len(), 1);
        assert_boundary(output.segments[0].start.as_millis(), 500);
        assert_boundary(output.segments[0].end.as_millis(), 2_000);
    }
}
