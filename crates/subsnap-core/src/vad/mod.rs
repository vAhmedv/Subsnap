//! Voice-activity detection: streaming contract + spectral engine.
//!
//! A [`VadEngine`] consumes [`AudioFrame`]s *as they stream in*. Nothing is
//! buffered to disk and the whole waveform is never retained — raw samples
//! are reduced to compact per-frame features immediately.
//!
//! [`spectral::SpectralVad`] is the concrete engine: a pure-Rust spectral
//! VAD (512-point Hann FFT per frame; speech-band energy/ratio, spectral
//! flatness, zero-crossing rate) whose adaptive finalization lives in
//! [`segments`]. Because its noise floor needs temporal context,
//! `process_frame` returns no scores yet and `finish()` delivers the full
//! continuous `[0.0, 1.0]` score series; [`run_vad`] drives a whole
//! [`AudioStream`](crate::audio::AudioStream) through it in one pass and
//! returns the [`VadOutput`] (scores + mask + segments).
//!
//! [`SpeechSegment`]: crate::types::SpeechSegment

use serde::{Deserialize, Serialize};

use crate::audio::{AudioFrame, AudioStream};
use crate::error::{Result, SubsnapError};

pub mod segments;
pub mod spectral;

pub use segments::VadOutput;
pub use spectral::{extract_features, FrameFeatures, SpectralVad};

/// Tuning for voice-activity detection and probability post-processing.
///
/// The defaults describe a conservative, speech-oriented setup; concrete
/// engines may additionally interpret fields their algorithm needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
    /// Sample rate the engine expects, in Hz (16 000 by default).
    pub sample_rate_hz: u32,
    /// Frame duration in milliseconds; one probability is produced per
    /// frame of this size (20 ms by default).
    pub frame_duration_ms: u32,
    /// Speech probability at or above which a frame counts as speech.
    pub threshold: f32,
    /// Speech bursts shorter than this are discarded as clicks/noise.
    pub min_speech_duration_ms: u32,
    /// Silences shorter than this between speech bursts are bridged.
    pub min_silence_duration_ms: u32,
    /// Padding added to both ends of a detected speech segment.
    pub speech_pad_ms: u32,
}

impl VadConfig {
    /// Creates the default configuration.
    pub fn standard() -> Self {
        Self {
            sample_rate_hz: 16_000,
            frame_duration_ms: 20,
            threshold: 0.5,
            min_speech_duration_ms: 100,
            min_silence_duration_ms: 300,
            speech_pad_ms: 50,
        }
    }

    /// Checks that the configuration is usable.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] for a zero sample rate or
    /// frame duration, or a threshold outside `[0.0, 1.0]` (including `NaN`).
    pub fn validate(&self) -> Result<()> {
        let invalid = |reason: String| SubsnapError::InvalidArgument { reason };
        if self.sample_rate_hz == 0 {
            return Err(invalid("VAD sample rate must be non-zero".to_string()));
        }
        if self.frame_duration_ms == 0 {
            return Err(invalid("VAD frame duration must be non-zero".to_string()));
        }
        if !self.threshold.is_finite() || !(0.0..=1.0).contains(&self.threshold) {
            return Err(invalid(format!(
                "VAD threshold {} is outside the valid range [0.0, 1.0]",
                self.threshold
            )));
        }
        Ok(())
    }
}

impl Default for VadConfig {
    fn default() -> Self {
        Self::standard()
    }
}

/// A streaming voice-activity detector.
///
/// Contract:
///
/// * Frames are consumed one at a time via
///   [`process_frame`](VadEngine::process_frame); the engine must not ask
///   the caller to buffer the stream.
/// * Each call returns zero or more speech probabilities in `[0.0, 1.0]`.
///   Probability `i` of the concatenated output corresponds to the `i`-th
///   `frame_duration_ms` slice of the media timeline, starting at the
///   first frame's `start_time`. Emitting exactly one probability per
///   input frame is the expected common case.
/// * [`finish`](VadEngine::finish) flushes any trailing probabilities held
///   back for look-ahead and must be called once at end-of-stream. Engines
///   whose scores need whole-stream context (e.g. an adaptive noise floor)
///   may return nothing from `process_frame` and deliver the entire score
///   series from `finish()`; the concatenation contract still holds.
pub trait VadEngine: Send {
    /// The configuration this engine runs with.
    fn config(&self) -> &VadConfig;

    /// Consumes one audio frame and returns any speech probabilities that
    /// became available.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::Vad`] if the frame cannot be processed
    /// (for example its sample rate differs from the configuration).
    fn process_frame(&mut self, frame: &AudioFrame) -> Result<Vec<f32>>;

    /// Flushes probabilities still buffered inside the engine.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::Vad`] if the final flush fails.
    fn finish(&mut self) -> Result<Vec<f32>>;

    /// Convenience driver: consumes an entire frame iterator through
    /// [`process_frame`](VadEngine::process_frame) and appends
    /// [`finish`](VadEngine::finish), collecting every probability.
    ///
    /// The iterator is typically fed by an
    /// [`AudioStream`](crate::audio::AudioStream); note that collecting
    /// the full vector is the *caller's* choice — frame-by-frame callers
    /// avoid retaining even this.
    ///
    /// # Errors
    ///
    /// Propagates the first frame error or VAD error encountered.
    fn process_stream(
        &mut self,
        frames: impl Iterator<Item = Result<AudioFrame>>,
    ) -> Result<Vec<f32>> {
        let mut probabilities = Vec::new();
        for frame in frames {
            probabilities.extend(self.process_frame(&frame?)?);
        }
        probabilities.extend(self.finish()?);
        Ok(probabilities)
    }
}

/// Drives one whole [`AudioStream`] through a [`SpectralVad`] in a single
/// streaming pass and returns the finalized [`VadOutput`].
///
/// Frames are consumed one at a time and reduced to features immediately;
/// only the compact feature series (4 × `f32` per frame) is retained.
///
/// # Errors
///
/// Propagates the first stream or VAD error encountered.
pub fn run_vad<S: AudioStream>(stream: &mut S, engine: &mut SpectralVad) -> Result<VadOutput> {
    while let Some(frame) = stream.next_frame()? {
        engine.process_frame(&frame)?;
    }
    engine.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TimeMs;

    /// Minimal mock engine: one constant probability per input frame.
    struct ConstantEngine {
        config: VadConfig,
        value: f32,
    }

    impl VadEngine for ConstantEngine {
        fn config(&self) -> &VadConfig {
            &self.config
        }

        fn process_frame(&mut self, frame: &AudioFrame) -> Result<Vec<f32>> {
            if frame.is_empty() {
                return Ok(Vec::new());
            }
            Ok(vec![self.value])
        }

        fn finish(&mut self) -> Result<Vec<f32>> {
            Ok(Vec::new())
        }
    }

    fn frame(start_ms: i64, samples: usize) -> AudioFrame {
        AudioFrame {
            start_time: TimeMs::new(start_ms),
            sample_rate_hz: 16_000,
            samples: vec![0.1; samples],
        }
    }

    #[test]
    fn standard_config_defaults_and_validation() {
        let config = VadConfig::standard();
        assert_eq!(config.sample_rate_hz, 16_000);
        assert_eq!(config.threshold, 0.5);
        assert!(config.validate().is_ok());
        assert_eq!(VadConfig::default(), config);

        let bad_threshold = VadConfig {
            threshold: 1.5,
            ..VadConfig::standard()
        };
        assert!(bad_threshold.validate().is_err());
        let nan_threshold = VadConfig {
            threshold: f32::NAN,
            ..VadConfig::standard()
        };
        assert!(nan_threshold.validate().is_err());
    }

    #[test]
    fn process_stream_collects_one_probability_per_frame() {
        let mut engine = ConstantEngine {
            config: VadConfig::standard(),
            value: 0.9,
        };
        let frames = vec![Ok(frame(0, 320)), Ok(frame(20, 320)), Ok(frame(40, 320))];
        let probabilities = engine.process_stream(frames.into_iter()).unwrap();
        assert_eq!(probabilities, vec![0.9, 0.9, 0.9]);
    }
}
