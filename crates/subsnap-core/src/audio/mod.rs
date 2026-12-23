//! Streaming audio: smart track probing and low-RAM `ffmpeg` PCM reading.
//!
//! Invariant (see `ARCHITECTURE.md`): audio is never extracted to a
//! temporary `.wav` file and never loaded whole into memory. [`probe`]
//! reads `ffprobe` metadata and selects the right audio track;
//! [`ffmpeg::FfmpegAudioStream`] runs `ffmpeg` with its PCM output piped to
//! stdout, resampled to the [`AudioConfig`] (16 kHz mono by default), and
//! yields fixed-size [`AudioFrame`]s that downstream VAD consumes
//! incrementally and immediately reduces to an activity vector.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Result, SubsnapError};
use crate::types::{AudioTrackInfo, TimeMs};

pub mod ffmpeg;
pub mod probe;

pub use ffmpeg::{ffmpeg_command_args, FfmpegAudioStream, PcmFrameReader};
pub use probe::{
    canonical_language_code, is_commentary_track, language_codes_match, parse_ffprobe_json,
    probe_audio_tracks, probe_command_args, select_audio_track,
};

/// Sample representation on the `ffmpeg` stdout pipe.
///
/// The stream implementation decodes the wire format into the normalized
/// `f32` samples carried by [`AudioFrame`]; `I16` is little-endian signed
/// 16-bit PCM (`s16le`), the unambiguous default for a raw pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PcmFormat {
    /// Signed 16-bit little-endian PCM (`s16le`).
    I16,
    /// 32-bit float PCM (`f32le`).
    F32,
}

/// Configuration of the PCM stream requested from `ffmpeg`.
///
/// Defaults to 16 kHz mono, 20 ms frames — ample for voice activity
/// detection while keeping per-frame work tiny.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioConfig {
    /// Sample rate in Hz after resampling. Must be non-zero; 16 000 by default.
    pub sample_rate_hz: u32,
    /// Channel count after downmix. Must be at least 1; 1 (mono) by default.
    pub channels: u16,
    /// Wire format of the PCM pipe.
    pub format: PcmFormat,
    /// Duration of one [`AudioFrame`] in milliseconds. Must be non-zero.
    pub frame_duration_ms: u32,
}

impl AudioConfig {
    /// Default sample rate: 16 kHz, the usual VAD operating point.
    pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 16_000;
    /// Default frame duration: 20 ms (320 samples at 16 kHz).
    pub const DEFAULT_FRAME_DURATION_MS: u32 = 20;

    /// Creates the standard configuration: 16 kHz mono `i16`, 20 ms frames.
    pub fn standard() -> Self {
        Self {
            sample_rate_hz: Self::DEFAULT_SAMPLE_RATE_HZ,
            channels: 1,
            format: PcmFormat::I16,
            frame_duration_ms: Self::DEFAULT_FRAME_DURATION_MS,
        }
    }

    /// Checks that the configuration is runnable.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] when the sample rate or
    /// frame duration is zero, or the channel count is zero.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate_hz == 0 {
            return Err(SubsnapError::InvalidArgument {
                reason: "audio sample rate must be non-zero".to_string(),
            });
        }
        if self.channels == 0 {
            return Err(SubsnapError::InvalidArgument {
                reason: "audio channel count must be non-zero".to_string(),
            });
        }
        if self.frame_duration_ms == 0 {
            return Err(SubsnapError::InvalidArgument {
                reason: "audio frame duration must be non-zero".to_string(),
            });
        }
        Ok(())
    }

    /// Expected number of samples per full frame at this configuration
    /// (`sample_rate_hz * frame_duration_ms / 1000`, rounded).
    pub fn samples_per_frame(&self) -> usize {
        let samples = u64::from(self.sample_rate_hz) * u64::from(self.frame_duration_ms);
        ((samples + 500) / 1_000) as usize
    }
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self::standard()
    }
}

/// One fixed-size chunk of decoded audio.
///
/// `samples` are mono, normalized to `[-1.0, 1.0]`, at `sample_rate_hz`.
/// `start_time` is the timestamp of the first sample on the media timeline;
/// the final frame of a stream may be short.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioFrame {
    /// Timeline timestamp of the first sample in this frame.
    pub start_time: TimeMs,
    /// Sample rate of `samples` in Hz.
    pub sample_rate_hz: u32,
    /// Normalized mono samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

impl AudioFrame {
    /// Number of samples in this frame.
    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    /// Whether this frame contains no samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Frame duration derived from its sample count, in whole milliseconds
    /// (rounded to nearest). Zero for an empty frame or a zero sample rate.
    pub fn duration(&self) -> TimeMs {
        if self.sample_rate_hz == 0 {
            return TimeMs::ZERO;
        }
        // Round to nearest millisecond without floating point.
        let numerator = self.samples.len() as u64 * 1_000;
        let rate = u64::from(self.sample_rate_hz);
        TimeMs(((numerator + rate / 2) / rate) as i64)
    }
}

/// How the CLI asks for one audio track out of a multi-track container.
///
/// Priority when several selectors could apply (e.g. both `--track-index`
/// and `--lang` are given) is defined by the CLI: an explicit index wins,
/// then a language, then the container default. The full selection rules
/// (commentary deprioritization, fail-closed errors) live in
/// [`probe::select_audio_track`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackSelector {
    /// 0-based index *among audio streams* (matches
    /// [`AudioTrackInfo::audio_index`]; user-facing `--track-index`).
    /// Out of range is a hard error, never a silent fallback.
    Index(usize),
    /// ISO language code (`"ja"`/`"jpn"`/…, 639-1/2/B/2/T all accepted),
    /// matched by canonical equivalence against stream language metadata.
    Language(String),
    /// The container-default main track (commentary tracks deprioritized).
    Default,
    /// The first audio stream (`audio_index == 0`).
    FirstAudio,
}

impl TrackSelector {
    /// Whether `track` is a candidate for this selector, before the
    /// commentary-deprioritization preference rules in
    /// [`probe::select_audio_track`].
    pub fn matches(&self, track: &AudioTrackInfo) -> bool {
        match self {
            Self::Index(index) => track.audio_index == *index,
            Self::Language(language) => track.matches_language(language),
            Self::Default => track.is_default,
            Self::FirstAudio => true,
        }
    }

    /// Resolves this selector against the probed tracks.
    ///
    /// Delegates to [`probe::select_audio_track`] (fail-closed rules there).
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::TrackNotFound`] when nothing matches
    /// (including an empty track list); the error summarizes available tracks.
    pub fn select<'a>(&self, tracks: &'a [AudioTrackInfo]) -> Result<&'a AudioTrackInfo> {
        probe::select_audio_track(tracks, self)
    }
}

impl fmt::Display for TrackSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Index(index) => write!(f, "index:{index}"),
            Self::Language(language) => write!(f, "language:{language}"),
            Self::Default => f.write_str("default"),
            Self::FirstAudio => f.write_str("first-audio"),
        }
    }
}

/// A pull-based streaming source of audio frames.
///
/// Implementations own the `ffmpeg` child process (or an equivalent
/// decoder), read its stdout pipe incrementally, and must never require a
/// temporary file or a whole-file buffer. Frames arrive in timeline order
/// with non-decreasing `start_time`s.
///
/// [`AudioFrame::start_time`]: crate::audio::AudioFrame::start_time
pub trait AudioStream: Send {
    /// Configuration this stream decodes to.
    fn config(&self) -> &AudioConfig;

    /// Metadata of the source track being decoded.
    fn track(&self) -> &AudioTrackInfo;

    /// Returns the next frame, or `Ok(None)` at end of stream.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::AudioDecode`] when the decoder process
    /// fails or emits malformed PCM.
    fn next_frame(&mut self) -> Result<Option<AudioFrame>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(audio_index: usize, language: Option<&str>, is_default: bool) -> AudioTrackInfo {
        AudioTrackInfo {
            global_index: audio_index + 3,
            audio_index,
            codec: "aac".to_string(),
            language: language.map(str::to_string),
            title: None,
            channels: 2,
            sample_rate_hz: 48_000,
            duration_ms: None,
            is_default,
            is_commentary: false,
            is_dub: false,
            is_hearing_impaired: false,
            is_visual_impaired: false,
            bitrate_bps: None,
        }
    }

    #[test]
    fn standard_config_is_16khz_mono_20ms() {
        let config = AudioConfig::standard();
        assert_eq!(config.sample_rate_hz, 16_000);
        assert_eq!(config.channels, 1);
        assert_eq!(config.format, PcmFormat::I16);
        assert_eq!(config.frame_duration_ms, 20);
        assert_eq!(config.samples_per_frame(), 320);
        assert!(config.validate().is_ok());
        assert_eq!(AudioConfig::default(), config);
    }

    #[test]
    fn invalid_config_is_rejected() {
        let mut config = AudioConfig::standard();
        config.sample_rate_hz = 0;
        assert!(config.validate().is_err());
        config.sample_rate_hz = 16_000;
        config.frame_duration_ms = 0;
        assert!(config.validate().is_err());
    }

    #[test]
    fn frame_duration_from_sample_count() {
        let frame = AudioFrame {
            start_time: TimeMs::ZERO,
            sample_rate_hz: 16_000,
            samples: vec![0.0; 320],
        };
        assert_eq!(frame.duration(), TimeMs::new(20));
        assert_eq!(frame.sample_count(), 320);
        assert!(!frame.is_empty());
    }

    #[test]
    fn track_selector_resolution() {
        let tracks = vec![
            track(0, Some("eng"), false),
            track(1, Some("jpn"), false),
            track(2, None, true),
        ];
        // Index means audio_index, not the container-wide global_index.
        assert_eq!(
            TrackSelector::Default.select(&tracks).unwrap().audio_index,
            2
        );
        assert_eq!(
            TrackSelector::FirstAudio
                .select(&tracks)
                .unwrap()
                .audio_index,
            0
        );
        assert_eq!(
            TrackSelector::Index(1).select(&tracks).unwrap().audio_index,
            1
        );
        assert_eq!(
            TrackSelector::Language("JPN".to_string())
                .select(&tracks)
                .unwrap()
                .audio_index,
            1
        );
        assert_eq!(
            TrackSelector::Language("ja".to_string())
                .select(&tracks)
                .unwrap()
                .audio_index,
            1,
            "639-1 spelling matches the 639-2 tag"
        );
        assert!(TrackSelector::Index(9).select(&tracks).is_err());
        assert!(TrackSelector::FirstAudio.select(&[]).is_err());
        // Default falls back to the first main track when none is flagged.
        let no_default = vec![track(0, None, false)];
        assert_eq!(
            TrackSelector::Default
                .select(&no_default)
                .unwrap()
                .audio_index,
            0
        );
        assert_eq!(TrackSelector::Index(3).to_string(), "index:3");
    }
}
