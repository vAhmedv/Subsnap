//! Central error type for `subsnap-core`.
//!
//! Every fallible core operation returns [`Result<T>`]. Variants are kept
//! explicit (rather than a single stringly-typed error) so the CLI layer can
//! map failures to the documented exit codes: `1` for runtime / IO / argument
//! errors and `2` exclusively for the fail-closed low-confidence skip.

use std::path::PathBuf;

/// Convenience alias used throughout the core crates.
pub type Result<T> = std::result::Result<T, SubsnapError>;

/// Errors that can occur while probing, parsing, aligning, or reporting.
#[derive(Debug, thiserror::Error)]
pub enum SubsnapError {
    /// An underlying operating-system I/O failure (read, write, spawn, pipe).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A byte sequence that had to be valid UTF-8 was not.
    #[error("invalid UTF-8: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),

    /// Serialization (or deserialization) of a report failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// The caller supplied an argument or configuration value that is
    /// outside its valid range (for example a probability above `1.0`).
    #[error("invalid argument: {reason}")]
    InvalidArgument {
        /// Human-readable explanation of what was rejected and why.
        reason: String,
    },

    /// An input file exists but its contents are not acceptable input.
    #[error("invalid input {path}: {reason}")]
    InvalidInput {
        /// Path of the offending input file.
        path: PathBuf,
        /// Human-readable explanation of the problem.
        reason: String,
    },

    /// The subtitle file extension / container is not `.srt`, `.ass`, or `.ssa`.
    #[error("unsupported subtitle format (extension): {extension:?}")]
    UnsupportedSubtitleFormat {
        /// The unrecognized extension (without a dot), if any.
        extension: String,
    },

    /// A subtitle file could not be parsed into events with byte spans.
    #[error("subtitle parse error ({format}): {reason}")]
    Parse {
        /// Subtitle format that was being parsed, in lower case.
        format: String,
        /// Human-readable explanation of the parse failure.
        reason: String,
    },

    /// `ffprobe` could not be run, or its output could not be interpreted.
    #[error("audio probe error: {reason}")]
    AudioProbe {
        /// Human-readable explanation of the probe failure.
        reason: String,
    },

    /// `ffmpeg` failed while streaming PCM samples.
    #[error("audio decode error: {reason}")]
    AudioDecode {
        /// Human-readable explanation of the decode failure.
        reason: String,
    },

    /// No audio track satisfied the requested [`crate::audio::TrackSelector`].
    ///
    /// [`crate::audio::TrackSelector`]: crate::audio::TrackSelector
    #[error("audio track not found: {selector}")]
    TrackNotFound {
        /// Display rendering of the selector that matched nothing.
        selector: String,
    },

    /// The voice-activity detector failed while processing audio frames.
    #[error("voice activity detection error: {reason}")]
    Vad {
        /// Human-readable explanation of the VAD failure.
        reason: String,
    },

    /// The alignment step could not produce a usable synchronization model.
    #[error("alignment error: {reason}")]
    Alignment {
        /// Human-readable explanation of the alignment failure.
        reason: String,
    },

    /// The computed confidence is below the caller's minimum threshold.
    ///
    /// This is the fail-closed outcome: the CLI maps it to exit code `2`
    /// and writes no output subtitle.
    #[error("confidence {score:.3} is below minimum threshold {threshold:.3}")]
    LowConfidence {
        /// Confidence score that was computed.
        score: f32,
        /// Minimum confidence that was required.
        threshold: f32,
    },

    /// A feature that is part of the planned pipeline is not implemented yet.
    ///
    /// The CLI uses this to fail in a controlled, documented way instead
    /// of silently pretending to have aligned while pipeline phases are
    /// still pending.
    #[error("not implemented (phase {phase}): {feature}")]
    NotImplemented {
        /// Development phase in which the feature is planned.
        phase: String,
        /// Name of the missing feature.
        feature: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_confidence_message_shows_score_and_threshold() {
        let err = SubsnapError::LowConfidence {
            score: 0.42,
            threshold: 0.7,
        };
        let rendered = err.to_string();
        assert!(rendered.contains("0.420"), "{rendered}");
        assert!(rendered.contains("0.700"), "{rendered}");
    }

    #[test]
    fn not_implemented_message_names_phase_and_feature() {
        let err = SubsnapError::NotImplemented {
            phase: "later".to_string(),
            feature: "alignment pipeline".to_string(),
        };
        let rendered = err.to_string();
        assert!(rendered.contains("phase later"), "{rendered}");
        assert!(rendered.contains("alignment pipeline"), "{rendered}");
    }
}
