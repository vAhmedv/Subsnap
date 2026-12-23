//! `subsnap-core` — contracts for lossless, audio-based subtitle alignment.
//!
//! Phase 1 ships the lossless **subtitle engine** for real. Phase 2 adds
//! the audio/VAD tier; alignment algorithms are still contracts only:
//!
//! * [`subtitle`] — implemented raw-byte SRT/ASS/SSA parsers that record
//!   [`ByteSpan`]s of every timestamp, a sign/effect classifier, and the
//!   surgical patch engine that applies patches back into the original
//!   buffer.
//! * [`audio`] — implemented `ffprobe` smart track selection and an
//!   `ffmpeg`-stdout PCM stream yielding fixed-size [`AudioFrame`]s.
//! * [`vad`] — implemented pure-Rust spectral [`VadEngine`](vad::VadEngine)
//!   producing a continuous per-frame activity score series, a speech mask
//!   and merged [`SpeechSegment`](crate::types::SpeechSegment)s.
//! * [`align`] — fitters producing a [`SyncModel`] + patches + confidence,
//!   with a fail-closed minimum-confidence gate in the caller.
//! * [`report`] — stable, machine-readable JSON outcome reports.
//!
//! Invariants enforced by these contracts (see `ARCHITECTURE.md`):
//!
//! 1. Subtitle output is a byte-span patch of the input, never a
//!    re-serialization.
//! 2. Audio is streamed; no temporary `.wav` and no whole-file buffering.
//! 3. Below the confidence threshold, no output is written (fail-closed).
//! 4. No heavy runtime dependencies — `ffmpeg`/`ffprobe` are assumed.
//!
//! [`ByteSpan`]: crate::types::ByteSpan
//! [`AudioFrame`]: crate::audio::AudioFrame
//! [`SyncModel`]: crate::types::SyncModel

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod align;
pub mod audio;
pub mod batch;
pub mod error;
pub mod pipeline;
pub mod report;
pub mod subtitle;
pub mod types;
pub mod vad;

/// Re-export of the core error type for ergonomic `use subsnap_core::...`.
pub use error::{Result, SubsnapError};

/// Re-exports of the most widely used value types.
pub use types::{
    AudioTrackInfo, ByteSpan, ConfidenceScore, DialogueEvent, SpeechSegment, SyncModel, TimeMs,
};
