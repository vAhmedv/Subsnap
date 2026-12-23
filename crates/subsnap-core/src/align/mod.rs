//! Alignment: FFT cross-correlation against the VAD activity series.
//!
//! Pipeline of this module:
//!
//! 1. [`raster`] — dialogue events ([`EventKind::Dialogue`] only) become a
//!    continuous activity vector on the VAD frame grid, optionally scaled
//!    by an FPS hypothesis.
//! 2. [`correlation`] — zero-mean FFT cross-correlation (audio spectrum
//!    computed once, reused per hypothesis) with parabolic sub-frame peak
//!    interpolation.
//! 3. [`engine`] — [`CorrelationAligner`] fits `Constant` / `LinearFps` /
//!    `Auto` (standard FPS ratios with anti-overfitting gates);
//!    `PiecewiseSplit` is Phase 4.
//! 4. [`confidence`] — calibrated fusion of peak prominence, peak
//!    separation, excess overlap and a minimum-evidence gate.
//!
//! Fail-closed rule: if the confidence of the result is below the caller's
//! minimum, the caller writes no output and exits with code `2`. The
//! aligner itself only reports numbers (and patches for movable events).
//!
//! [`DialogueEvent`]: crate::types::DialogueEvent
//! [`SpeechSegment`]: crate::types::SpeechSegment

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::subtitle::SubtitlePatch;
use crate::types::{ConfidenceScore, DialogueEvent, SpeechSegment, SyncModel};

pub mod confidence;
pub mod correlation;
pub mod engine;
pub mod raster;
pub mod split;

pub use confidence::compute_confidence;
pub use correlation::{next_power_of_two, CorrelationCurve, PreparedAudio};
pub use engine::{AlignConfig, CorrelationAligner, STANDARD_FPS_SCALES};
pub use raster::{rasterize_events, rasterize_segments};

/// Which synchronization model family the aligner should fit.
///
/// The CLI `--mode` values map onto these variants: `auto` → `Auto`,
/// `offset` → `Constant`, `fps` → `LinearFps`, `split` → `PiecewiseSplit`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignMode {
    /// Choose the simplest adequate model automatically (a constant offset
    /// when it fits well, otherwise a standard FPS ratio that clearly wins).
    #[default]
    Auto,
    /// A single constant offset for the whole file.
    Constant,
    /// A linear mapping, typically an fps-ratio scale with zero offset.
    LinearFps,
    /// Independent affine pieces, e.g. before/after a split point.
    /// Not implemented yet (Phase 4).
    PiecewiseSplit,
}

impl std::fmt::Display for AlignMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Auto => "auto",
            Self::Constant => "offset",
            Self::LinearFps => "fps",
            Self::PiecewiseSplit => "split",
        };
        f.write_str(name)
    }
}

/// Counters describing how well events matched speech during alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignStats {
    /// Total alignable dialogue events considered.
    pub dialogue_events: usize,
    /// Dialogue events matched to a speech segment.
    pub matched_events: usize,
    /// Dialogue events with no plausible matching speech segment.
    pub unmatched_events: usize,
    /// Detected speech segments considered.
    pub speech_segments: usize,
}

impl AlignStats {
    /// Fraction of dialogue events that matched, or `1.0` when there are
    /// no dialogue events at all (vacuously matched).
    pub fn match_ratio(&self) -> f64 {
        if self.dialogue_events == 0 {
            1.0
        } else {
            self.matched_events as f64 / self.dialogue_events as f64
        }
    }
}

/// The outcome of one alignment attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignResult {
    /// The synchronization model that was fitted.
    pub model: SyncModel,
    /// How trustworthy the fit is, in `[0.0, 1.0]` (calibrated; see
    /// [`confidence`]).
    pub confidence: ConfidenceScore,
    /// Byte-span patches implied by `model` for every movable event
    /// (dialogue + signs/effects), ready to apply to the original buffer.
    /// Empty when `model` is the identity.
    pub patches: Vec<SubtitlePatch>,
    /// Match counters for reporting/diagnostics.
    pub stats: AlignStats,
}

impl AlignResult {
    /// Whether this result may be written to disk under `threshold`
    /// (the fail-closed gate).
    pub fn is_usable(&self, threshold: ConfidenceScore) -> bool {
        self.confidence.is_at_least(threshold)
    }
}

/// Fits synchronization models from dialogue timings and speech activity.
///
/// Implementations must be deterministic for identical inputs and must
/// only ever use events with `kind == Dialogue` for *fitting* (see
/// [`EventKind::is_alignable`](crate::subtitle::EventKind::is_alignable)):
/// signs and effects are timed to the picture, not to speech — although
/// emitted patches may (and should) carry them along with the model.
pub trait Aligner: Send + Sync {
    /// The mode this aligner prefers when the caller passes
    /// [`AlignMode::Auto`].
    fn preferred_mode(&self) -> AlignMode;

    /// Runs one alignment attempt from detected speech *segments*.
    ///
    /// `events` may contain preserved-only kinds; an implementation must
    /// ignore those for fitting. `mode` selects the model family;
    /// `min_confidence` is advisory context — the authoritative
    /// fail-closed check compares the returned confidence against the
    /// same threshold in the caller via [`AlignResult::is_usable`].
    /// Implementations with richer activity signals (continuous VAD
    /// scores) expose a dedicated entry point alongside this trait.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::SubsnapError::Alignment`] when no model can
    /// be fitted at all (for example no dialogue events or no speech).
    fn align(
        &self,
        events: &[DialogueEvent],
        speech: &[SpeechSegment],
        mode: AlignMode,
        min_confidence: ConfidenceScore,
    ) -> Result<AlignResult>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle::EventKind;
    use crate::types::{ByteSpan, TimeMs};

    #[test]
    fn align_mode_display_uses_cli_names() {
        assert_eq!(AlignMode::Auto.to_string(), "auto");
        assert_eq!(AlignMode::Constant.to_string(), "offset");
        assert_eq!(AlignMode::LinearFps.to_string(), "fps");
        assert_eq!(AlignMode::PiecewiseSplit.to_string(), "split");
        assert_eq!(AlignMode::default(), AlignMode::Auto);
    }

    #[test]
    fn align_stats_match_ratio() {
        let stats = AlignStats {
            dialogue_events: 10,
            matched_events: 8,
            unmatched_events: 2,
            speech_segments: 9,
        };
        assert!((stats.match_ratio() - 0.8).abs() < f64::EPSILON);
        let empty = AlignStats {
            dialogue_events: 0,
            matched_events: 0,
            unmatched_events: 0,
            speech_segments: 0,
        };
        assert_eq!(empty.match_ratio(), 1.0);
    }

    #[test]
    fn align_result_usability_gate() {
        let event = DialogueEvent {
            index: 0,
            kind: EventKind::Dialogue,
            start: TimeMs::ZERO,
            end: TimeMs::ONE_SECOND,
            start_span: ByteSpan::new(0, 12),
            end_span: ByteSpan::new(17, 29),
            text: "hi".to_string(),
        };
        let result = AlignResult {
            model: SyncModel::identity(),
            confidence: ConfidenceScore::clamped(0.4),
            patches: Vec::new(),
            stats: AlignStats {
                dialogue_events: 1,
                matched_events: 1,
                unmatched_events: 0,
                speech_segments: 1,
            },
        };
        assert!(event.is_speech());
        assert!(result.is_usable(ConfidenceScore::clamped(0.3)));
        assert!(!result.is_usable(ConfidenceScore::clamped(0.7)));
    }
}
