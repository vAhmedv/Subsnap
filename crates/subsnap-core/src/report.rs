//! Machine-readable outcome reporting.
//!
//! Every run produces a [`SyncReport`] (single file) or a [`BatchReport`]
//! (folder mode). Reports serialize to stable JSON for automation:
//!
//! ```json
//! {
//!   "status": "success",
//!   "input_video": "movie.mkv",
//!   "input_subtitle": "movie.srt",
//!   "output_subtitle": "movie.srt.synced.srt",
//!   "mode": "auto",
//!   "model": { "kind": "constant", "offset_ms": -2000 },
//!   "confidence": 0.93,
//!   "dry_run": false,
//!   "message": null,
//!   "stats": { "dialogue_events": 120, "matched_events": 118,
//!              "unmatched_events": 2, "speech_segments": 121 }
//! }
//! ```
//!
//! Field presence is stable: optional fields serialize as `null` rather
//! than being omitted, so consumers never have to probe for keys.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::align::{AlignMode, AlignStats};
use crate::error::Result;
use crate::types::{ConfidenceScore, SyncModel};

/// Outcome of a single-file synchronization attempt.
///
/// The variants map onto CLI exit codes as follows (documented here so the
/// core and the CLI cannot drift apart):
///
/// * `Success`, `DryRun` → exit `0`
/// * `Failed`, `NotImplemented` → exit `1`
/// * `SkippedLowConfidence` → exit `2` (fail-closed, no output written)
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncStatus {
    /// Alignment succeeded and output was written.
    Success,
    /// Alignment ran to completion without writing anything (`--dry-run`).
    DryRun,
    /// Confidence was below the minimum threshold; nothing was written.
    SkippedLowConfidence,
    /// The pipeline is not implemented yet.
    NotImplemented,
    /// The run failed with an error.
    #[default]
    #[serde(other)]
    Failed,
}

impl SyncStatus {
    /// Process exit code this status maps to (see enum documentation).
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Success | Self::DryRun => 0,
            Self::SkippedLowConfidence => 2,
            Self::NotImplemented | Self::Failed => 1,
        }
    }

    /// Stable snake-case name, identical to the JSON representation.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::DryRun => "dry_run",
            Self::SkippedLowConfidence => "skipped_low_confidence",
            Self::NotImplemented => "not_implemented",
            Self::Failed => "failed",
        }
    }
}

impl std::fmt::Display for SyncStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Report for one input pair (this skeleton phase: mostly `None` fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyncReport {
    /// How the run ended.
    pub status: SyncStatus,
    /// Video/media input path, if one was involved.
    pub input_video: Option<PathBuf>,
    /// Subtitle input path.
    pub input_subtitle: Option<PathBuf>,
    /// Subtitle output path, if one was (or would be) written.
    pub output_subtitle: Option<PathBuf>,
    /// Alignment model family that was requested/used, if any.
    pub mode: Option<AlignMode>,
    /// Synchronization model that was fitted, if alignment ran.
    pub model: Option<SyncModel>,
    /// Confidence of the fit, if alignment ran.
    pub confidence: Option<ConfidenceScore>,
    /// Whether the run was a `--dry-run`.
    pub dry_run: bool,
    /// Human-readable explanation, especially for non-success statuses.
    pub message: Option<String>,
    /// Match counters, if alignment ran.
    pub stats: Option<AlignStats>,
}

impl SyncReport {
    /// Creates a blank report with the given status.
    pub fn new(status: SyncStatus) -> Self {
        Self {
            status,
            input_video: None,
            input_subtitle: None,
            output_subtitle: None,
            mode: None,
            model: None,
            confidence: None,
            dry_run: false,
            message: None,
            stats: None,
        }
    }

    /// Creates a report for the not-yet-implemented pipeline: the run is
    /// a controlled no-op.
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            message: Some(message.into()),
            ..Self::new(SyncStatus::NotImplemented)
        }
    }

    /// Process exit code for this report (see [`SyncStatus::exit_code`]).
    pub const fn exit_code(&self) -> u8 {
        self.status.exit_code()
    }

    /// Serializes the report as pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::SubsnapError::Json`] if serialization fails
    /// (not expected for this type, but never panics).
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

impl Default for SyncReport {
    fn default() -> Self {
        Self::new(SyncStatus::default())
    }
}

/// Aggregated reports for a batch (folder) run, with pre-computed counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchReport {
    /// Per-file reports, deterministically sorted by input subtitle path.
    pub items: Vec<SyncReport>,
    /// Total number of processed pairs (`items.len()`).
    pub total: usize,
    /// Files that succeeded (including completed dry runs).
    pub succeeded: usize,
    /// Files skipped because of low confidence (fail-closed).
    pub skipped_low_confidence: usize,
    /// Files that failed with an error.
    pub failed: usize,
    /// Files not attempted because a feature is not implemented yet.
    pub not_implemented: usize,
    /// Subtitles that matched no video (left untouched).
    pub unmatched_subtitles: Vec<PathBuf>,
    /// Subtitles matching multiple videos at equal priority (left untouched).
    pub ambiguous_subtitles: Vec<PathBuf>,
}

impl BatchReport {
    /// Builds a batch report from per-file reports, computing all counts.
    /// Diagnostic subtitle lists start empty; fill them via
    /// [`BatchReport::with_diagnostics`].
    pub fn from_reports(reports: Vec<SyncReport>) -> Self {
        let mut succeeded = 0;
        let mut skipped_low_confidence = 0;
        let mut failed = 0;
        let mut not_implemented = 0;
        for report in &reports {
            match report.status {
                SyncStatus::Success | SyncStatus::DryRun => succeeded += 1,
                SyncStatus::SkippedLowConfidence => skipped_low_confidence += 1,
                SyncStatus::Failed => failed += 1,
                SyncStatus::NotImplemented => not_implemented += 1,
            }
        }
        let total = reports.len();
        Self {
            items: reports,
            total,
            succeeded,
            skipped_low_confidence,
            failed,
            not_implemented,
            unmatched_subtitles: Vec::new(),
            ambiguous_subtitles: Vec::new(),
        }
    }

    /// Attaches the pairing diagnostics (unmatched/ambiguous subtitles).
    pub fn with_diagnostics(
        mut self,
        unmatched_subtitles: Vec<PathBuf>,
        ambiguous_subtitles: Vec<PathBuf>,
    ) -> Self {
        self.unmatched_subtitles = unmatched_subtitles;
        self.ambiguous_subtitles = ambiguous_subtitles;
        self
    }

    /// Serializes the batch report as pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::SubsnapError::Json`] if serialization fails.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TimeMs;

    fn sample_report() -> SyncReport {
        SyncReport {
            status: SyncStatus::Success,
            input_video: Some(PathBuf::from("movie.mkv")),
            input_subtitle: Some(PathBuf::from("movie.srt")),
            output_subtitle: Some(PathBuf::from("movie.srt.synced.srt")),
            mode: Some(AlignMode::Auto),
            model: Some(SyncModel::constant(-2_000)),
            confidence: Some(ConfidenceScore::clamped(0.93)),
            dry_run: false,
            message: None,
            stats: Some(AlignStats {
                dialogue_events: 120,
                matched_events: 118,
                unmatched_events: 2,
                speech_segments: 121,
            }),
        }
    }

    #[test]
    fn sync_report_json_serialization() {
        let report = sample_report();
        let json = report.to_json().unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();

        assert_eq!(value["status"], "success");
        assert_eq!(value["input_video"], "movie.mkv");
        assert_eq!(value["input_subtitle"], "movie.srt");
        assert_eq!(value["output_subtitle"], "movie.srt.synced.srt");
        assert_eq!(value["mode"], "auto");
        assert_eq!(value["model"]["kind"], "constant");
        assert_eq!(value["model"]["offset_ms"], -2_000);
        assert_eq!(value["confidence"], 0.93);
        assert_eq!(value["dry_run"], false);
        assert!(
            value["message"].is_null(),
            "optional fields serialize as null"
        );
        assert_eq!(value["stats"]["matched_events"], 118);

        // The JSON also round-trips back into the typed report.
        let parsed: SyncReport = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, report);
    }

    #[test]
    fn not_implemented_report_shape() {
        let report = SyncReport::not_implemented("later phase");
        assert_eq!(report.status, SyncStatus::NotImplemented);
        assert_eq!(report.exit_code(), 1);
        let value: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
        assert_eq!(value["status"], "not_implemented");
        assert_eq!(value["message"], "later phase");
        assert!(value["model"].is_null());
    }

    #[test]
    fn linear_model_json_shape() {
        let mut report = sample_report();
        report.model = Some(SyncModel::linear(25.0 / 23.976, 0));
        let value: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
        assert_eq!(value["model"]["kind"], "linear");
        assert_eq!(value["model"]["offset_ms"], 0);
        let scale = value["model"]["scale"].as_f64().unwrap();
        assert!((scale - 25.0 / 23.976).abs() < 1e-9);
    }

    #[test]
    fn status_exit_codes() {
        assert_eq!(SyncStatus::Success.exit_code(), 0);
        assert_eq!(SyncStatus::DryRun.exit_code(), 0);
        assert_eq!(SyncStatus::Failed.exit_code(), 1);
        assert_eq!(SyncStatus::NotImplemented.exit_code(), 1);
        assert_eq!(SyncStatus::SkippedLowConfidence.exit_code(), 2);
        assert_eq!(SyncStatus::Success.to_string(), "success");
        assert_eq!(TimeMs::ZERO.as_millis(), 0);
    }

    #[test]
    fn batch_report_counts() {
        let ok = sample_report();
        let mut dry = sample_report();
        dry.status = SyncStatus::DryRun;
        let mut skipped = sample_report();
        skipped.status = SyncStatus::SkippedLowConfidence;
        let failed = SyncReport::new(SyncStatus::Failed);
        let stub = SyncReport::not_implemented("later");

        let batch = BatchReport::from_reports(vec![ok, dry, skipped, failed, stub])
            .with_diagnostics(
                vec![PathBuf::from("orphan.ass")],
                vec![PathBuf::from("ambiguous.ass")],
            );
        assert_eq!(batch.total, 5);
        assert_eq!(batch.succeeded, 2, "success + completed dry run");
        assert_eq!(batch.skipped_low_confidence, 1);
        assert_eq!(batch.failed, 1);
        assert_eq!(batch.not_implemented, 1);
        assert_eq!(batch.unmatched_subtitles, vec![PathBuf::from("orphan.ass")]);

        let value: serde_json::Value = serde_json::from_str(&batch.to_json().unwrap()).unwrap();
        assert_eq!(value["total"], 5);
        assert_eq!(value["succeeded"], 2);
        assert_eq!(value["skipped_low_confidence"], 1);
        assert_eq!(value["items"].as_array().unwrap().len(), 5);
        assert_eq!(value["unmatched_subtitles"][0], "orphan.ass");
        assert_eq!(value["ambiguous_subtitles"][0], "ambiguous.ass");
    }
}
