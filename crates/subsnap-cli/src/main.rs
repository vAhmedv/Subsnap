//! `subsnap` binary entry point (single-file pipeline).
//!
//! Exit-code contract (also documented in `ARCHITECTURE.md`):
//!
//! * `0` — success (or a clean `--dry-run`),
//! * `1` — runtime / IO / argument error (including `clap` parse errors;
//!   in batch mode also any per-file failure or zero matched pairs),
//! * `2` — skipped because the confidence score was too low (fail-closed:
//!   no output file and no `.bak` is written; batch mode also exits `2`
//!   when everything ran but some items were low-confidence/unmatched).
//!
//! `--help` / `--version` exit `0`, as is conventional.

mod batch;
mod cli;
mod output;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use subsnap_core::error::SubsnapError;
use subsnap_core::pipeline::{run_single_file_sync, PipelineOutcome, PipelineRequest};
use subsnap_core::report::{SyncReport, SyncStatus};
use subsnap_core::subtitle::EventKind;
use subsnap_core::types::{ConfidenceScore, SyncModel};
use tracing::Level;

use cli::Cli;

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(error) => {
            // clap normally exits with code 2 on parse errors; that code is
            // reserved here for low-confidence skips, so re-map to 1.
            // Help/version output goes to stdout and keeps exit code 0.
            let _ = error.print();
            return if error.use_stderr() {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            };
        }
    };

    init_tracing(cli.log_level());

    if let Err(reason) = cli.validate() {
        return fail(&reason, cli.json);
    }

    let min_confidence = format!("{:.3}", cli.min_confidence);
    tracing::info!(
        track_selector = %cli.track_selector(),
        mode = %cli.align_mode(),
        min_confidence = %min_confidence,
        dry_run = cli.dry_run,
        "subsnap starting"
    );

    if cli.is_batch() {
        return batch::run_batch(&cli);
    }

    let (Some(video), Some(subtitle)) = (cli.primary_video(), cli.primary_subtitle()) else {
        return fail(
            "single-file mode needs both a video and a subtitle: \
             pass <video> <subtitle> or --video/--sub",
            cli.json,
        );
    };

    if let Some(out) = &cli.out {
        if !cli.in_place && output::same_file(out, &subtitle) {
            return fail(
                &format!(
                    "--out {} points at the input subtitle itself; \
                     refusing to overwrite it (use --in-place with a .bak backup for that)",
                    out.display()
                ),
                cli.json,
            );
        }
    }

    let minimum = ConfidenceScore::clamped(cli.min_confidence);
    let request = PipelineRequest::new(
        video.clone(),
        subtitle.clone(),
        cli.track_selector(),
        cli.align_mode(),
        minimum,
    );

    let outcome = match run_single_file_sync(&request) {
        Ok(outcome) => outcome,
        Err(error) => return error_exit(&error, &cli, &video, &subtitle),
    };

    handle_outcome(&cli, &video, &subtitle, minimum, &outcome)
}

/// Applies the fail-closed gate and writes output on success.
fn handle_outcome(
    cli: &Cli,
    video: &Path,
    subtitle: &Path,
    minimum: ConfidenceScore,
    outcome: &PipelineOutcome,
) -> ExitCode {
    let target: PathBuf = if cli.in_place {
        subtitle.to_path_buf()
    } else if let Some(out) = &cli.out {
        out.clone()
    } else {
        output::synced_output_path(subtitle)
    };

    let mut report = base_report(cli, Some(video), Some(subtitle));
    report.model = Some(outcome.align_result.model.clone());
    report.confidence = Some(outcome.align_result.confidence);
    report.stats = Some(outcome.align_result.stats);

    if outcome.low_confidence {
        report.status = SyncStatus::SkippedLowConfidence;
        report.message = Some(format!(
            "confidence {:.3} is below minimum {:.3}; no output written",
            outcome.align_result.confidence.get(),
            minimum.get()
        ));
        print_report(cli, &report, Some(outcome), None, minimum);
        return ExitCode::from(2);
    }

    report.output_subtitle = Some(target.clone());

    if cli.dry_run {
        report.status = SyncStatus::DryRun;
        print_report(cli, &report, Some(outcome), Some(&target), minimum);
        return ExitCode::SUCCESS;
    }

    match output::write_output(subtitle, &target, &outcome.output_bytes, cli.in_place) {
        Ok(_) => {
            report.status = SyncStatus::Success;
            print_report(cli, &report, Some(outcome), Some(&target), minimum);
            ExitCode::SUCCESS
        }
        Err(error) => {
            tracing::error!(error = %error, "failed to write output subtitle");
            report.status = SyncStatus::Failed;
            report.message = Some(error.to_string());
            report.output_subtitle = None;
            print_report(cli, &report, Some(outcome), None, minimum);
            ExitCode::from(1)
        }
    }
}

fn base_report(cli: &Cli, video: Option<&Path>, subtitle: Option<&Path>) -> SyncReport {
    let mut report = SyncReport::new(SyncStatus::Failed);
    report.input_video = video.map(Path::to_path_buf);
    report.input_subtitle = subtitle.map(Path::to_path_buf);
    report.mode = Some(cli.align_mode());
    report.dry_run = cli.dry_run;
    report
}

/// Prints the report as JSON (stdout) or a compact human summary.
fn print_report(
    cli: &Cli,
    report: &SyncReport,
    outcome: Option<&PipelineOutcome>,
    output_path: Option<&Path>,
    minimum: ConfidenceScore,
) {
    if cli.json {
        match report.to_json() {
            Ok(json) => println!("{json}"),
            Err(error) => eprintln!("error: failed to serialize report: {error}"),
        }
        return;
    }
    let Some(outcome) = outcome else {
        eprintln!("subsnap: {}", report.status);
        return;
    };
    let header = match report.status {
        SyncStatus::Success => "subsnap: sync complete",
        SyncStatus::DryRun => "subsnap: dry-run complete (nothing written)",
        SyncStatus::SkippedLowConfidence => "subsnap: low confidence — nothing written",
        SyncStatus::NotImplemented => "subsnap: not implemented",
        SyncStatus::Failed => "subsnap: failed",
    };
    println!("{header}");
    println!(
        "  track: audio #{} ({}, {})",
        outcome.track.audio_index,
        outcome.track.language.as_deref().unwrap_or("-"),
        outcome.track.codec
    );
    println!("  model: {}", describe_model(&outcome.align_result.model));
    println!(
        "  confidence: {:.3} (minimum {:.3})",
        outcome.align_result.confidence.get(),
        minimum.get()
    );
    let signs = outcome
        .parsed
        .events
        .iter()
        .filter(|event| event.kind == EventKind::SignOrEffect)
        .count();
    println!(
        "  dialogue: {} events ({} matched), signs/effects: {}",
        outcome.align_result.stats.dialogue_events,
        outcome.align_result.stats.matched_events,
        signs
    );
    match (report.status, output_path) {
        (SyncStatus::Success, Some(path)) => println!("  output: {}", path.display()),
        (SyncStatus::DryRun, Some(path)) => {
            println!("  output: {} (not written — dry-run)", path.display())
        }
        (SyncStatus::SkippedLowConfidence, _) => {
            println!("  output: (none — below minimum confidence)")
        }
        _ => {}
    }
    if let Some(message) = &report.message {
        println!("  note: {message}");
    }
}

fn describe_model(model: &SyncModel) -> String {
    match model {
        SyncModel::Constant { offset_ms } => format!("offset {offset_ms} ms"),
        SyncModel::Linear { scale, offset_ms } => {
            format!("fps scale {scale:.6} offset {offset_ms} ms")
        }
        SyncModel::Piecewise { segments } => {
            format!("piecewise ({} segments)", segments.len())
        }
    }
}

/// Maps a pipeline error to a Failed (or NotImplemented) report + exit 1.
fn error_exit(error: &SubsnapError, cli: &Cli, video: &Path, subtitle: &Path) -> ExitCode {
    tracing::error!(error = %error, "pipeline failed");
    let status = if matches!(error, SubsnapError::NotImplemented { .. }) {
        SyncStatus::NotImplemented
    } else {
        SyncStatus::Failed
    };
    let mut report = base_report(cli, Some(video), Some(subtitle));
    report.status = status;
    report.message = Some(error.to_string());
    if cli.json {
        match report.to_json() {
            Ok(json) => println!("{json}"),
            Err(_) => eprintln!("error: {error}"),
        }
    } else {
        eprintln!("error: {error}");
    }
    ExitCode::from(report.exit_code())
}

/// Installs the `tracing` subscriber at the requested verbosity.
///
/// A second initialization attempt is ignored instead of panicking.
fn init_tracing(level: Level) {
    // Logs go to stderr so stdout stays pure for --json output.
    let _ = tracing_subscriber::fmt()
        .with_max_level(level)
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}

/// Reports a validation failure and returns the argument-error exit code.
fn fail(reason: &str, json: bool) -> ExitCode {
    tracing::error!(reason, "invalid invocation");
    if json {
        let mut report = SyncReport::new(SyncStatus::Failed);
        report.message = Some(reason.to_string());
        match report.to_json() {
            Ok(rendered) => println!("{rendered}"),
            Err(_) => eprintln!("error: {reason}"),
        }
    } else {
        eprintln!("error: {reason}");
    }
    ExitCode::from(1)
}
