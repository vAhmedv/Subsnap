//! Batch (folder) execution: scan → pair → parallel per-video pipelines.
//!
//! One VAD pass per video is shared by every subtitle paired with it.
//! Work is distributed over a bounded `std::thread::scope` pool fed by an
//! atomic counter; results are collected over a channel and the final
//! item list is sorted by input subtitle path, so output is deterministic
//! regardless of completion order.
//!
//! Exit codes: no pairs or any failure → `1`; no failures but some
//! low-confidence/unmatched/ambiguous → `2`; otherwise `0`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

use subsnap_core::audio::{probe_audio_tracks, select_audio_track, AudioConfig};
use subsnap_core::batch::{pair_media_files, BatchPair, BatchPlan};
use subsnap_core::pipeline::{align_subtitle_with_vad, run_vad_for_track};
use subsnap_core::report::{BatchReport, SyncReport, SyncStatus};
use subsnap_core::subtitle::parse_subtitle;
use subsnap_core::types::ConfidenceScore;
use subsnap_core::vad::{VadConfig, VadOutput};

use crate::{cli::Cli, output};

/// Default worker count: available parallelism, capped at 4 (floor 1).
pub fn default_jobs() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get().min(4))
        .unwrap_or(1)
}

/// Runs the whole batch invocation and returns its exit code.
pub fn run_batch(cli: &Cli) -> ExitCode {
    let mut seeds: Vec<PathBuf> = Vec::new();
    if let Some(dir) = &cli.dir {
        seeds.push(dir.clone());
    }
    seeds.extend(cli.paths.iter().cloned());

    let mut files: Vec<PathBuf> = Vec::new();
    // Subtitle path -> path relative to its scan root (for --recursive --out
    // structure preservation).
    let mut relative_map: HashMap<PathBuf, PathBuf> = HashMap::new();
    for seed in &seeds {
        if seed.is_dir() {
            let mut here: Vec<PathBuf> = Vec::new();
            scan_dir(seed, cli.recursive, &mut here);
            for file in here {
                let relative = file
                    .strip_prefix(seed)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|_| file.file_name().map(PathBuf::from).unwrap_or_default());
                relative_map.entry(file.clone()).or_insert(relative);
                files.push(file);
            }
        } else if seed.is_file() {
            relative_map
                .entry(seed.clone())
                .or_insert_with(|| seed.file_name().map(PathBuf::from).unwrap_or_default());
            files.push(seed.clone());
        } else {
            return batch_error_exit(
                cli,
                &format!("input path does not exist: {}", seed.display()),
            );
        }
    }
    files.sort();
    files.dedup();

    if let Some(out) = &cli.out {
        if out.exists() && !out.is_dir() {
            return batch_error_exit(
                cli,
                &format!(
                    "--out {} exists and is not a directory (batch mode expects an output directory)",
                    out.display()
                ),
            );
        }
        if let Err(error) = std::fs::create_dir_all(out) {
            return batch_error_exit(
                cli,
                &format!(
                    "failed to create --out directory {}: {error}",
                    out.display()
                ),
            );
        }
    }

    let plan = pair_media_files(&files, &files);
    if plan.pairs.is_empty() {
        let report = BatchReport::from_reports(Vec::new()).with_diagnostics(
            plan.unmatched_subtitles.clone(),
            plan.ambiguous_subtitles.clone(),
        );
        print_batch(cli, &report);
        return ExitCode::from(1);
    }

    // Precompute every output target and refuse collisions fail-closed:
    // two subtitles mapping to one --out path must never overwrite silently.
    let targets: HashMap<PathBuf, PathBuf> = plan
        .pairs
        .iter()
        .flat_map(|pair| pair.subtitles.iter())
        .map(|subtitle| {
            (
                subtitle.clone(),
                target_path(
                    cli.in_place,
                    cli.recursive,
                    subtitle,
                    cli.out.as_deref(),
                    relative_map.get(subtitle).map(PathBuf::as_path),
                ),
            )
        })
        .collect();
    let collisions = find_collisions(&targets);

    let jobs = cli.jobs.unwrap_or_else(default_jobs).max(1);
    let mut items = run_groups_parallel(cli, &plan, &targets, &collisions, jobs);
    items.sort_by(|left, right| left.input_subtitle.cmp(&right.input_subtitle));

    let report = BatchReport::from_reports(items).with_diagnostics(
        plan.unmatched_subtitles.clone(),
        plan.ambiguous_subtitles.clone(),
    );
    let exit_code = batch_exit_code(&report);
    print_batch(cli, &report);
    ExitCode::from(exit_code)
}

fn batch_exit_code(report: &BatchReport) -> u8 {
    if report.total == 0 || report.failed > 0 || report.not_implemented > 0 {
        1
    } else if report.skipped_low_confidence > 0
        || !report.unmatched_subtitles.is_empty()
        || !report.ambiguous_subtitles.is_empty()
    {
        2
    } else {
        0
    }
}

/// Collects files under `dir`, descending only when `recursive` is true.
fn scan_dir(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&current) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .collect();
        paths.sort();
        for path in paths {
            if path.is_dir() {
                if recursive {
                    stack.push(path);
                }
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
}

fn run_groups_parallel(
    cli: &Cli,
    plan: &BatchPlan,
    targets: &HashMap<PathBuf, PathBuf>,
    collisions: &HashSet<PathBuf>,
    jobs: usize,
) -> Vec<SyncReport> {
    let workers = jobs.min(plan.pairs.len()).max(1);
    let counter = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<Vec<SyncReport>>();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let counter_ref = &counter;
            scope.spawn(move || loop {
                let index = counter_ref.fetch_add(1, Ordering::Relaxed);
                if index >= plan.pairs.len() {
                    break;
                }
                let reports = process_group(cli, &plan.pairs[index], targets, collisions);
                if tx.send(reports).is_err() {
                    break;
                }
            });
        }
        drop(tx);
        let mut all = Vec::new();
        for group_reports in rx {
            all.extend(group_reports);
        }
        all
    })
}

/// Probes/decodes/VADs one video once, then aligns every paired subtitle.
fn process_group(
    cli: &Cli,
    pair: &BatchPair,
    targets: &HashMap<PathBuf, PathBuf>,
    collisions: &HashSet<PathBuf>,
) -> Vec<SyncReport> {
    let video = &pair.video;
    let fail_all = |message: String| -> Vec<SyncReport> {
        pair.subtitles
            .iter()
            .map(|subtitle| failed_report(cli, Some(video), subtitle, &message))
            .collect()
    };

    let tracks = match probe_audio_tracks(video) {
        Ok(tracks) => tracks,
        Err(error) => return fail_all(error.to_string()),
    };
    let track = match select_audio_track(&tracks, &cli.track_selector()) {
        Ok(track) => track.clone(),
        Err(error) => return fail_all(error.to_string()),
    };
    let vad_output = match run_vad_for_track(
        video,
        &track,
        &AudioConfig::standard(),
        &VadConfig::standard(),
    ) {
        Ok(output) => output,
        Err(error) => return fail_all(error.to_string()),
    };

    pair.subtitles
        .iter()
        .map(|subtitle| process_one(cli, video, subtitle, &vad_output, targets, collisions))
        .collect()
}

/// Output path for one subtitle. With `--recursive --out <dir>` the
/// source-relative folder structure is preserved under the output dir
/// (`Season 1/ep01.srt` → `<out>/Season 1/ep01.synced.srt`), so same-named
/// files in different subfolders never overwrite each other.
fn target_path(
    in_place: bool,
    recursive: bool,
    subtitle: &Path,
    out_dir: Option<&Path>,
    relative: Option<&Path>,
) -> PathBuf {
    if in_place {
        return subtitle.to_path_buf();
    }
    match out_dir {
        Some(dir) => {
            let synced_name = output::synced_output_path(subtitle)
                .file_name()
                .map(|name| name.to_os_string())
                .unwrap_or_default();
            if recursive {
                if let Some(relative) = relative {
                    let parent = relative.parent().unwrap_or(Path::new(""));
                    return dir.join(parent).join(synced_name);
                }
            }
            dir.join(synced_name)
        }
        None => output::synced_output_path(subtitle),
    }
}

/// Output paths claimed by more than one subtitle.
fn find_collisions(targets: &HashMap<PathBuf, PathBuf>) -> HashSet<PathBuf> {
    let mut counts: HashMap<&PathBuf, usize> = HashMap::new();
    for target in targets.values() {
        *counts.entry(target).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .filter(|(_, count)| *count > 1)
        .map(|(target, _)| target.clone())
        .collect()
}

fn process_one(
    cli: &Cli,
    video: &Path,
    subtitle: &Path,
    vad_output: &VadOutput,
    targets: &HashMap<PathBuf, PathBuf>,
    collisions: &HashSet<PathBuf>,
) -> SyncReport {
    let mut report = base_report(cli, Some(video), Some(subtitle));

    let target = targets
        .get(subtitle)
        .cloned()
        .unwrap_or_else(|| target_path(cli.in_place, cli.recursive, subtitle, None, None));
    if !cli.dry_run && collisions.contains(&target) {
        report.message = Some(format!(
            "output path collision: multiple subtitles map to {}; refusing to overwrite",
            target.display()
        ));
        return report;
    }

    let raw = match std::fs::read(subtitle) {
        Ok(bytes) => bytes,
        Err(error) => {
            report.message = Some(error.to_string());
            return report;
        }
    };
    let parsed = match parse_subtitle(&raw, Some(subtitle)) {
        Ok(parsed) => parsed,
        Err(error) => {
            report.message = Some(error.to_string());
            return report;
        }
    };

    let minimum = ConfidenceScore::clamped(cli.min_confidence);
    let (align_result, bytes) =
        match align_subtitle_with_vad(&parsed, &raw, vad_output, cli.align_mode(), minimum) {
            Ok(result) => result,
            Err(error) => {
                report.message = Some(error.to_string());
                return report;
            }
        };
    report.model = Some(align_result.model.clone());
    report.confidence = Some(align_result.confidence);
    report.stats = Some(align_result.stats);

    if !align_result.is_usable(minimum) {
        report.status = SyncStatus::SkippedLowConfidence;
        report.message = Some(format!(
            "confidence {:.3} below minimum {:.3}; no output written",
            align_result.confidence.get(),
            minimum.get()
        ));
        return report;
    }

    let target = target.clone();
    report.output_subtitle = Some(target.clone());
    if cli.dry_run {
        report.status = SyncStatus::DryRun;
        return report;
    }
    match output::write_output(subtitle, &target, &bytes, cli.in_place) {
        Ok(_) => {
            report.status = SyncStatus::Success;
        }
        Err(error) => {
            report.status = SyncStatus::Failed;
            report.output_subtitle = None;
            report.message = Some(error.to_string());
        }
    }
    report
}

fn base_report(cli: &Cli, video: Option<&Path>, subtitle: Option<&Path>) -> SyncReport {
    let mut report = SyncReport::new(SyncStatus::Failed);
    report.input_video = video.map(Path::to_path_buf);
    report.input_subtitle = subtitle.map(Path::to_path_buf);
    report.mode = Some(cli.align_mode());
    report.dry_run = cli.dry_run;
    report
}

fn failed_report(cli: &Cli, video: Option<&Path>, subtitle: &Path, message: &str) -> SyncReport {
    let mut report = base_report(cli, video, Some(subtitle));
    report.message = Some(message.to_string());
    report
}

/// Whole-batch early failure (bad input path / bad --out): one Failed item.
fn batch_error_exit(cli: &Cli, message: &str) -> ExitCode {
    tracing::error!(message, "batch failed");
    let mut item = SyncReport::new(SyncStatus::Failed);
    item.message = Some(message.to_string());
    item.mode = Some(cli.align_mode());
    item.dry_run = cli.dry_run;
    let report = BatchReport::from_reports(vec![item]);
    print_batch(cli, &report);
    ExitCode::from(1)
}

fn print_batch(cli: &Cli, report: &BatchReport) {
    if cli.json {
        match report.to_json() {
            Ok(json) => println!("{json}"),
            Err(error) => eprintln!("error: failed to serialize batch report: {error}"),
        }
        return;
    }
    for item in &report.items {
        let subtitle_name = item
            .input_subtitle
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_string());
        let detail = match (&item.confidence, &item.model) {
            (Some(confidence), Some(model)) => {
                format!(
                    "conf={:.3} {}",
                    confidence.get(),
                    crate::describe_model(model)
                )
            }
            _ => String::new(),
        };
        println!("{} {} {}", item.status, subtitle_name, detail);
    }
    for subtitle in &report.unmatched_subtitles {
        println!("unmatched {} (no video paired)", subtitle.display());
    }
    for subtitle in &report.ambiguous_subtitles {
        println!("ambiguous {} (multiple videos match)", subtitle.display());
    }
    println!(
        "batch: {} succeeded, {} low-confidence, {} failed, {} unmatched, {} ambiguous, {} total",
        report.succeeded,
        report.skipped_low_confidence,
        report.failed,
        report.unmatched_subtitles.len(),
        report.ambiguous_subtitles.len(),
        report.total
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_out_preserves_relative_structure() {
        let subtitle = Path::new("Season 1/ep01.srt");
        let target = target_path(
            false,
            true,
            subtitle,
            Some(Path::new("synced")),
            Some(Path::new("Season 1/ep01.srt")),
        );
        assert_eq!(target, PathBuf::from("synced/Season 1/ep01.synced.srt"));

        let other = target_path(
            false,
            true,
            Path::new("Season 2/ep01.srt"),
            Some(Path::new("synced")),
            Some(Path::new("Season 2/ep01.srt")),
        );
        assert_ne!(
            target, other,
            "same-named files in different seasons must not collide"
        );
    }

    #[test]
    fn flat_out_and_in_place_targets() {
        let subtitle = Path::new("Season 1/ep01.srt");
        assert_eq!(
            target_path(false, false, subtitle, Some(Path::new("synced")), None),
            PathBuf::from("synced/ep01.synced.srt")
        );
        assert_eq!(
            target_path(true, false, subtitle, Some(Path::new("synced")), None),
            PathBuf::from("Season 1/ep01.srt"),
            "in-place always targets the subtitle itself"
        );
        assert_eq!(
            target_path(false, false, subtitle, None, None),
            PathBuf::from("Season 1/ep01.synced.srt")
        );
    }

    #[test]
    fn collision_detection() {
        let mut targets: HashMap<PathBuf, PathBuf> = HashMap::new();
        targets.insert(
            PathBuf::from("Season 1/ep01.srt"),
            PathBuf::from("out/ep01.synced.srt"),
        );
        targets.insert(
            PathBuf::from("Season 2/ep01.srt"),
            PathBuf::from("out/ep01.synced.srt"),
        );
        targets.insert(
            PathBuf::from("ep02.srt"),
            PathBuf::from("out/ep02.synced.srt"),
        );
        let collisions = find_collisions(&targets);
        assert_eq!(collisions.len(), 1);
        assert!(collisions.contains(&PathBuf::from("out/ep01.synced.srt")));
    }
}
