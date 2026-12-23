//! Command-line interface definition (parsing and validation only; the
//! alignment pipeline itself is a later phase).
//!
//! Input selection is deliberately flexible; exactly one source must be
//! given:
//!
//! * a positional pair `<video> <subtitle>` (single-file mode),
//! * one or more positional paths (a directory, or several files → batch),
//! * an explicit `--video` / `--sub` pair (single-file mode), or
//! * `--dir <directory>` (batch mode).
//!
//! [`Cli::validate`] enforces the combinations `clap` cannot express, so
//! `main` can map every misuse to exit code `1` (not `clap`'s default `2`,
//! which this tool reserves for low-confidence skips).

use std::path::PathBuf;

use clap::{ArgAction, Parser, ValueEnum};
use subsnap_core::align::AlignMode;
use subsnap_core::audio::TrackSelector;
use tracing::Level;

/// `--mode` values exposed to users.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Default)]
pub enum CliAlignMode {
    /// Pick the simplest adequate model automatically.
    #[default]
    Auto,
    /// Single constant offset.
    Offset,
    /// Linear (fps-ratio) mapping.
    Fps,
    /// Piecewise mapping with a split point.
    Split,
}

impl From<CliAlignMode> for AlignMode {
    fn from(mode: CliAlignMode) -> Self {
        match mode {
            CliAlignMode::Auto => Self::Auto,
            CliAlignMode::Offset => Self::Constant,
            CliAlignMode::Fps => Self::LinearFps,
            CliAlignMode::Split => Self::PiecewiseSplit,
        }
    }
}

impl std::fmt::Display for CliAlignMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Auto => "auto",
            Self::Offset => "offset",
            Self::Fps => "fps",
            Self::Split => "split",
        };
        f.write_str(name)
    }
}

/// Validates and normalizes a language code (`en`, `eng`, `jpn`, …).
fn parse_language(raw: &str) -> Result<String, String> {
    let normalized = raw.trim().to_ascii_lowercase();
    if (2..=3).contains(&normalized.len()) && normalized.bytes().all(|b| b.is_ascii_alphabetic()) {
        Ok(normalized)
    } else {
        Err(format!(
            "invalid language code {raw:?}: expected 2-3 letters (e.g. en, eng, jpn)"
        ))
    }
}

/// Validates a confidence threshold in `[0.0, 1.0]`.
fn parse_confidence(raw: &str) -> Result<f32, String> {
    let value: f32 = raw
        .parse()
        .map_err(|_| format!("invalid confidence value {raw:?}: expected a number"))?;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(format!(
            "invalid confidence value {raw:?}: expected a number in [0.0, 1.0]"
        ));
    }
    Ok(value)
}

/// Lossless, audio-based subtitle synchronization.
///
/// Arguments are parsed and validated here; the single-file pipeline
/// runs in `main` via `subsnap_core::pipeline`.
#[derive(Debug, Parser)]
#[command(name = "subsnap", version, about, long_about = None)]
pub struct Cli {
    /// Input path(s): `<video> <subtitle>` for a single file, or a
    /// directory / several paths for batch mode.
    #[arg(value_name = "PATH")]
    pub paths: Vec<PathBuf>,

    /// Media file to align against (single-file mode; requires `--sub`).
    #[arg(long = "video", value_name = "FILE")]
    pub video: Option<PathBuf>,

    /// Subtitle file to synchronize (single-file mode; requires `--video`).
    #[arg(long = "sub", value_name = "FILE")]
    pub sub: Option<PathBuf>,

    /// Output subtitle path (single-file mode) or output directory
    /// (batch mode; created when missing). Defaults to a derived
    /// `<stem>.synced.<ext>` sibling; the input subtitle is never
    /// overwritten unless `--in-place` is given.
    #[arg(long = "out", value_name = "FILE", conflicts_with = "in_place")]
    pub out: Option<PathBuf>,

    /// Batch mode: process every media/subtitle pair in this directory.
    #[arg(long = "dir", value_name = "DIR")]
    pub dir: Option<PathBuf>,

    /// Batch mode: descend into subdirectories when scanning.
    #[arg(short = 'r', long = "recursive")]
    pub recursive: bool,

    /// Batch mode: number of parallel workers (default: available
    /// parallelism, capped at 4). Must be at least 1.
    #[arg(short = 'j', long = "jobs", value_name = "N")]
    pub jobs: Option<usize>,

    /// Overwrite the subtitle file in place. The original is first backed
    /// up to `<subtitle>.bak`. Cannot be combined with `--out`.
    #[arg(long = "in-place")]
    pub in_place: bool,

    /// Preferred audio language (ISO code, e.g. `jpn` or `eng`).
    /// Ignored when `--track-index` is given.
    #[arg(long = "lang", value_name = "CODE", value_parser = parse_language)]
    pub lang: Option<String>,

    /// 0-based index *among audio streams* of the track to use
    /// (`ffmpeg -map 0:a:<index>`). Takes precedence over `--lang`.
    #[arg(long = "track-index", value_name = "INDEX")]
    pub track_index: Option<usize>,

    /// Alignment model family to fit.
    #[arg(long = "mode", value_enum, default_value_t = CliAlignMode::Auto)]
    pub mode: CliAlignMode,

    /// Minimum confidence required to write output. Below this threshold
    /// the run is skipped (fail-closed, exit code 2).
    #[arg(long = "min-confidence", value_name = "FLOAT", default_value_t = 0.7, value_parser = parse_confidence)]
    pub min_confidence: f32,

    /// Report what would be done without writing any subtitle file.
    #[arg(long = "dry-run")]
    pub dry_run: bool,

    /// Emit the machine-readable JSON report on stdout.
    #[arg(long = "json")]
    pub json: bool,

    /// Increase log verbosity (`-v` info, `-vv` debug, `-vvv` trace).
    #[arg(short, long, action = ArgAction::Count)]
    pub verbose: u8,
}

impl Cli {
    /// The requested alignment mode in core terms.
    pub fn align_mode(&self) -> AlignMode {
        self.mode.into()
    }

    /// The requested audio track selection, applying the documented
    /// precedence: `--track-index`, then `--lang`, then the default track.
    pub fn track_selector(&self) -> TrackSelector {
        if let Some(index) = self.track_index {
            TrackSelector::Index(index)
        } else if let Some(language) = &self.lang {
            TrackSelector::Language(language.clone())
        } else {
            TrackSelector::Default
        }
    }

    /// Log level derived from the `-v` repetition count.
    pub fn log_level(&self) -> Level {
        match self.verbose {
            0 => Level::WARN,
            1 => Level::INFO,
            2 => Level::DEBUG,
            _ => Level::TRACE,
        }
    }

    /// Whether this invocation targets a batch (folder) run.
    ///
    /// A positional `<video> <subtitle>` pair is single-file mode; a
    /// `--dir` or more than two positional paths is a batch.
    pub fn is_batch(&self) -> bool {
        self.dir.is_some() || self.paths.len() > 2
    }

    /// Primary input video, for single-file invocations given either as
    /// `--video` or as the first of a positional pair.
    pub fn primary_video(&self) -> Option<PathBuf> {
        if let Some(video) = &self.video {
            return Some(video.clone());
        }
        if self.paths.len() == 2 {
            return Some(self.paths[0].clone());
        }
        None
    }

    /// Primary input subtitle, for single-file invocations given either
    /// as `--sub` or as the second of a positional pair.
    pub fn primary_subtitle(&self) -> Option<PathBuf> {
        if let Some(sub) = &self.sub {
            return Some(sub.clone());
        }
        if self.paths.len() == 2 {
            return Some(self.paths[1].clone());
        }
        None
    }

    /// Checks cross-argument combinations that `clap` cannot express.
    ///
    /// # Errors
    ///
    /// Returns a human-readable explanation of the first violated rule;
    /// `main` maps it to exit code `1`.
    pub fn validate(&self) -> Result<(), String> {
        if self.dir.is_some()
            && (!self.paths.is_empty() || self.video.is_some() || self.sub.is_some())
        {
            return Err(
                "--dir cannot be combined with positional paths or --video/--sub".to_string(),
            );
        }
        if self.video.is_some() != self.sub.is_some() {
            return Err("--video and --sub must be supplied together".to_string());
        }

        let sources = [
            self.dir.is_some(),
            self.video.is_some(),
            !self.paths.is_empty(),
        ];
        let source_count = sources.iter().filter(|present| **present).count();
        if source_count == 0 {
            return Err("no input specified: pass <video> <subtitle>, a directory, \
                 --video/--sub, or --dir"
                .to_string());
        }

        if self.in_place && self.out.is_some() {
            return Err("--in-place cannot be combined with --out".to_string());
        }
        if self.dry_run && self.in_place {
            return Err("--dry-run cannot be combined with --in-place".to_string());
        }
        if self.jobs == Some(0) {
            return Err("--jobs must be at least 1".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        let mut full: Vec<&str> = vec!["subsnap"];
        full.extend_from_slice(args);
        Cli::try_parse_from(full).unwrap()
    }

    #[test]
    fn positional_pair_defaults() {
        let cli = parse(&["film.mkv", "film.srt"]);
        assert_eq!(cli.paths.len(), 2);
        assert_eq!(cli.mode, CliAlignMode::Auto);
        assert!((cli.min_confidence - 0.7).abs() < f32::EPSILON);
        assert!(!cli.dry_run);
        assert!(!cli.json);
        assert!(!cli.in_place);
        assert_eq!(cli.verbose, 0);
        assert!(!cli.is_batch());
        assert_eq!(cli.track_selector(), TrackSelector::Default);
        assert_eq!(cli.log_level(), Level::WARN);
        assert_eq!(cli.primary_video(), Some(PathBuf::from("film.mkv")));
        assert_eq!(cli.primary_subtitle(), Some(PathBuf::from("film.srt")));
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn explicit_single_file_options() {
        let cli = parse(&[
            "--video",
            "film.mkv",
            "--sub",
            "film.ass",
            "--out",
            "film.synced.ass",
            "--lang",
            "JPN",
            "--track-index",
            "2",
            "--mode",
            "fps",
            "--min-confidence",
            "0.82",
            "--dry-run",
            "--json",
            "-v",
            "-v",
        ]);
        assert_eq!(cli.lang.as_deref(), Some("jpn"), "language is normalized");
        assert_eq!(cli.track_index, Some(2));
        assert_eq!(
            cli.track_selector(),
            TrackSelector::Index(2),
            "an explicit index takes precedence over --lang"
        );
        assert_eq!(cli.align_mode(), AlignMode::LinearFps);
        assert!((cli.min_confidence - 0.82).abs() < f32::EPSILON);
        assert!(cli.dry_run && cli.json);
        assert_eq!(cli.log_level(), Level::DEBUG);
        assert_eq!(cli.out, Some(PathBuf::from("film.synced.ass")));
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn language_selector_without_index() {
        let cli = parse(&["--video", "a.mkv", "--sub", "a.srt", "--lang", "eng"]);
        assert_eq!(
            cli.track_selector(),
            TrackSelector::Language("eng".to_string())
        );
    }

    #[test]
    fn batch_modes() {
        let by_dir = parse(&["--dir", "videos"]);
        assert!(by_dir.is_batch());
        assert!(by_dir.validate().is_ok());
        assert_eq!(by_dir.primary_video(), None);

        let by_paths = parse(&["a.mkv", "b.mkv", "c.mkv"]);
        assert!(by_paths.is_batch());
        assert!(by_paths.validate().is_ok());
    }

    #[test]
    fn align_mode_mapping() {
        let cases = [
            ("auto", CliAlignMode::Auto, AlignMode::Auto),
            ("offset", CliAlignMode::Offset, AlignMode::Constant),
            ("fps", CliAlignMode::Fps, AlignMode::LinearFps),
            ("split", CliAlignMode::Split, AlignMode::PiecewiseSplit),
        ];
        for (text, cli_mode, core_mode) in cases {
            let cli = parse(&["--video", "a.mkv", "--sub", "a.srt", "--mode", text]);
            assert_eq!(cli.mode, cli_mode, "--mode {text}");
            assert_eq!(cli.mode.to_string(), text);
            assert_eq!(cli.align_mode(), core_mode, "--mode {text}");
        }
    }

    #[test]
    fn verbosity_levels() {
        assert_eq!(parse(&["x.mkv", "x.srt"]).log_level(), Level::WARN);
        assert_eq!(parse(&["x.mkv", "x.srt", "-v"]).log_level(), Level::INFO);
        assert_eq!(parse(&["x.mkv", "x.srt", "-vvv"]).log_level(), Level::TRACE);
    }

    #[test]
    fn invalid_values_are_rejected_by_clap() {
        assert!(Cli::try_parse_from(["subsnap", "--min-confidence", "1.5"]).is_err());
        assert!(Cli::try_parse_from(["subsnap", "--min-confidence", "-0.1"]).is_err());
        assert!(Cli::try_parse_from(["subsnap", "--lang", "jp1"]).is_err());
        assert!(Cli::try_parse_from(["subsnap", "--lang", "japanese"]).is_err());
        assert!(Cli::try_parse_from(["subsnap", "--mode", "warp"]).is_err());
        assert!(Cli::try_parse_from([
            "subsnap",
            "--video",
            "a.mkv",
            "--sub",
            "a.srt",
            "--in-place",
            "--out",
            "b.srt",
        ])
        .is_err());
    }

    #[test]
    fn validate_rejects_bad_combinations() {
        assert!(parse(&[]).validate().is_err(), "no input source");
        assert!(
            parse(&["--video", "a.mkv"]).validate().is_err(),
            "video without sub"
        );
        assert!(
            parse(&["--sub", "a.srt"]).validate().is_err(),
            "sub without video"
        );
        assert!(
            parse(&["--dir", "vids", "extra.mkv"]).validate().is_err(),
            "dir combined with a positional path"
        );
        // --out is a directory in batch mode and is allowed there.
        assert!(
            parse(&["a.mkv", "b.mkv", "c.mkv", "--out", "x"])
                .validate()
                .is_ok(),
            "--out directory in batch mode"
        );
        assert!(
            parse(&["--dir", "vids", "--out", "x"]).validate().is_ok(),
            "--out with --dir"
        );
        assert!(
            parse(&["--dir", "vids", "--jobs", "0"]).validate().is_err(),
            "--jobs 0"
        );
        assert_eq!(
            parse(&["--dir", "vids", "-j", "2", "-r"]).jobs,
            Some(2),
            "--jobs parsing"
        );
        assert!(
            parse(&["--dir", "vids", "-r"]).recursive,
            "--recursive parsing"
        );
        assert!(
            parse(&["a.mkv", "a.srt", "--in-place", "--dry-run"])
                .validate()
                .is_err(),
            "--dry-run with --in-place"
        );
    }
}
