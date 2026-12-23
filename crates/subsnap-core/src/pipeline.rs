//! Single-file synchronization pipeline (core coordination).
//!
//! [`run_single_file_sync`] sequences the whole flow — probe → track
//! select → subtitle parse → `ffmpeg` PCM stream + spectral VAD →
//! correlation alignment — and returns everything the CLI needs to make
//! the fail-closed write decision. It performs **no subtitle writes**
//! itself: output bytes are computed in memory and the caller decides
//! (based on [`PipelineOutcome::low_confidence`]) whether they may hit disk.

use std::path::PathBuf;

use crate::align::{AlignConfig, AlignMode, AlignResult, CorrelationAligner};
use crate::audio::{
    probe_audio_tracks, select_audio_track, AudioConfig, FfmpegAudioStream, TrackSelector,
};
use crate::error::{Result, SubsnapError};
use crate::subtitle::{apply_sync_model, parse_subtitle, ParsedSubtitle};
use crate::types::{AudioTrackInfo, ConfidenceScore};
use crate::vad::{run_vad, SpectralVad, VadConfig, VadOutput};

/// Everything needed for one single-file sync run.
#[derive(Debug, Clone)]
pub struct PipelineRequest {
    /// Media (video/container) input path.
    pub video_path: PathBuf,
    /// Subtitle input path.
    pub subtitle_path: PathBuf,
    /// Which audio track to align against.
    pub track_selector: TrackSelector,
    /// PCM stream configuration for `ffmpeg`.
    pub audio_config: AudioConfig,
    /// VAD configuration (sample rate and frame duration must match
    /// `audio_config`).
    pub vad_config: VadConfig,
    /// Alignment model family to fit.
    pub mode: AlignMode,
    /// Minimum confidence required to write output (fail-closed gate).
    pub min_confidence: ConfidenceScore,
}

impl PipelineRequest {
    /// Creates a request with the standard audio/VAD configurations
    /// (16 kHz mono, 20 ms frames) and the default ±10 min search window.
    pub fn new(
        video_path: PathBuf,
        subtitle_path: PathBuf,
        track_selector: TrackSelector,
        mode: AlignMode,
        min_confidence: ConfidenceScore,
    ) -> Self {
        Self {
            video_path,
            subtitle_path,
            track_selector,
            audio_config: AudioConfig::standard(),
            vad_config: VadConfig::standard(),
            mode,
            min_confidence,
        }
    }
}

/// The computed outcome of a pipeline run (nothing written yet).
#[derive(Debug, Clone)]
pub struct PipelineOutcome {
    /// The audio track that was decoded.
    pub track: AudioTrackInfo,
    /// Parsed subtitle (events with byte spans).
    pub parsed: ParsedSubtitle,
    /// Raw subtitle bytes as read (the patch source buffer).
    pub subtitle_raw: Vec<u8>,
    /// Full VAD result for the decoded audio.
    pub vad_output: VadOutput,
    /// Alignment result (model + confidence + patches + stats).
    pub align_result: AlignResult,
    /// Patched subtitle bytes after applying the model, in memory only.
    /// The caller must not write these when `low_confidence` is true.
    pub output_bytes: Vec<u8>,
    /// Whether the confidence fell below the request minimum
    /// (fail-closed: the CLI must write nothing and exit `2`).
    pub low_confidence: bool,
}

/// Decodes one track and runs the spectral VAD over it (probe-free core:
/// `track` is already selected). Batch mode calls this once per video and
/// reuses the result for every subtitle paired with that video.
///
/// # Errors
///
/// Propagates decode/VAD errors as [`SubsnapError`].
pub fn run_vad_for_track(
    video_path: &std::path::Path,
    track: &AudioTrackInfo,
    audio_config: &AudioConfig,
    vad_config: &VadConfig,
) -> Result<VadOutput> {
    let mut stream = FfmpegAudioStream::open(video_path, track, audio_config)?;
    let mut vad = SpectralVad::new(vad_config.clone())?;
    run_vad(&mut stream, &mut vad)
}

/// Aligns one parsed subtitle against a finished [`VadOutput`] and returns
/// the alignment result plus the patched bytes (computed in memory only).
///
/// # Errors
///
/// Propagates parse-span/alignment errors as [`SubsnapError`].
pub fn align_subtitle_with_vad(
    parsed: &ParsedSubtitle,
    subtitle_raw: &[u8],
    vad_output: &VadOutput,
    mode: AlignMode,
    min_confidence: ConfidenceScore,
) -> Result<(AlignResult, Vec<u8>)> {
    let aligner = CorrelationAligner::new(AlignConfig {
        max_offset_ms: 600_000,
        frame_duration_ms: vad_output.frame_duration_ms,
    });
    let align_result = aligner.align_scores(
        &parsed.events,
        &vad_output.scores,
        &vad_output.mask,
        &vad_output.segments,
        mode,
        min_confidence,
    )?;
    let output_bytes = apply_sync_model(subtitle_raw, parsed, &align_result.model)?;
    Ok((align_result, output_bytes))
}

/// Runs the single-file pipeline end to end (probe → VAD → align → patch
/// in memory). Writes nothing to disk.
///
/// # Errors
///
/// Propagates probe/decode/parse/VAD/alignment errors as [`SubsnapError`].
pub fn run_single_file_sync(request: &PipelineRequest) -> Result<PipelineOutcome> {
    if request.audio_config.sample_rate_hz != request.vad_config.sample_rate_hz
        || request.audio_config.frame_duration_ms != request.vad_config.frame_duration_ms
    {
        return Err(SubsnapError::InvalidArgument {
            reason: format!(
                "audio config ({} Hz, {} ms frames) and VAD config ({} Hz, {} ms frames) disagree",
                request.audio_config.sample_rate_hz,
                request.audio_config.frame_duration_ms,
                request.vad_config.sample_rate_hz,
                request.vad_config.frame_duration_ms
            ),
        });
    }

    let tracks = probe_audio_tracks(&request.video_path)?;
    let track = select_audio_track(&tracks, &request.track_selector)?.clone();

    let subtitle_raw = std::fs::read(&request.subtitle_path)?;
    let parsed = parse_subtitle(&subtitle_raw, Some(&request.subtitle_path))?;

    let vad_output = run_vad_for_track(
        &request.video_path,
        &track,
        &request.audio_config,
        &request.vad_config,
    )?;
    let (align_result, output_bytes) = align_subtitle_with_vad(
        &parsed,
        &subtitle_raw,
        &vad_output,
        request.mode,
        request.min_confidence,
    )?;

    let low_confidence = !align_result.is_usable(request.min_confidence);

    Ok(PipelineOutcome {
        track,
        parsed,
        subtitle_raw,
        vad_output,
        align_result,
        output_bytes,
        low_confidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_new_uses_standard_configs() {
        let request = PipelineRequest::new(
            PathBuf::from("movie.mkv"),
            PathBuf::from("movie.ass"),
            TrackSelector::Default,
            AlignMode::Auto,
            ConfidenceScore::clamped(0.7),
        );
        assert_eq!(request.audio_config, AudioConfig::standard());
        assert_eq!(request.vad_config, VadConfig::standard());
        assert_eq!(request.mode, AlignMode::Auto);
    }

    #[test]
    fn split_mode_proceeds_to_probe() {
        let request = PipelineRequest::new(
            PathBuf::from("does-not-exist.mkv"),
            PathBuf::from("does-not-exist.ass"),
            TrackSelector::Default,
            AlignMode::PiecewiseSplit,
            ConfidenceScore::clamped(0.7),
        );
        // PiecewiseSplit is implemented now: with a missing video the
        // failure must come from ffprobe, not from a mode rejection.
        let error = run_single_file_sync(&request).unwrap_err();
        assert!(
            matches!(error, SubsnapError::AudioProbe { .. }),
            "expected probe error, got {error}"
        );
    }
}
