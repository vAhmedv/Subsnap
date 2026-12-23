//! VAD finalization: adaptive noise floor, continuous scores, morphology.
//!
//! [`finalize_features`] turns the compact per-frame feature series produced
//! by [`super::spectral`] into a [`VadOutput`]:
//!
//! 1. The speech-band log-energy is smoothed over ±2 frames.
//! 2. An adaptive noise floor is estimated per frame as the 15th percentile
//!    of log-energy over a ~16 s context (2 s blocks, ±4 blocks, minimum) —
//!    the threshold therefore follows long silences and constant BGM instead
//!    of being a global constant. Constant hum/noise sits *at* its own floor,
//!    so its delta above the floor stays near zero and it scores low.
//! 3. A continuous `[0.0, 1.0]` score per frame combines the energy delta
//!    with band-ratio, spectral-flatness and ZCR gates. This continuous
//!    vector is the main input of the later FFT cross-correlation phase.
//! 4. Two-threshold hysteresis (onset > sustain) makes a boolean mask;
//!    short interior gaps are filled, isolated clicks removed, and run ends
//!    extended by a short hangover before segments are cut (with padding).

use super::spectral::FrameFeatures;
use super::VadConfig;
use crate::types::{ConfidenceScore, SpeechSegment, TimeMs};

/// Percentile (0..=1) of the local window used as the noise-floor estimate.
pub const FLOOR_PERCENTILE: f32 = 0.15;
/// Block length for floor estimation.
pub const FLOOR_BLOCK_MS: u32 = 2_000;
/// Context blocks on each side for the floor (≈ ±8 s → ~16 s window).
pub const FLOOR_CONTEXT_BLOCKS: usize = 4;
/// Hangover extending a speech run's end, in milliseconds.
pub const HANGOVER_MS: u32 = 140;

/// The complete result of a VAD pass over one stream.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VadOutput {
    /// Continuous speech-activity score per frame, in `[0.0, 1.0]`
    /// (pre-morphology; the main input for later cross-correlation).
    pub scores: Vec<f32>,
    /// Boolean speech mask per frame (post hysteresis/morphology).
    pub mask: Vec<bool>,
    /// Frame duration the scores/mask refer to, in milliseconds.
    pub frame_duration_ms: u32,
    /// Merged speech segments derived from `mask`.
    pub segments: Vec<SpeechSegment>,
}

/// Smoothstep ramp of `value` between `lo` and `hi`, clamped to `[0, 1]`.
pub(crate) fn smoothstep(value: f32, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return if value >= hi { 1.0 } else { 0.0 };
    }
    let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Converts a millisecond duration to a whole number of frames (ceiling).
fn frames_for_ms(ms: u32, frame_ms: u32) -> usize {
    if frame_ms == 0 {
        0
    } else {
        (ms.div_ceil(frame_ms)) as usize
    }
}

/// 15th-percentile estimate of `values` (empty input yields `f32::MIN` sentinel handled by caller).
fn percentile_floor(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f32> = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let index = ((sorted.len() - 1) as f32 * FLOOR_PERCENTILE).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// Centered moving average with radius 2 frames (edge-truncated windows).
fn moving_average(values: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for index in 0..values.len() {
        let start = index.saturating_sub(2);
        let end = (index + 3).min(values.len());
        let window = &values[start..end];
        let sum: f32 = window.iter().sum();
        out.push(sum / window.len() as f32);
    }
    out
}

/// Two-threshold hysteresis: a run starts when `score >= onset` and stays
/// active while `score >= sustain`.
pub fn hysteresis_mask(scores: &[f32], onset: f32, sustain: f32) -> Vec<bool> {
    let mut mask = Vec::with_capacity(scores.len());
    let mut active = false;
    for score in scores {
        if active {
            active = *score >= sustain;
        } else {
            active = *score >= onset;
        }
        mask.push(active);
    }
    mask
}

/// Runs of `value` in `mask` as `(start, end_exclusive)` pairs.
fn runs_of(mask: &[bool], value: bool) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut index = 0;
    while index < mask.len() {
        if mask[index] == value {
            let start = index;
            while index < mask.len() && mask[index] == value {
                index += 1;
            }
            runs.push((start, index));
        } else {
            index += 1;
        }
    }
    runs
}

/// Fills false gaps of at most `max_gap_frames` frames that sit between
/// true runs. Edge gaps are left alone.
pub fn fill_short_gaps(mask: &mut [bool], max_gap_frames: usize) {
    if max_gap_frames == 0 {
        return;
    }
    for (start, end) in runs_of(mask, false) {
        let touches_edge = start == 0 || end == mask.len();
        if !touches_edge && end - start <= max_gap_frames {
            mask[start..end].fill(true);
        }
    }
}

/// Removes true runs shorter than `min_run_frames` (isolated clicks).
pub fn remove_short_runs(mask: &mut [bool], min_run_frames: usize) {
    if min_run_frames <= 1 {
        return;
    }
    for (start, end) in runs_of(mask, true) {
        if end - start < min_run_frames {
            mask[start..end].fill(false);
        }
    }
}

/// Extends every true run's end by up to `hangover_frames` (word-tail protection).
pub(crate) fn extend_run_ends(mask: &mut [bool], hangover_frames: usize) {
    if hangover_frames == 0 {
        return;
    }
    for (run_start, run_end) in runs_of(mask, true) {
        let _ = run_start;
        let extended = (run_end + hangover_frames).min(mask.len());
        mask[run_end..extended].fill(true);
    }
}

/// Cuts speech segments out of a boolean mask, padded on both sides and
/// clamped to the stream duration.
pub(crate) fn mask_to_segments(
    mask: &[bool],
    scores: &[f32],
    frame_ms: u32,
    pad_ms: u32,
) -> Vec<SpeechSegment> {
    let frame_ms_i64 = i64::from(frame_ms.max(1));
    let total_ms = mask.len() as i64 * frame_ms_i64;
    runs_of(mask, true)
        .into_iter()
        .map(|(start, end)| {
            let start_ms = (start as i64 * frame_ms_i64 - i64::from(pad_ms)).max(0);
            let end_ms = ((end as i64) * frame_ms_i64 + i64::from(pad_ms)).min(total_ms);
            let peak = scores
                .get(start..end)
                .and_then(|slice| slice.iter().copied().max_by(f32::total_cmp))
                .unwrap_or(0.0);
            SpeechSegment {
                start: TimeMs::new(start_ms),
                end: TimeMs::new(end_ms.max(start_ms)),
                peak_probability: Some(ConfidenceScore::clamped(peak)),
            }
        })
        .collect()
}

/// Runs the full finalization pipeline over extracted frame features.
///
/// The output's `scores` are the continuous pre-morphology activity
/// scores; `mask`/`segments` include hysteresis, click removal, short-gap
/// filling, hangover extension and padding from `config`.
pub(crate) fn finalize_features(features: &[FrameFeatures], config: &VadConfig) -> VadOutput {
    let frame_ms = config.frame_duration_ms;
    if features.is_empty() || frame_ms == 0 {
        return VadOutput {
            scores: Vec::new(),
            mask: Vec::new(),
            frame_duration_ms: frame_ms,
            segments: Vec::new(),
        };
    }

    // 1) Smooth the band log-energy (±2 frames ≈ ±40 ms at 20 ms frames).
    let log_energy: Vec<f32> = features.iter().map(|f| f.band_log_energy_db).collect();
    let smoothed = moving_average(&log_energy);

    // 2) Adaptive floor: per-2s-block 15th percentile, minimum over the
    //    ±4-block context (≈16 s window).
    let block_frames = frames_for_ms(FLOOR_BLOCK_MS, frame_ms).max(1);
    let block_floors: Vec<f32> = smoothed
        .chunks(block_frames)
        .map(percentile_floor)
        .collect();
    let floor_at = |frame_index: usize| -> f32 {
        let block = (frame_index / block_frames).min(block_floors.len() - 1);
        let lo = block.saturating_sub(FLOOR_CONTEXT_BLOCKS);
        let hi = (block + FLOOR_CONTEXT_BLOCKS).min(block_floors.len() - 1);
        block_floors[lo..=hi]
            .iter()
            .copied()
            .min_by(f32::total_cmp)
            .unwrap_or(0.0)
    };

    // 3) Continuous per-frame score in [0, 1].
    let scores: Vec<f32> = features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            let delta_db = (smoothed[index] - floor_at(index)).max(0.0);
            let energy_score = smoothstep(delta_db, 3.0, 12.0);
            let ratio_score = smoothstep(feature.band_ratio, 0.25, 0.55);
            let flat_score = 1.0 - smoothstep(feature.flatness, 0.35, 0.65);
            let zcr_score = 1.0 - smoothstep(feature.zcr, 0.18, 0.35);
            let score = energy_score
                * (0.15 + 0.85 * ratio_score)
                * (0.25 + 0.75 * flat_score)
                * (0.40 + 0.60 * zcr_score);
            score.clamp(0.0, 1.0)
        })
        .collect();

    // 4) Hysteresis + morphology. Order matters: clicks are removed before
    //    hangover extension, otherwise a 40 ms click (2 frames) would be
    //    stretched past the minimum-speech threshold and survive.
    let onset = (config.threshold + 0.18).min(0.85);
    let mut sustain = (config.threshold - 0.15).clamp(0.05, 0.80);
    if sustain >= onset {
        sustain = (onset - 0.05).max(0.0);
    }
    let mut mask = hysteresis_mask(&scores, onset, sustain);
    remove_short_runs(
        &mut mask,
        frames_for_ms(config.min_speech_duration_ms, frame_ms),
    );
    fill_short_gaps(
        &mut mask,
        frames_for_ms(config.min_silence_duration_ms, frame_ms),
    );
    extend_run_ends(&mut mask, frames_for_ms(HANGOVER_MS, frame_ms));

    let segments = mask_to_segments(&mask, &scores, frame_ms, config.speech_pad_ms);
    VadOutput {
        scores,
        mask,
        frame_duration_ms: frame_ms,
        segments,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TimeMs;

    fn noise_feature() -> FrameFeatures {
        FrameFeatures {
            band_log_energy_db: 0.0,
            band_ratio: 0.39,
            flatness: 0.60,
            zcr: 0.50,
        }
    }

    fn speech_feature() -> FrameFeatures {
        FrameFeatures {
            band_log_energy_db: 20.0,
            band_ratio: 0.80,
            flatness: 0.10,
            zcr: 0.08,
        }
    }

    #[test]
    fn hysteresis_onset_and_sustain() {
        let scores = [0.0, 0.9, 0.6, 0.4, 0.9, 0.0];
        assert_eq!(
            hysteresis_mask(&scores, 0.7, 0.5),
            vec![false, true, true, false, true, false]
        );
    }

    #[test]
    fn gap_filling_only_for_short_interior_gaps() {
        let mut mask = vec![true, false, false, true, false, false, false, true, false];
        fill_short_gaps(&mut mask, 2);
        assert_eq!(
            mask,
            vec![true, true, true, true, false, false, false, true, false]
        );
    }

    #[test]
    fn short_run_removal() {
        let mut mask = vec![false, true, true, false, true, true, true, true, false];
        remove_short_runs(&mut mask, 3);
        assert_eq!(
            mask,
            vec![false, false, false, false, true, true, true, true, false]
        );
    }

    #[test]
    fn hangover_extends_run_ends() {
        let mut mask = vec![true, true, false, false, true];
        extend_run_ends(&mut mask, 2);
        assert_eq!(mask, vec![true, true, true, true, true]);
    }

    #[test]
    fn finalize_detects_burst_with_floor_and_hangover_bounds() {
        // 500 frames: noise everywhere, speech features on frames 100..200.
        let mut features = vec![noise_feature(); 500];
        for feature in &mut features[100..200] {
            *feature = speech_feature();
        }
        let output = finalize_features(&features, &VadConfig::standard());
        assert_eq!(output.scores.len(), 500);
        assert!(
            output.scores[10] < 0.2,
            "noise scores low: {}",
            output.scores[10]
        );
        assert!(
            output.scores[150] > 0.6,
            "speech scores high: {}",
            output.scores[150]
        );
        assert_eq!(output.segments.len(), 1);
        // Start: frame 100 * 20 ms - 50 ms pad = 1950 ms.
        assert_eq!(output.segments[0].start, TimeMs::new(1_950));
        // End: last active frame is 199; run end 200*20 ms + 140 ms
        // hangover + 50 ms pad = 4190 ms.
        assert_eq!(output.segments[0].end, TimeMs::new(4_190));
    }

    #[test]
    fn finalize_constant_features_score_near_zero() {
        // A constant signal sits exactly at its own adaptive floor.
        let features = vec![speech_feature(); 300];
        let output = finalize_features(&features, &VadConfig::standard());
        let max_score = output
            .scores
            .iter()
            .copied()
            .max_by(f32::total_cmp)
            .unwrap_or(0.0);
        assert!(
            max_score < 0.05,
            "constant features must not score, got {max_score}"
        );
        assert!(output.segments.is_empty());
    }

    #[test]
    fn finalize_empty_input() {
        let output = finalize_features(&[], &VadConfig::standard());
        assert!(output.scores.is_empty());
        assert!(output.mask.is_empty());
        assert!(output.segments.is_empty());
        assert_eq!(output.frame_duration_ms, 20);
    }
}
