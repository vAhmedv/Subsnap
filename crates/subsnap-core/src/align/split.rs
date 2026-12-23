//! Piecewise (split) alignment via candidate offsets + Viterbi DP.
//!
//! Method:
//!
//! 1. **Candidate discovery** — overlapping dialogue windows (~14 events,
//!    50% step; smaller for short files) are correlated against the audio
//!    (one prepared audio FFT reused). Window peaks plus the global peak
//!    are clustered within ±150 ms into at most [`MAX_CANDIDATES`] offsets.
//! 2. **Event-level DP (Viterbi)** — state `(event, candidate offset)`;
//!    emission rewards shifted dialogue coverage of the VAD scores above
//!    the audio mean (chance level), with out-of-range parts penalized.
//!    Staying at the same offset is free; switching costs
//!    [`SPLIT_PENALTY`] and is forbidden below [`MIN_SWITCH_MS`] offset
//!    difference (anti-over-segmentation).
//! 3. **Cleanup + refinement** — tiny segments (< 4 events or < 15 s) merge
//!    into a neighbour; each surviving segment's offset is re-refined with
//!    a local FFT correlation (parabolic peak) over only its own events.
//! 4. **Boundaries** — between consecutive segments sits the midpoint
//!    between the previous segment's last dialogue end and the next one's
//!    first dialogue start (original timeline), so nearby signs inherit
//!    the correct block cleanly via [`SyncModel::Piecewise`] semantics.
//!
//! Confidence fuses segment-weighted excess overlap with per-segment
//! local peak quality and a mild complexity factor (see
//! [`piecewise_confidence`]). Unrelated subtitles cannot buy a high score
//! by over-splitting: transitions are penalized and evidence-gated.

use super::confidence::{evidence_factor, excess_overlap, peak_separation};
use super::correlation::{CorrelationCurve, PreparedAudio};
use super::engine::{build_patches, build_stats, AlignConfig};
use super::raster::rasterize_events;
use super::AlignResult;
use crate::error::{Result, SubsnapError};
use crate::types::{
    ConfidenceScore, DialogueEvent, PiecewiseSegment, SpeechSegment, SyncModel, TimeMs,
};

/// Penalty subtracted from the DP score on every offset switch.
/// Calibrated so a genuine mid-file jump (many events gaining ~1 emission
/// point each) still wins, while short noise excursions cannot pay it back.
pub const SPLIT_PENALTY: f32 = 1.5;
/// Minimum offset difference allowed for a switch (ms).
pub const MIN_SWITCH_MS: i64 = 250;
/// Candidate clustering tolerance (ms).
pub const CLUSTER_TOLERANCE_MS: i64 = 150;
/// Maximum number of candidate offsets kept.
pub const MAX_CANDIDATES: usize = 16;
/// Default correlation window size in dialogue events (large files).
pub const DEFAULT_WINDOW_EVENTS: usize = 14;
/// Segments with fewer events than this are merged into a neighbour.
pub const MIN_SEGMENT_EVENTS: usize = 4;
/// Segments shorter than this (ms) are merged into a neighbour.
pub const MIN_SEGMENT_MS: i64 = 15_000;

/// Clusters candidate offsets: sorted offsets within
/// [`CLUSTER_TOLERANCE_MS`] of the cluster anchor merge into one candidate
/// (median), capped at [`MAX_CANDIDATES`] by cluster weight.
pub(crate) fn cluster_offsets(offsets_with_weight: &[(i64, usize)]) -> Vec<i64> {
    if offsets_with_weight.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(i64, usize)> = offsets_with_weight.to_vec();
    sorted.sort_by_key(|&(offset, _)| offset);

    let mut clusters: Vec<(i64, usize, Vec<i64>)> = Vec::new(); // (anchor, weight, members)
    for (offset, weight) in sorted {
        match clusters.last_mut() {
            Some((anchor, total_weight, members)) if offset - *anchor <= CLUSTER_TOLERANCE_MS => {
                *total_weight += weight;
                members.push(offset);
            }
            _ => clusters.push((offset, weight, vec![offset])),
        }
    }

    let mut representatives: Vec<(i64, usize)> = clusters
        .iter()
        .map(|(_, weight, members)| {
            let sorted_members = {
                let mut copy = members.clone();
                copy.sort_unstable();
                copy
            };
            (sorted_members[sorted_members.len() / 2], *weight)
        })
        .collect();
    if representatives.len() > MAX_CANDIDATES {
        representatives.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        representatives.truncate(MAX_CANDIDATES);
    }
    representatives.sort_by_key(|&(offset, _)| offset);
    representatives
        .into_iter()
        .map(|(offset, _)| offset)
        .collect()
}

/// Overlapping window start indices for `window` events with 50% step.
/// For very long files the step grows so the number of correlated windows
/// stays bounded (~48): candidate discovery only needs offset proposals,
/// and each window correlation costs an FFT over the whole audio.
fn window_starts(event_count: usize, window: usize) -> Vec<usize> {
    if event_count == 0 || window == 0 {
        return Vec::new();
    }
    if event_count <= window {
        return vec![0];
    }
    let step = (window / 2).max(1).max(event_count.div_ceil(32));
    let mut starts: Vec<usize> = (0..=event_count - window).step_by(step).collect();
    let last = event_count - window;
    if starts.last() != Some(&last) {
        starts.push(last);
    }
    starts
}

/// Emission score of placing `event` at `offset_ms` over the audio scores:
/// coverage-weighted `(score - audio_mean)`, normalized by the event's
/// full frame coverage, minus a penalty for the out-of-range fraction.
fn emission(
    event: &DialogueEvent,
    offset_ms: i64,
    audio_scores: &[f32],
    audio_mean: f32,
    frame_ms: u32,
) -> f32 {
    let frame_ms_f = frame_ms as f64;
    let start = (event.start.as_millis() + offset_ms) as f64;
    let end = (event.end.as_millis() + offset_ms) as f64;
    let total_coverage = ((end - start) / frame_ms_f).max(0.0);
    if total_coverage <= 0.0 {
        return -1.0;
    }
    let first_frame = (start / frame_ms_f).floor() as i64;
    let last_frame = (end / frame_ms_f).ceil() as i64 - 1;
    let mut weighted_sum = 0.0f32;
    let mut in_coverage = 0.0f32;
    for frame in first_frame..=last_frame {
        let frame_start = frame as f64 * frame_ms_f;
        let frame_end = frame_start + frame_ms_f;
        let overlap = end.min(frame_end) - start.max(frame_start);
        let coverage = (overlap / frame_ms_f).clamp(0.0, 1.0) as f32;
        if coverage <= 0.0 {
            continue;
        }
        if frame >= 0 && (frame as usize) < audio_scores.len() {
            weighted_sum += coverage * (audio_scores[frame as usize] - audio_mean);
            in_coverage += coverage;
        }
    }
    let total = total_coverage as f32;
    weighted_sum / total - (1.0 - in_coverage / total)
}

/// Runs of equal candidate index in the label sequence.
fn label_runs(labels: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut index = 0;
    while index < labels.len() {
        let candidate = labels[index];
        let start = index;
        while index < labels.len() && labels[index] == candidate {
            index += 1;
        }
        runs.push((start, index, candidate));
    }
    runs
}

/// Merges tiny *interior* segments into a neighbour until none qualify
/// (or one remains). First/last segments are never merged away: they are
/// the file's head/tail blocks, and in short clips even a genuine half can
/// span less than [`MIN_SEGMENT_MS`] of dialogue time.
fn cleanup_runs(labels: &mut [usize], dialogue: &[DialogueEvent]) {
    if labels.len() < 12 {
        return; // very short files keep their segmentation as-is
    }
    loop {
        let runs = label_runs(labels);
        if runs.len() <= 2 {
            return;
        }
        let small_position = (1..runs.len() - 1).find(|&position| {
            let (start, end, _) = runs[position];
            let span_ms = dialogue[end - 1].end.as_millis() - dialogue[start].start.as_millis();
            end - start < MIN_SEGMENT_EVENTS || span_ms < MIN_SEGMENT_MS
        });
        let Some(position) = small_position else {
            return;
        };
        let (start, end, _) = runs[position];
        let target_candidate = if position > 0 {
            runs[position - 1].2
        } else {
            runs[position + 1].2
        };
        labels[start..end].fill(target_candidate);
    }
}

/// Best offset (ms) for one dialogue window via *local* correlation:
/// the window raster (cropped to its own span) is correlated against the
/// audio slice `[window_start - max_offset, window_end + max_offset]`,
/// keeping FFT sizes proportional to the search neighbourhood instead of
/// the whole file (matters on 2+ hour media).
fn window_peak_offset(
    window_events: &[DialogueEvent],
    audio_scores: &[f32],
    frame_ms: u32,
    max_offset_ms: i64,
) -> i64 {
    let window_start_ms = window_events
        .first()
        .map(|e| e.start.as_millis())
        .unwrap_or(0);
    let window_end_ms = window_events.last().map(|e| e.end.as_millis()).unwrap_or(0);
    let frame_ms_i64 = i64::from(frame_ms);
    let slice_start_frame = ((window_start_ms - max_offset_ms).div_euclid(frame_ms_i64))
        .clamp(0, audio_scores.len() as i64) as usize;
    let slice_end_frame = ((window_end_ms + max_offset_ms).div_euclid(frame_ms_i64) + 1)
        .clamp(slice_start_frame as i64, audio_scores.len() as i64)
        as usize;
    let slice = &audio_scores[slice_start_frame..slice_end_frame];

    let cropped: Vec<DialogueEvent> = window_events
        .iter()
        .map(|event| {
            let mut cropped_event = event.clone();
            cropped_event.start = TimeMs::new((event.start.as_millis() - window_start_ms).max(0));
            cropped_event.end = TimeMs::new((event.end.as_millis() - window_start_ms).max(0));
            cropped_event
        })
        .collect();
    let raster = rasterize_events(&cropped, frame_ms, 1.0);
    let max_lag_frames = max_offset_ms.max(0) / frame_ms_i64;
    let prepared = PreparedAudio::new(slice, raster.len(), max_lag_frames);
    let curve = prepared.correlate(&raster);

    // Local lag -> global offset: slice frame 0 sits at
    // slice_start_frame * frame_ms on the audio timeline, and raster time
    // 0 sits at window_start_ms on the subtitle timeline.
    slice_start_frame as i64 * frame_ms_i64 - window_start_ms
        + curve.offset_ms(frame_ms).as_millis()
}

/// Runs the piecewise alignment. See the module documentation for the method.
///
/// # Errors
///
/// Returns [`SubsnapError::Alignment`] with no dialogue events or no audio
/// scores, and [`SubsnapError::InvalidArgument`] for a zero frame duration.
pub(crate) fn align_piecewise(
    config: &AlignConfig,
    events: &[DialogueEvent],
    audio_scores: &[f32],
    vad_mask: &[bool],
    speech_segments: &[SpeechSegment],
    _min_confidence: ConfidenceScore,
) -> Result<AlignResult> {
    let frame_ms = config.frame_duration_ms;
    if frame_ms == 0 {
        return Err(SubsnapError::InvalidArgument {
            reason: "align frame_duration_ms must be non-zero".to_string(),
        });
    }
    let mut dialogue: Vec<DialogueEvent> = events
        .iter()
        .filter(|event| event.kind.is_alignable())
        .cloned()
        .collect();
    dialogue.sort_by_key(|event| (event.start, event.end));
    if dialogue.is_empty() {
        return Err(SubsnapError::Alignment {
            reason: "no dialogue events to align".to_string(),
        });
    }
    if audio_scores.is_empty() {
        return Err(SubsnapError::Alignment {
            reason: "no audio/VAD scores to align against".to_string(),
        });
    }

    let max_lag_frames = config.max_offset_ms.max(0) / i64::from(frame_ms);
    let prepared = PreparedAudio::new(audio_scores, audio_scores.len(), max_lag_frames);

    // --- 1. Candidate discovery -------------------------------------------
    let mut weighted_offsets: Vec<(i64, usize)> = Vec::new();
    let window = if dialogue.len() < 2 * DEFAULT_WINDOW_EVENTS {
        (dialogue.len() / 2).max(3)
    } else {
        DEFAULT_WINDOW_EVENTS
    };
    for start in window_starts(dialogue.len(), window) {
        let end = (start + window).min(dialogue.len());
        let offset = window_peak_offset(
            &dialogue[start..end],
            audio_scores,
            frame_ms,
            config.max_offset_ms,
        );
        weighted_offsets.push((offset, 1));
    }
    let global_raster = rasterize_events(&dialogue, frame_ms, 1.0);
    let global_curve = prepared.correlate(&global_raster);
    weighted_offsets.push((global_curve.offset_ms(frame_ms).as_millis(), 2));

    let candidates = cluster_offsets(&weighted_offsets);
    if candidates.is_empty() {
        return Err(SubsnapError::Alignment {
            reason: "no candidate offsets found".to_string(),
        });
    }

    // --- 2. Viterbi DP ------------------------------------------------------
    let audio_mean = audio_scores.iter().sum::<f32>() / audio_scores.len() as f32;
    let event_count = dialogue.len();
    let candidate_count = candidates.len();
    let mut emissions = vec![vec![0.0f32; candidate_count]; event_count];
    for (index, event) in dialogue.iter().enumerate() {
        for (candidate_index, offset) in candidates.iter().enumerate() {
            emissions[index][candidate_index] =
                emission(event, *offset, audio_scores, audio_mean, frame_ms);
        }
    }

    let mut dp = vec![vec![f32::NEG_INFINITY; candidate_count]; event_count];
    let mut parent = vec![vec![-1i32; candidate_count]; event_count];
    for (candidate_index, _) in candidates.iter().enumerate() {
        dp[0][candidate_index] = emissions[0][candidate_index];
    }
    for index in 1..event_count {
        for candidate_index in 0..candidate_count {
            let mut best = dp[index - 1][candidate_index]; // stay: free
            let mut best_prev = candidate_index as i32;
            for previous in 0..candidate_count {
                if previous == candidate_index {
                    continue;
                }
                if (candidates[candidate_index] - candidates[previous]).abs() < MIN_SWITCH_MS {
                    continue; // forbidden micro-switch
                }
                let value = dp[index - 1][previous] - SPLIT_PENALTY;
                if value > best {
                    best = value;
                    best_prev = previous as i32;
                }
            }
            dp[index][candidate_index] = best + emissions[index][candidate_index];
            parent[index][candidate_index] = best_prev;
        }
    }

    let mut labels = vec![0usize; event_count];
    let mut state = (0..candidate_count)
        .max_by(|&a, &b| dp[event_count - 1][a].total_cmp(&dp[event_count - 1][b]))
        .unwrap_or(0);
    for index in (0..event_count).rev() {
        labels[index] = state;
        if index > 0 {
            let prev = parent[index][state];
            state = if prev >= 0 { prev as usize } else { state };
        }
    }

    // --- 3. Cleanup + local refinement --------------------------------------
    cleanup_runs(&mut labels, &dialogue);
    let runs = label_runs(&labels);

    let overall_end_ms = events
        .iter()
        .map(|event| event.end.as_millis())
        .max()
        .unwrap_or(0)
        .max(
            dialogue
                .last()
                .map(|event| event.end.as_millis())
                .unwrap_or(0),
        );

    let mut refined_segments: Vec<PiecewiseSegment> = Vec::with_capacity(runs.len());
    let mut segment_quality: Vec<f32> = Vec::with_capacity(runs.len());
    for (run_index, &(start, end, _candidate)) in runs.iter().enumerate() {
        let raster = rasterize_events(&dialogue[start..end], frame_ms, 1.0);
        let curve: CorrelationCurve = prepared.correlate(&raster);
        let refined_offset = curve.offset_ms(frame_ms).as_millis();
        // Local-normalized peak quality: the curve's normalized peak uses
        // the whole-file audio norm, which unfairly shrinks short segments.
        // Renormalize by the audio norm over this segment's shifted span.
        let sub_mean = raster.iter().sum::<f32>() / raster.len().max(1) as f32;
        let sub_norm = raster
            .iter()
            .map(|value| (value - sub_mean) * (value - sub_mean))
            .sum::<f32>()
            .sqrt();
        let span_start_ms = dialogue[start].start.as_millis() + refined_offset;
        let span_end_ms = dialogue[end - 1].end.as_millis() + refined_offset;
        let frame_from = (span_start_ms.div_euclid(i64::from(frame_ms)))
            .clamp(0, audio_scores.len() as i64) as usize;
        let frame_to = (span_end_ms.div_euclid(i64::from(frame_ms)))
            .clamp(0, audio_scores.len() as i64) as usize;
        let local_norm = audio_scores[frame_from..frame_to.max(frame_from)]
            .iter()
            .map(|value| (value - audio_mean) * (value - audio_mean))
            .sum::<f32>()
            .sqrt();
        let denominator = local_norm * sub_norm;
        let local_quality = if denominator > 0.0 {
            curve.peak_value / denominator
        } else {
            0.0
        };
        // Discount segments whose local curve is ambiguous (a rival peak
        // outside the main lobe nearly as tall as the chosen peak).
        let separation = peak_separation(&curve, frame_ms);
        segment_quality.push(local_quality.clamp(0.0, 1.0) * (0.6 + 0.4 * separation));

        let orig_start = if run_index == 0 {
            TimeMs::ZERO
        } else {
            let prev_end = dialogue[runs[run_index - 1].1 - 1].end.as_millis();
            let this_start = dialogue[start].start.as_millis();
            TimeMs::new((prev_end + this_start) / 2)
        };
        let orig_end = if run_index + 1 < runs.len() {
            let this_end = dialogue[end - 1].end.as_millis();
            let next_start = dialogue[runs[run_index + 1].0].start.as_millis();
            TimeMs::new((this_end + next_start) / 2)
        } else {
            TimeMs::new(overall_end_ms)
        };
        refined_segments.push(PiecewiseSegment {
            orig_start,
            orig_end,
            scale: 1.0,
            offset_ms: refined_offset,
        });
    }

    let model = SyncModel::Piecewise {
        segments: refined_segments.clone(),
    };
    let support = labels
        .iter()
        .enumerate()
        .filter(|&(index, candidate)| emissions[index][*candidate] > 0.0)
        .count() as f32
        / labels.len().max(1) as f32;
    // Calibrated piecewise confidence: excess overlap and per-segment
    // local peak quality, mildly penalized per extra segment and
    // evidence-gated. `support` (fraction of events with positive emission
    // at their assigned offset) exposes DP overfitting on unrelated subs.
    let excess = excess_overlap(&dialogue, &model, audio_scores, frame_ms);
    let quality = if segment_quality.is_empty() {
        0.0
    } else {
        segment_quality.iter().sum::<f32>() / segment_quality.len() as f32
    };
    let complexity = 0.94f32.powi((refined_segments.len().saturating_sub(1)) as i32);
    let dialogue_ms: i64 = dialogue
        .iter()
        .map(|event| (event.end.as_millis() - event.start.as_millis()).max(0))
        .sum();
    let audio_speech_frames = vad_mask.iter().filter(|active| **active).count();
    let evidence = evidence_factor(dialogue.len(), dialogue_ms, audio_speech_frames, frame_ms);
    let mut confidence_value =
        (0.45 * excess + 0.35 * quality.clamp(0.0, 1.0) + 0.20 * support.clamp(0.0, 1.0))
            * complexity
            * (0.25 + 0.75 * evidence);
    if dialogue.len() < 3 {
        confidence_value = confidence_value.min(0.45);
    }
    let confidence = ConfidenceScore::clamped(confidence_value);
    let patches = build_patches(events, &model);
    let dialogue_refs: Vec<&DialogueEvent> = dialogue.iter().collect();
    let stats = build_stats(events, &dialogue_refs, speech_segments, &model);

    Ok(AlignResult {
        model,
        confidence,
        patches,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::AlignMode;
    use crate::subtitle::EventKind;
    use crate::types::ByteSpan;

    struct Lcg(u32);

    impl Lcg {
        fn new(seed: u32) -> Self {
            Self(seed.max(1))
        }

        fn next_unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / 16_777_216.0
        }
    }

    fn event_at(index: usize, kind: EventKind, start: i64, end: i64) -> DialogueEvent {
        DialogueEvent {
            index,
            kind,
            start: TimeMs::new(start),
            end: TimeMs::new(end),
            start_span: ByteSpan::new(0, 0),
            end_span: ByteSpan::new(0, 0),
            text: String::new(),
        }
    }

    fn audio_scores(total_ms: i64, intervals_ms: &[(i64, i64)]) -> Vec<f32> {
        let frames = (total_ms / 20) as usize;
        let mut scores = vec![0.0f32; frames];
        for &(start, end) in intervals_ms {
            let from = (start / 20).max(0) as usize;
            let to = ((end / 20) as usize).min(frames);
            for frame in &mut scores[from..to] {
                *frame = 1.0;
            }
        }
        scores
    }

    fn segments_of(intervals_ms: &[(i64, i64)]) -> Vec<SpeechSegment> {
        intervals_ms
            .iter()
            .map(|&(start, end)| SpeechSegment {
                start: TimeMs::new(start),
                end: TimeMs::new(end),
                peak_probability: Some(ConfidenceScore::clamped(0.9)),
            })
            .collect()
    }

    /// Irregular dialogue intervals inside each zone of `zones` (sub timeline).
    fn zoned_dialogues(zones: &[(i64, i64)], seed: u32) -> Vec<(i64, i64)> {
        let mut rng = Lcg::new(seed);
        let mut intervals = Vec::new();
        for &(zone_start, zone_end) in zones {
            let mut t = zone_start + 1_000;
            while t + 1_800 < zone_end {
                let duration = 1_800 + (rng.next_unit() * 1_400.0) as i64;
                intervals.push((t, (t + duration).min(zone_end - 500)));
                t += duration + 1_200 + (rng.next_unit() * 1_600.0) as i64;
            }
        }
        intervals
    }

    /// Maps subtitle intervals through per-zone offsets into audio intervals.
    fn apply_zone_offsets(
        sub_intervals: &[(i64, i64)],
        zones_with_offsets: &[(i64, i64, i64)], // (zone_start, zone_end, offset)
    ) -> Vec<(i64, i64)> {
        sub_intervals
            .iter()
            .map(|&(start, end)| {
                let offset = zones_with_offsets
                    .iter()
                    .find(|&&(zs, ze, _)| start >= zs && end <= ze)
                    .map(|&(_, _, off)| off)
                    .unwrap_or(0);
                (start + offset, end + offset)
            })
            .collect()
    }

    fn run_split(
        events: &[DialogueEvent],
        audio_intervals: &[(i64, i64)],
        total_ms: i64,
        mode: AlignMode,
    ) -> AlignResult {
        let scores = audio_scores(total_ms, audio_intervals);
        let mask: Vec<bool> = scores.iter().map(|s| *s > 0.5).collect();
        let aligner = super::super::engine::CorrelationAligner::default();
        crate::align::Aligner::align(
            &aligner,
            events,
            &segments_of(audio_intervals),
            mode,
            ConfidenceScore::clamped(0.7),
        )
        .unwrap_or_else(|error| {
            // Trait adapter uses segments; for exact score-series behaviour
            // fall through to the score-based entry point in the test.
            let _ = error;
            aligner
                .align_scores(
                    events,
                    &scores,
                    &mask,
                    &segments_of(audio_intervals),
                    mode,
                    ConfidenceScore::clamped(0.7),
                )
                .unwrap()
        })
    }

    fn piecewise_offsets(result: &AlignResult) -> Vec<i64> {
        match &result.model {
            SyncModel::Piecewise { segments } => segments.iter().map(|s| s.offset_ms).collect(),
            other => panic!("expected Piecewise model, got {other:?}"),
        }
    }

    #[test]
    fn cluster_offsets_merges_close_values() {
        let clustered = cluster_offsets(&[(1_000, 1), (1_100, 1), (2_600, 1), (2_750, 2)]);
        assert_eq!(clustered.len(), 2);
        assert!((clustered[0] - 1_000).abs() <= 150);
        assert!((clustered[1] - 2_600).abs() <= 300);
        assert!(cluster_offsets(&[]).is_empty());
    }

    #[test]
    fn two_piece_split_with_inserted_segment() {
        // Subtitle timeline zones: [0,90s) offset +1200, [90s,180s) +7700
        // (a 6.5 s ad insert in the audio at the midpoint).
        let zones = [(0, 90_000), (90_000, 180_000)];
        let with_offsets = [(0, 90_000, 1_200), (90_000, 180_000, 7_700)];
        let sub = zoned_dialogues(&zones, 0xA11CE);
        let audio = apply_zone_offsets(&sub, &with_offsets);
        let events: Vec<DialogueEvent> = sub
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();

        for mode in [AlignMode::PiecewiseSplit, AlignMode::Auto] {
            let result = run_split(&events, &audio, 190_000, mode);
            let offsets = piecewise_offsets(&result);
            assert_eq!(offsets.len(), 2, "{mode:?}: {offsets:?}");
            assert!(
                (offsets[0] - 1_200).abs() <= 30,
                "{mode:?} first {}",
                offsets[0]
            );
            assert!(
                (offsets[1] - 7_700).abs() <= 30,
                "{mode:?} second {}",
                offsets[1]
            );
            assert!(
                result.confidence.get() >= 0.75,
                "{mode:?}: confidence {}",
                result.confidence.get()
            );
            eprintln!(
                "two-piece {mode:?}: offsets={offsets:?} conf={:.3}",
                result.confidence.get()
            );
        }
    }

    #[test]
    fn three_piece_split() {
        let zones = [(0, 60_000), (60_000, 120_000), (120_000, 175_000)];
        let with_offsets = [
            (0, 60_000, -1_000),
            (60_000, 120_000, 2_500),
            (120_000, 175_000, 5_800),
        ];
        let sub = zoned_dialogues(&zones, 0xB0B);
        let audio = apply_zone_offsets(&sub, &with_offsets);
        let events: Vec<DialogueEvent> = sub
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();

        let result = run_split(&events, &audio, 185_000, AlignMode::PiecewiseSplit);
        let offsets = piecewise_offsets(&result);
        assert_eq!(offsets.len(), 3, "{offsets:?}");
        for (actual, expected) in offsets.iter().zip([-1_000, 2_500, 5_800]) {
            assert!(
                (actual - expected).abs() <= 30,
                "offset {actual} vs expected {expected}"
            );
        }
        eprintln!(
            "three-piece: offsets={offsets:?} conf={:.3}",
            result.confidence.get()
        );
        assert!(
            result.confidence.get() >= 0.75,
            "three-piece confidence {} below 0.75",
            result.confidence.get()
        );
    }

    #[test]
    fn clean_constant_file_auto_stays_constant() {
        let zones = [(0, 120_000)];
        let sub = zoned_dialogues(&zones, 0xC0);
        let audio = apply_zone_offsets(&sub, &[(0, 120_000, 2_000)]);
        let events: Vec<DialogueEvent> = sub
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();
        let result = run_split(&events, &audio, 125_000, AlignMode::Auto);
        assert!(
            matches!(result.model, SyncModel::Constant { .. }),
            "Auto must not split a clean constant file: {:?}",
            result.model
        );
    }

    #[test]
    fn unrelated_subtitles_piecewise_stays_below_gate() {
        let zones = [(0, 120_000)];
        let audio_sub = zoned_dialogues(&zones, 0xA1);
        let audio = apply_zone_offsets(&audio_sub, &[(0, 120_000, 1_500)]);
        let wrong = zoned_dialogues(&zones, 0xD15E);
        let events: Vec<DialogueEvent> = wrong
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();
        let result = run_split(&events, &audio, 125_000, AlignMode::PiecewiseSplit);
        eprintln!(
            "wrong-section piecewise conf={:.3}",
            result.confidence.get()
        );
        assert!(
            result.confidence.get() < 0.55,
            "unrelated piecewise scored {} (must fail closed)",
            result.confidence.get()
        );
    }

    #[test]
    fn signs_inherit_their_blocks_offset() {
        let zones = [(0, 90_000), (90_000, 180_000)];
        let with_offsets = [(0, 90_000, 1_200), (90_000, 180_000, 7_700)];
        let sub = zoned_dialogues(&zones, 0xA11CE);
        let audio = apply_zone_offsets(&sub, &with_offsets);
        let mut events: Vec<DialogueEvent> = sub
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();
        let first_sign = sub.len();
        events.push(event_at(
            first_sign,
            EventKind::SignOrEffect,
            30_000,
            32_000,
        ));
        events.push(event_at(
            first_sign + 1,
            EventKind::SignOrEffect,
            130_000,
            132_000,
        ));

        let result = run_split(&events, &audio, 190_000, AlignMode::PiecewiseSplit);
        let model = &result.model;
        let sign1_shift = model.apply(TimeMs::new(30_000)).as_millis() - 30_000;
        let sign2_shift = model.apply(TimeMs::new(130_000)).as_millis() - 130_000;
        assert!(
            (sign1_shift - 1_200).abs() <= 30,
            "first-half sign shift {sign1_shift}"
        );
        assert!(
            (sign2_shift - 7_700).abs() <= 30,
            "second-half sign shift {sign2_shift}"
        );
    }

    #[test]
    fn shuffled_event_order_still_aligns() {
        // Fansub files are often NOT chronological (grouped by style/layer).
        // Reversing the event list must not change the fit: windows, DP and
        // boundaries operate on the chronologically sorted view, while the
        // original spans (used for patches) stay untouched.
        let zones = [(0, 90_000), (90_000, 180_000)];
        let with_offsets = [(0, 90_000, 1_200), (90_000, 180_000, 7_700)];
        let sub = zoned_dialogues(&zones, 0xA11CE);
        let audio = apply_zone_offsets(&sub, &with_offsets);
        let mut events: Vec<DialogueEvent> = sub
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();
        events.reverse(); // worst-case shuffled order

        let result = run_split(&events, &audio, 190_000, AlignMode::PiecewiseSplit);
        let offsets = piecewise_offsets(&result);
        assert_eq!(offsets.len(), 2, "{offsets:?}");
        assert!((offsets[0] - 1_200).abs() <= 30, "first {}", offsets[0]);
        assert!((offsets[1] - 7_700).abs() <= 30, "second {}", offsets[1]);
    }

    #[test]
    fn long_media_stress_piecewise_2h30() {
        // 2.5 h synthetic: 450_000 frames, ~1500 dialogues, one mid cut.
        let started = std::time::Instant::now();
        let zones = [(0, 4_500_000), (4_500_000, 9_000_000)];
        let with_offsets = [(0, 4_500_000, 1_000), (4_500_000, 9_000_000, 6_000)];
        let sub = zoned_dialogues(&zones, 0x5EED);
        assert!(
            sub.len() > 1_000,
            "stress fixture should have >1000 dialogues, got {}",
            sub.len()
        );
        let audio = apply_zone_offsets(&sub, &with_offsets);
        let events: Vec<DialogueEvent> = sub
            .iter()
            .enumerate()
            .map(|(i, &(s, e))| event_at(i, EventKind::Dialogue, s, e))
            .collect();

        let result = run_split(&events, &audio, 9_010_000, AlignMode::PiecewiseSplit);
        let offsets = piecewise_offsets(&result);
        assert_eq!(offsets.len(), 2, "{offsets:?}");
        assert!((offsets[0] - 1_000).abs() <= 30, "first {}", offsets[0]);
        assert!((offsets[1] - 6_000).abs() <= 30, "second {}", offsets[1]);
        assert!(
            result.confidence.get() >= 0.7,
            "stress confidence {}",
            result.confidence.get()
        );
        eprintln!(
            "stress piecewise: {} dialogues, offsets={offsets:?}, conf={:.3}, elapsed={:?}",
            sub.len(),
            result.confidence.get(),
            started.elapsed()
        );
    }
}
