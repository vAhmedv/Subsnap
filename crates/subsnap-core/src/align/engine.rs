//! Correlation aligner: constant offset and standard FPS-drift fitting.
//!
//! [`CorrelationAligner`] rasterizes the dialogue events under each
//! candidate [`SyncModel`] scale, correlates against the VAD activity with
//! a single precomputed audio FFT, and picks the best hypothesis:
//!
//! * `Constant` — only `scale = 1.0`.
//! * `LinearFps` — the seven standard broadcast/cinema ratio hypotheses;
//!   the highest normalized peak wins (scale 1.0 is a valid result).
//! * `Auto` — constant by default; an FPS hypothesis must *both* produce
//!   at least [`MIN_FPS_DRIFT_MS`] of drift across the dialogue span *and*
//!   beat the scale-1.0 normalized peak by [`MIN_FPS_IMPROVEMENT`] relative
//!   — the anti-overfitting gate. A piecewise fit (see [`super::split`]) may
//!   replace the global winner only when it has >= 2 segments with >= 250 ms
//!   neighbouring jumps and clearly higher excess overlap.
//! * `PiecewiseSplit` — delegated to [`super::split`] (Phase 4 DP engine).
//!
//! Confidence is delegated to [`super::confidence`]; byte patches are built
//! for every movable event (dialogue + signs/effects), never for comments.

use super::confidence::compute_confidence;
use super::correlation::{CorrelationCurve, PreparedAudio};
use super::raster::{rasterize_events, rasterize_segments};
use super::{AlignMode, AlignResult, AlignStats, Aligner};
use crate::error::{Result, SubsnapError};
use crate::subtitle::{EventKind, SubtitlePatch};
use crate::types::{ConfidenceScore, DialogueEvent, SpeechSegment, SyncModel, TimeMs};

/// Standard FPS conversion hypotheses (subtitle-time → audio-time scales).
pub const STANDARD_FPS_SCALES: [f64; 7] = [
    1.0,
    24.0 / (24_000.0 / 1001.0),
    (24_000.0 / 1001.0) / 24.0,
    25.0 / (24_000.0 / 1001.0),
    (24_000.0 / 1001.0) / 25.0,
    25.0 / 24.0,
    24.0 / 25.0,
];

/// Minimum total drift (ms) an FPS hypothesis must induce across the
/// subtitle dialogue span before `Auto` may select it.
pub const MIN_FPS_DRIFT_MS: f64 = 250.0;

/// Minimum relative improvement over the scale-1.0 normalized peak that an
/// FPS hypothesis must achieve in `Auto` mode.
pub const MIN_FPS_IMPROVEMENT: f32 = 0.08;

/// Tunables for [`CorrelationAligner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AlignConfig {
    /// Maximum absolute offset searched, in milliseconds (default ±10 min).
    pub max_offset_ms: i64,
    /// Frame grid the activity vectors live on (default 20 ms).
    pub frame_duration_ms: u32,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            max_offset_ms: 600_000,
            frame_duration_ms: 20,
        }
    }
}

/// One scored hypothesis: a scale plus its correlation outcome.
struct Candidate {
    scale: f64,
    curve: CorrelationCurve,
}

impl Candidate {
    fn offset_ms(&self, frame_ms: u32) -> i64 {
        self.curve.offset_ms(frame_ms).as_millis()
    }

    fn model(&self, frame_ms: u32) -> SyncModel {
        let offset_ms = self.offset_ms(frame_ms);
        if self.scale == 1.0 {
            SyncModel::Constant { offset_ms }
        } else {
            SyncModel::Linear {
                scale: self.scale,
                offset_ms,
            }
        }
    }
}

/// FFT cross-correlation aligner (Constant / LinearFps / Auto).
#[derive(Debug, Clone, Copy)]
pub struct CorrelationAligner {
    config: AlignConfig,
}

impl Default for CorrelationAligner {
    fn default() -> Self {
        Self::new(AlignConfig::default())
    }
}

impl CorrelationAligner {
    /// Creates an aligner with `config`.
    pub const fn new(config: AlignConfig) -> Self {
        Self { config }
    }

    /// The configuration in use.
    pub const fn config(&self) -> &AlignConfig {
        &self.config
    }

    /// Aligns dialogue `events` against a continuous VAD score series.
    ///
    /// `events` may contain any kinds; only `Dialogue` participates in
    /// fitting, but patches are emitted for all movable events.
    /// `speech_segments` feed only the match statistics.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::Alignment`] when there are no dialogue
    /// events or no audio scores, [`SubsnapError::InvalidArgument`] for a
    /// zero frame duration, and [`SubsnapError::NotImplemented`] for
    /// `PiecewiseSplit` (Phase 4).
    pub fn align_scores(
        &self,
        events: &[DialogueEvent],
        audio_scores: &[f32],
        vad_mask: &[bool],
        speech_segments: &[SpeechSegment],
        mode: AlignMode,
        min_confidence: ConfidenceScore,
    ) -> Result<AlignResult> {
        let frame_ms = self.config.frame_duration_ms;
        if frame_ms == 0 {
            return Err(SubsnapError::InvalidArgument {
                reason: "align frame_duration_ms must be non-zero".to_string(),
            });
        }
        if mode == AlignMode::PiecewiseSplit {
            return super::split::align_piecewise(
                &self.config,
                events,
                audio_scores,
                vad_mask,
                speech_segments,
                min_confidence,
            );
        }
        let dialogue: Vec<&DialogueEvent> = events
            .iter()
            .filter(|event| event.kind == EventKind::Dialogue)
            .collect();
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

        let scales: &[f64] = if mode == AlignMode::Constant {
            &[STANDARD_FPS_SCALES[0]]
        } else {
            &STANDARD_FPS_SCALES
        };

        // Rasterize every hypothesis first so the audio FFT is sized once
        // for the longest raster and then reused for all of them.
        let rasters: Vec<(f64, Vec<f32>)> = scales
            .iter()
            .map(|&scale| (scale, rasterize_events(events, frame_ms, scale)))
            .collect();
        let max_sub_len = rasters
            .iter()
            .map(|(_, raster)| raster.len())
            .max()
            .unwrap_or(0);
        let max_lag_frames = self.config.max_offset_ms.max(0) / i64::from(frame_ms);
        let prepared = PreparedAudio::new(audio_scores, max_sub_len, max_lag_frames);
        let candidates: Vec<Candidate> = rasters
            .into_iter()
            .map(|(scale, raster)| Candidate {
                scale,
                curve: prepared.correlate(&raster),
            })
            .collect();

        let chosen: &Candidate = match mode {
            AlignMode::Constant | AlignMode::PiecewiseSplit => &candidates[0],
            AlignMode::LinearFps => best_candidate(&candidates),
            AlignMode::Auto => self.choose_auto(&candidates, &dialogue),
        };

        let model = chosen.model(frame_ms);
        let owned_dialogue: Vec<DialogueEvent> =
            dialogue.iter().map(|event| (*event).clone()).collect();
        let confidence = compute_confidence(
            &chosen.curve,
            audio_scores,
            vad_mask,
            &owned_dialogue,
            &model,
            frame_ms,
        );
        let patches = build_patches(events, &model);
        let stats = build_stats(events, &dialogue, speech_segments, &model);

        let global_result = AlignResult {
            model,
            confidence,
            patches,
            stats,
        };

        // Auto may upgrade to a piecewise fit only when it clearly wins on
        // excess overlap and every neighbouring segment pair really jumps.
        if mode == AlignMode::Auto {
            if let Ok(piecewise_result) = super::split::align_piecewise(
                &self.config,
                events,
                audio_scores,
                vad_mask,
                speech_segments,
                min_confidence,
            ) {
                if auto_accepts_piecewise(
                    &global_result,
                    &piecewise_result,
                    &owned_dialogue,
                    audio_scores,
                    frame_ms,
                ) {
                    return Ok(piecewise_result);
                }
            }
        }

        Ok(global_result)
    }

    /// Anti-overfitting choice for `Auto`: an FPS hypothesis must drift at
    /// least [`MIN_FPS_DRIFT_MS`] across the dialogue span and beat the
    /// scale-1.0 normalized peak by [`MIN_FPS_IMPROVEMENT`] (relative).
    fn choose_auto<'a>(
        &self,
        candidates: &'a [Candidate],
        dialogue: &[&DialogueEvent],
    ) -> &'a Candidate {
        let constant = &candidates[0];
        let span_ms = dialogue_span_ms(dialogue);
        let best_fps = candidates[1..]
            .iter()
            .filter(|candidate| {
                let drift_ms = (candidate.scale - 1.0).abs() * span_ms;
                drift_ms >= MIN_FPS_DRIFT_MS
                    && candidate.curve.normalized_peak > 0.0
                    && candidate.curve.normalized_peak
                        >= constant.curve.normalized_peak * (1.0 + MIN_FPS_IMPROVEMENT)
            })
            .max_by(|a, b| a.curve.normalized_peak.total_cmp(&b.curve.normalized_peak));
        best_fps.unwrap_or(constant)
    }
}

/// Auto-mode acceptance gate for a piecewise result (anti-overfitting):
/// at least two segments, every neighbouring offset jump >= 250 ms, and
/// excess overlap at least +10% relative (or +0.10 absolute) over the best
/// global model.
fn auto_accepts_piecewise(
    global: &AlignResult,
    piecewise: &AlignResult,
    dialogue: &[DialogueEvent],
    audio_scores: &[f32],
    frame_ms: u32,
) -> bool {
    let SyncModel::Piecewise { segments } = &piecewise.model else {
        return false;
    };
    if segments.len() < 2 {
        return false;
    }
    if segments
        .windows(2)
        .any(|pair| (pair[1].offset_ms - pair[0].offset_ms).abs() < super::split::MIN_SWITCH_MS)
    {
        return false;
    }
    let global_excess =
        super::confidence::excess_overlap(dialogue, &global.model, audio_scores, frame_ms);
    let piecewise_excess =
        super::confidence::excess_overlap(dialogue, &piecewise.model, audio_scores, frame_ms);
    piecewise_excess >= global_excess * 1.10 || piecewise_excess - global_excess >= 0.10
}

fn best_candidate(candidates: &[Candidate]) -> &Candidate {
    // candidates[0] is scale 1.0 and wins ties (strict > keeps the first).
    candidates
        .iter()
        .max_by(|a, b| a.curve.normalized_peak.total_cmp(&b.curve.normalized_peak))
        .unwrap_or(&candidates[0])
}

/// Total span (max end − min start) of the dialogue events, in ms.
fn dialogue_span_ms(dialogue: &[&DialogueEvent]) -> f64 {
    let min_start = dialogue
        .iter()
        .map(|event| event.start.as_millis())
        .min()
        .unwrap_or(0);
    let max_end = dialogue
        .iter()
        .map(|event| event.end.as_millis())
        .max()
        .unwrap_or(0);
    (max_end - min_start).max(0) as f64
}

/// Builds byte patches for every movable event under `model`, with the
/// same clamp/inversion protection as `apply_sync_model`.
pub(crate) fn build_patches(events: &[DialogueEvent], model: &SyncModel) -> Vec<SubtitlePatch> {
    let mut patches = Vec::new();
    for event in events.iter().filter(|event| event.kind.is_movable()) {
        let new_start = TimeMs::new(model.apply(event.start).as_millis().max(0));
        let mut new_end = TimeMs::new(model.apply(event.end).as_millis().max(0));
        if event.end >= event.start && new_end < new_start {
            new_end = new_start;
        }
        if new_start == event.start && new_end == event.end {
            continue;
        }
        patches.push(SubtitlePatch::from_event(event, new_start, new_end));
    }
    patches
}

/// Match statistics: dialogue events whose model-shifted interval overlaps
/// any detected speech segment.
pub(crate) fn build_stats(
    all_events: &[DialogueEvent],
    dialogue: &[&DialogueEvent],
    speech_segments: &[SpeechSegment],
    model: &SyncModel,
) -> AlignStats {
    let _ = all_events;
    let mut matched = 0usize;
    for event in dialogue {
        let shifted_start = model.apply(event.start);
        let shifted_end = model.apply(event.end);
        let overlaps = speech_segments
            .iter()
            .any(|segment| shifted_start < segment.end && segment.start < shifted_end);
        if overlaps {
            matched += 1;
        }
    }
    AlignStats {
        dialogue_events: dialogue.len(),
        matched_events: matched,
        unmatched_events: dialogue.len() - matched,
        speech_segments: speech_segments.len(),
    }
}

impl Aligner for CorrelationAligner {
    fn preferred_mode(&self) -> AlignMode {
        AlignMode::Auto
    }

    /// Trait adapter: rasterizes speech *segments* into a binary activity
    /// series (20 ms grid from the aligner config) and delegates to
    /// [`CorrelationAligner::align_scores`]. The pipeline uses the richer
    /// continuous-score entry point directly.
    fn align(
        &self,
        events: &[DialogueEvent],
        speech: &[SpeechSegment],
        mode: AlignMode,
        min_confidence: ConfidenceScore,
    ) -> Result<AlignResult> {
        let frame_ms = self.config.frame_duration_ms.max(1);
        let scores = rasterize_segments(speech, frame_ms);
        let mask: Vec<bool> = scores.iter().map(|value| *value > 0.5).collect();
        self.align_scores(events, &scores, &mask, speech, mode, min_confidence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::raster::rasterize_segments;
    use crate::types::ByteSpan;

    /// Tiny deterministic PRNG (same LCG family as the VAD tests).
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

    /// Binary (0/1) audio scores with bursts at `intervals_ms`.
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

    fn dialogue_events(intervals_ms: &[(i64, i64)]) -> Vec<DialogueEvent> {
        intervals_ms
            .iter()
            .enumerate()
            .map(|(index, &(start, end))| event_at(index, EventKind::Dialogue, start, end))
            .collect()
    }

    fn shift(intervals_ms: &[(i64, i64)], by_ms: i64) -> Vec<(i64, i64)> {
        intervals_ms
            .iter()
            .map(|&(start, end)| (start + by_ms, end + by_ms))
            .collect()
    }

    fn model_offset(model: &SyncModel) -> i64 {
        match model {
            SyncModel::Constant { offset_ms } => *offset_ms,
            SyncModel::Linear { offset_ms, .. } => *offset_ms,
            SyncModel::Piecewise { .. } => i64::MIN,
        }
    }

    fn aligner() -> CorrelationAligner {
        CorrelationAligner::default()
    }

    fn run(
        events: &[DialogueEvent],
        audio_intervals: &[(i64, i64)],
        total_ms: i64,
        mode: AlignMode,
    ) -> AlignResult {
        let scores = audio_scores(total_ms, audio_intervals);
        let mask: Vec<bool> = scores.iter().map(|s| *s > 0.5).collect();
        aligner()
            .align_scores(
                events,
                &scores,
                &mask,
                &segments_of(audio_intervals),
                mode,
                ConfidenceScore::clamped(0.7),
            )
            .unwrap()
    }

    /// Irregular burst layout over two minutes (seconds, as ms pairs).
    fn burst_layout() -> Vec<(i64, i64)> {
        [
            (5_000, 8_000),
            (15_000, 17_500),
            (30_000, 33_000),
            (47_000, 49_000),
            (63_000, 66_000),
            (80_000, 82_500),
            (95_000, 99_000),
            (110_000, 113_000),
        ]
        .to_vec()
    }

    #[test]
    fn constant_positive_offset_detected() {
        let audio = burst_layout();
        // Subtitles are 3420 ms early: model must shift +3420.
        let events = dialogue_events(&shift(&audio, -3_420));
        for mode in [AlignMode::Constant, AlignMode::Auto] {
            let result = run(&events, &audio, 120_000, mode);
            let offset = model_offset(&result.model);
            assert!(
                (offset - 3_420).abs() <= 25,
                "{mode:?}: offset {offset} not within 25 ms of +3420"
            );
            assert!(
                result.confidence.get() >= 0.75,
                "{mode:?}: confidence {} below 0.75",
                result.confidence.get()
            );
        }
        // Auto must not invent an FPS model for a pure offset.
        let auto = run(&events, &audio, 120_000, AlignMode::Auto);
        assert!(
            matches!(auto.model, SyncModel::Constant { .. }),
            "Auto chose a non-constant model: {:?}",
            auto.model
        );
    }

    #[test]
    fn constant_negative_offset_detected() {
        let audio = burst_layout();
        let events = dialogue_events(&shift(&audio, 1_850));
        let result = run(&events, &audio, 120_000, AlignMode::Constant);
        let offset = model_offset(&result.model);
        assert!(
            (offset + 1_850).abs() <= 25,
            "offset {offset} not within 25 ms of -1850"
        );
        assert!(
            result.confidence.get() >= 0.75,
            "{}",
            result.confidence.get()
        );
    }

    #[test]
    fn pal_fps_drift_detected_in_auto_and_linear() {
        // ~20 minutes of irregular bursts.
        let mut rng = Lcg::new(0xC0FFEE);
        let mut audio: Vec<(i64, i64)> = Vec::new();
        let mut t: i64 = 4_000;
        while t < 1_150_000 {
            let duration = 1_500 + (rng.next_unit() * 2_000.0) as i64;
            audio.push((t, t + duration));
            t += duration + 3_000 + (rng.next_unit() * 4_000.0) as i64;
        }
        let scale = 25.0 / (24_000.0 / 1001.0);
        let offset = 1_200i64;
        // Subtitle event times are the inverse mapping of the audio bursts:
        // audio = sub * scale + offset  =>  sub = (audio - offset) / scale.
        let sub_intervals: Vec<(i64, i64)> = audio
            .iter()
            .map(|&(start, end)| {
                (
                    (((start - offset) as f64) / scale).round() as i64,
                    (((end - offset) as f64) / scale).round() as i64,
                )
            })
            .collect();
        let events = dialogue_events(&sub_intervals);

        for mode in [AlignMode::Auto, AlignMode::LinearFps] {
            let result = run(&events, &audio, 1_200_000, mode);
            match result.model {
                SyncModel::Linear {
                    scale: fitted,
                    offset_ms,
                } => {
                    assert!(
                        (fitted - scale).abs() < 1e-9,
                        "{mode:?}: fitted scale {fitted} != {scale}"
                    );
                    assert!(
                        (offset_ms - offset).abs() <= 25,
                        "{mode:?}: offset {offset_ms} not within 25 ms of {offset}"
                    );
                }
                other => panic!("{mode:?}: expected Linear model, got {other:?}"),
            }
            assert!(
                result.confidence.get() >= 0.75,
                "{mode:?}: confidence {} below 0.75",
                result.confidence.get()
            );
        }
    }

    #[test]
    fn short_clip_auto_stays_constant() {
        // 30 s clip, pure +2000 ms offset. The 1.001 hypothesis would drift
        // only ~30 ms over this span (< 250 ms gate) and must not be chosen.
        let audio = vec![(3_000, 6_000), (11_000, 14_000), (20_000, 23_000)];
        let events = dialogue_events(&shift(&audio, -2_000));
        let result = run(&events, &audio, 30_000, AlignMode::Auto);
        assert!(
            matches!(result.model, SyncModel::Constant { .. }),
            "Auto on a 30 s clip must stay constant: {:?}",
            result.model
        );
        assert!((model_offset(&result.model) - 2_000).abs() <= 25);
    }

    #[test]
    fn unrelated_subtitles_score_below_fail_closed_gate() {
        let audio = burst_layout();
        // Independent irregular pattern (different seed/layout).
        let mut rng = Lcg::new(0xBEE5);
        let mut wrong: Vec<(i64, i64)> = Vec::new();
        let mut t: i64 = 1_300;
        while t < 110_000 {
            let duration = 900 + (rng.next_unit() * 1_800.0) as i64;
            wrong.push((t, t + duration));
            t += duration + 2_100 + (rng.next_unit() * 5_300.0) as i64;
        }
        let events = dialogue_events(&wrong);
        let result = run(&events, &audio, 120_000, AlignMode::Constant);
        assert!(
            result.confidence.get() < 0.55,
            "unrelated subtitles scored {} (must fail closed)",
            result.confidence.get()
        );
    }

    #[test]
    fn sign_events_do_not_disturb_dialogue_fit() {
        // Dialogue shifted by -2000 (needs +2000); signs scattered randomly.
        let audio = burst_layout();
        let mut events = dialogue_events(&shift(&audio, -2_000));
        let mut rng = Lcg::new(0x5167);
        let mut sign_times: Vec<i64> = Vec::new();
        for _ in 0..30 {
            let at = 2_000 + (rng.next_unit() * 110_000.0) as i64;
            sign_times.push(at);
        }
        for (index, at) in sign_times.iter().enumerate() {
            events.push(event_at(
                100 + index,
                EventKind::SignOrEffect,
                *at,
                at + 1_200,
            ));
        }
        events.sort_by_key(|event| event.start);

        let result = run(&events, &audio, 120_000, AlignMode::Auto);
        let offset = model_offset(&result.model);
        assert!(
            (offset - 2_000).abs() <= 25,
            "signs disturbed the fit: offset {offset}"
        );
        assert!(
            result.confidence.get() >= 0.7,
            "confidence {}",
            result.confidence.get()
        );

        // Patches exist for signs too, carrying them by the same offset.
        let sign_patch = result
            .patches
            .iter()
            .find(|patch| patch.event_index == 100)
            .expect("a sign patch must exist");
        assert!((sign_patch.new_start.as_millis() - 2_000 - sign_times[0]).abs() <= 25);
    }

    #[test]
    fn piecewise_mode_returns_single_segment_for_clean_file() {
        // Phase 4: split is implemented; on an already-aligned file it
        // legitimately collapses to one segment at offset ~0.
        let audio = burst_layout();
        let events = dialogue_events(&audio);
        let scores = audio_scores(120_000, &audio);
        let mask: Vec<bool> = scores.iter().map(|s| *s > 0.5).collect();
        let result = aligner()
            .align_scores(
                &events,
                &scores,
                &mask,
                &segments_of(&audio),
                AlignMode::PiecewiseSplit,
                ConfidenceScore::clamped(0.7),
            )
            .unwrap();
        match &result.model {
            SyncModel::Piecewise { segments } => {
                assert_eq!(segments.len(), 1, "{segments:?}");
                assert!(
                    segments[0].offset_ms.abs() <= 25,
                    "{}",
                    segments[0].offset_ms
                );
            }
            other => panic!("expected single-segment Piecewise model, got {other:?}"),
        }
    }

    #[test]
    fn trait_adapter_aligns_from_segments() {
        let audio = burst_layout();
        let events = dialogue_events(&shift(&audio, -1_500));
        let segments = segments_of(&audio);
        let result = Aligner::align(
            &aligner(),
            &events,
            &segments,
            AlignMode::Constant,
            ConfidenceScore::clamped(0.7),
        )
        .unwrap();
        assert!((model_offset(&result.model) - 1_500).abs() <= 25);
        assert_eq!(result.stats.dialogue_events, 8);
        assert_eq!(result.stats.matched_events, 8);
        // Segment rasterization sanity for the adapter input.
        let raster = rasterize_segments(&segments, 20);
        assert!(raster.iter().any(|value| *value > 0.9));
    }

    #[test]
    fn empty_inputs_are_alignment_errors() {
        let scores = audio_scores(10_000, &[]);
        let segments = segments_of(&[]);
        let err = aligner()
            .align_scores(
                &[],
                &scores,
                &vec![false; scores.len()],
                &segments,
                AlignMode::Constant,
                ConfidenceScore::clamped(0.7),
            )
            .unwrap_err();
        assert!(matches!(err, SubsnapError::Alignment { .. }), "{err}");

        let events = dialogue_events(&[(1_000, 2_000)]);
        let err = aligner()
            .align_scores(
                &events,
                &[],
                &[],
                &segments,
                AlignMode::Constant,
                ConfidenceScore::clamped(0.7),
            )
            .unwrap_err();
        assert!(matches!(err, SubsnapError::Alignment { .. }), "{err}");
    }

    #[test]
    fn long_media_stress_constant_and_linear_2h30() {
        // 2.5 h synthetic (450k frames, ~1500 dialogues): both global
        // paths must complete without overflow/panic and stay accurate.
        let started = std::time::Instant::now();
        let mut rng = Lcg::new(0x5EED2);
        let mut audio: Vec<(i64, i64)> = Vec::new();
        let mut t: i64 = 4_000;
        while t < 8_950_000 {
            let duration = 1_800 + (rng.next_unit() * 1_600.0) as i64;
            audio.push((t, t + duration));
            t += duration + 2_200 + (rng.next_unit() * 2_800.0) as i64;
        }
        assert!(
            audio.len() > 1_000,
            "stress fixture dialogues: {}",
            audio.len()
        );

        // Constant +3000 ms.
        let events = dialogue_events(&shift(&audio, -3_000));
        let result = run(&events, &audio, 9_010_000, AlignMode::Constant);
        let offset = model_offset(&result.model);
        assert!((offset - 3_000).abs() <= 25, "constant offset {offset}");
        assert!(
            result.confidence.get() >= 0.7,
            "constant conf {}",
            result.confidence.get()
        );

        // PAL linear: audio = sub * scale + 1200.
        let scale = 25.0 / (24_000.0 / 1001.0);
        let sub: Vec<(i64, i64)> = audio
            .iter()
            .map(|&(start, end)| {
                (
                    (((start - 1_200) as f64) / scale).round() as i64,
                    (((end - 1_200) as f64) / scale).round() as i64,
                )
            })
            .collect();
        let events = dialogue_events(&sub);
        let result = run(&events, &audio, 9_010_000, AlignMode::LinearFps);
        match result.model {
            SyncModel::Linear {
                scale: fitted,
                offset_ms,
            } => {
                assert!((fitted - scale).abs() < 1e-9, "scale {fitted}");
                assert!((offset_ms - 1_200).abs() <= 25, "offset {offset_ms}");
            }
            other => panic!("expected Linear model, got {other:?}"),
        }
        assert!(
            result.confidence.get() >= 0.7,
            "linear conf {}",
            result.confidence.get()
        );
        eprintln!(
            "stress constant+linear: {} dialogues elapsed={:?}",
            audio.len(),
            started.elapsed()
        );
    }
}
