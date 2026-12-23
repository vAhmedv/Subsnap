//! Calibrated confidence for one correlation fit.
//!
//! Four independent signals are fused into one `[0.0, 1.0]` score so the
//! fail-closed gate is meaningful:
//!
//! 1. **Peak prominence (PSR/z-score)** — how far the chosen peak stands
//!    above the background correlation distribution (main lobe excluded).
//! 2. **Peak separation** — `1 - second_peak / primary_peak` outside the
//!    ±2 s main lobe; ambiguous/repetitive matches collapse this term.
//! 3. **Excess overlap** — aligned dialogue coverage of the audio activity
//!    above the level expected by chance from the audio's own speech
//!    density (a constantly loud/noisy channel cannot fake a high score).
//! 4. **Minimum-evidence gate** — very few dialogue events or very little
//!    total speech time hard-caps the score.
//!
//! Calibration targets: a correctly aligned realistic dialogue sequence
//! scores comfortably `>= 0.75`; unrelated subtitles or empty/noisy audio
//! stay `< 0.50` and trip the default `0.70` fail-closed gate.

use super::correlation::CorrelationCurve;
use super::raster::rasterize_events;
use crate::types::{ConfidenceScore, DialogueEvent, SyncModel, TimeMs};

/// Main-lobe half-width excluded around the peak, in milliseconds.
pub const MAIN_LOBE_MS: i64 = 2_000;

/// Z-score of the peak over background correlation samples.
///
/// Returns `(mean, std)` of `values` (already main-lobe-excluded by caller
/// construction in [`curve_background`]) — kept separate for testing.
fn z_score(peak: f32, mean: f32, std: f32) -> f32 {
    if std <= 0.0 {
        return if peak > mean { f32::MAX } else { 0.0 };
    }
    (peak - mean) / std
}

/// Background correlation values: everything outside the ±2 s main lobe
/// around the peak bin, within the searched lag window.
fn curve_background(curve: &CorrelationCurve, frame_ms: u32) -> Vec<f32> {
    let lobe_frames = (MAIN_LOBE_MS / i64::from(frame_ms.max(1))).max(1);
    curve
        .values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            let lag = index as i64 - curve.max_lag_frames;
            ((lag - curve.peak_lag_frames).abs() > lobe_frames).then_some(*value)
        })
        .collect()
}

/// Peak separation of a correlation curve: `1 - second_peak / primary_peak`
/// with the second peak taken outside the ±2 s main lobe. Near 1 for a
/// unique match; near 0 when the curve is ambiguous/repetitive.
pub(crate) fn peak_separation(curve: &CorrelationCurve, frame_ms: u32) -> f32 {
    if curve.peak_value <= 0.0 {
        return 0.0;
    }
    let background = curve_background(curve, frame_ms);
    let second_peak = background
        .iter()
        .copied()
        .max_by(f32::total_cmp)
        .unwrap_or(0.0);
    (1.0 - second_peak / curve.peak_value).clamp(0.0, 1.0)
}

fn mean_std(values: &[f32]) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let variance: f32 =
        values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32;
    (mean, variance.sqrt())
}

fn smoothstep(value: f32, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return if value >= hi { 1.0 } else { 0.0 };
    }
    let t = ((value - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Excess-overlap component: observed dialogue/audio overlap above chance.
///
/// `observed` is the audio-score-weighted dialogue coverage after applying
/// `model`; `baseline` is the audio's overall mean score (the level a
/// random placement would achieve). Returns `(observed - baseline) /
/// (1 - baseline)` clamped to `[0, 1]`.
pub fn excess_overlap(
    events: &[DialogueEvent],
    model: &SyncModel,
    audio_scores: &[f32],
    frame_ms: u32,
) -> f32 {
    if events.is_empty() || audio_scores.is_empty() || frame_ms == 0 {
        return 0.0;
    }
    // Rasterize the *aligned* events by mapping their times through the
    // model first, then rasterizing at scale 1 on the audio grid.
    let aligned: Vec<DialogueEvent> = events
        .iter()
        .map(|event| {
            let mut shifted = event.clone();
            shifted.start = TimeMs::new(model.apply(event.start).as_millis().max(0));
            shifted.end = TimeMs::new(
                model
                    .apply(event.end)
                    .as_millis()
                    .max(shifted.start.as_millis()),
            );
            shifted
        })
        .collect();
    let coverage = rasterize_events(&aligned, frame_ms, 1.0);
    let covered_weight: f32 = coverage.iter().sum();
    if covered_weight <= 0.0 {
        return 0.0;
    }
    let mut observed_sum = 0.0f32;
    for (index, cov) in coverage.iter().enumerate() {
        if *cov > 0.0 {
            let audio = audio_scores.get(index).copied().unwrap_or(0.0);
            observed_sum += cov * audio;
        }
    }
    let observed = observed_sum / covered_weight;
    let baseline = audio_scores.iter().sum::<f32>() / audio_scores.len() as f32;
    if baseline >= 0.999 {
        return 0.0;
    }
    ((observed - baseline) / (1.0 - baseline)).clamp(0.0, 1.0)
}

/// Evidence component in `[0, 1]`: enough dialogue events and enough total
/// speech on both sides.
pub(crate) fn evidence_factor(
    dialogue_events: usize,
    dialogue_ms: i64,
    audio_speech_frames: usize,
    frame_ms: u32,
) -> f32 {
    let by_events = (dialogue_events as f32 / 3.0).min(1.0);
    let by_dialogue_time = (dialogue_ms as f32 / 3_000.0).clamp(0.0, 1.0);
    let audio_speech_ms = audio_speech_frames as i64 * i64::from(frame_ms);
    let by_audio_time = (audio_speech_ms as f32 / 3_000.0).clamp(0.0, 1.0);
    by_events.min(by_dialogue_time).min(by_audio_time)
}

/// Computes the calibrated confidence for a chosen correlation hypothesis.
///
/// `curve` is the chosen hypothesis' correlation curve; `audio_scores` /
/// `vad_mask` are the VAD outputs; `dialogue_events` are the alignable
/// (Dialogue-kind) events used for fitting; `model` is the fitted model.
pub fn compute_confidence(
    curve: &CorrelationCurve,
    audio_scores: &[f32],
    vad_mask: &[bool],
    dialogue_events: &[DialogueEvent],
    model: &SyncModel,
    frame_ms: u32,
) -> ConfidenceScore {
    let background = curve_background(curve, frame_ms);
    let (mean, std) = mean_std(&background);
    let z = z_score(curve.peak_value, mean, std);
    let psr_score = smoothstep(z, 3.0, 10.0);

    let second_peak = background
        .iter()
        .copied()
        .max_by(f32::total_cmp)
        .unwrap_or(0.0);
    let separation = if curve.peak_value > 0.0 {
        (1.0 - second_peak / curve.peak_value).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let excess = excess_overlap(dialogue_events, model, audio_scores, frame_ms);

    let dialogue_ms: i64 = dialogue_events
        .iter()
        .map(|event| (event.end.as_millis() - event.start.as_millis()).max(0))
        .sum();
    let audio_speech_frames = vad_mask.iter().filter(|active| **active).count();
    let evidence = evidence_factor(
        dialogue_events.len(),
        dialogue_ms,
        audio_speech_frames,
        frame_ms,
    );

    let combined = 0.40 * psr_score + 0.20 * separation + 0.40 * excess;
    let mut score = combined * (0.25 + 0.75 * evidence);
    if dialogue_events.len() < 3 {
        // Hard cap: fewer than three dialogue lines can never be trusted.
        score = score.min(0.45);
    }
    ConfidenceScore::clamped(score)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align::correlation::CorrelationCurve;
    use crate::subtitle::EventKind;
    use crate::types::{ByteSpan, TimeMs};

    fn event(start: i64, end: i64) -> DialogueEvent {
        DialogueEvent {
            index: 0,
            kind: EventKind::Dialogue,
            start: TimeMs::new(start),
            end: TimeMs::new(end),
            start_span: ByteSpan::new(0, 0),
            end_span: ByteSpan::new(0, 0),
            text: String::new(),
        }
    }

    fn flat_curve() -> CorrelationCurve {
        // 201 lags (-100..=100), peak 100.0 at lag 0, a second peak of 10 at
        // the window edge, tiny deterministic background wiggle elsewhere.
        let mut values: Vec<f32> = (0..201).map(|i| ((i * 37) % 11) as f32 * 0.01).collect();
        values[100] = 100.0;
        values[0] = 10.0;
        CorrelationCurve {
            values,
            max_lag_frames: 100,
            peak_lag_frames: 0,
            peak_value: 100.0,
            normalized_peak: 0.9,
        }
    }

    #[test]
    fn evidence_gate_hard_caps_tiny_dialogue_counts() {
        // One perfect event against a matching burst: still capped at 0.45.
        let mut scores = vec![0.0f32; 201];
        for frame in &mut scores[50..100] {
            *frame = 1.0;
        }
        let mask: Vec<bool> = scores.iter().map(|s| *s > 0.5).collect();
        let events = [event(1_000, 2_000)];
        let confidence = compute_confidence(
            &flat_curve(),
            &scores,
            &mask,
            &events,
            &SyncModel::identity(),
            20,
        );
        assert!(
            confidence.get() <= 0.45,
            "single-event fit must be capped, got {}",
            confidence.get()
        );
    }

    #[test]
    fn excess_overlap_normalizes_by_audio_density() {
        let events: Vec<DialogueEvent> = (0..5)
            .map(|i| event(1_000 + i * 2_000, 2_000 + i * 2_000))
            .collect();
        // Constant loud audio: baseline ≈ observed → excess ≈ 0.
        let loud = vec![0.9f32; 600];
        let excess_loud = excess_overlap(&events, &SyncModel::identity(), &loud, 20);
        assert!(
            excess_loud < 0.05,
            "loud constant audio excess {excess_loud}"
        );

        // Bursts exactly under the events: excess near 1.
        let mut bursts = vec![0.0f32; 600];
        for event in &events {
            let from = (event.start.as_millis() / 20) as usize;
            let to = (event.end.as_millis() / 20) as usize;
            for frame in &mut bursts[from..to] {
                *frame = 1.0;
            }
        }
        let excess_bursts = excess_overlap(&events, &SyncModel::identity(), &bursts, 20);
        assert!(excess_bursts > 0.8, "aligned bursts excess {excess_bursts}");
    }
}
