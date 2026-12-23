//! Subtitle activity rasterization.
//!
//! Dialogue events become a continuous `[0.0, 1.0]` vector on the VAD frame
//! grid: each frame holds the fraction of its interval covered by (scaled)
//! dialogue time, so boundary frames get fractional coverage. Only
//! [`EventKind::Dialogue`] events participate — signs/effects and comments
//! never enter the alignment signal.
//!
//! [`EventKind::Dialogue`]: crate::subtitle::EventKind::Dialogue

use crate::subtitle::EventKind;
use crate::types::{DialogueEvent, SpeechSegment};

/// Maximum effective duration of a single cue in the raster, in ms.
/// Longer cues are weighted down (`cap / duration`) instead of clipped, so
/// one pathological 5-minute cue cannot dominate the correlation.
pub const MAX_EFFECTIVE_CUE_MS: f64 = 30_000.0;

fn frame_count_for(end_ms: f64, frame_ms: u32) -> usize {
    if end_ms <= 0.0 || frame_ms == 0 {
        return 0;
    }
    ((end_ms / frame_ms as f64).ceil() as usize).max(1)
}

/// Rasterizes `[start_ms, end_ms)` intervals (already scaled) onto the
/// frame grid with fractional edge coverage and per-interval weights.
fn rasterize_intervals(intervals: &[(f64, f64, f64)], frame_ms: u32) -> Vec<f32> {
    if frame_ms == 0 || intervals.is_empty() {
        return Vec::new();
    }
    let frame_ms_f = frame_ms as f64;
    let max_end = intervals
        .iter()
        .map(|&(_, end, _)| end)
        .fold(0.0f64, f64::max);
    let mut raster = vec![0.0f32; frame_count_for(max_end, frame_ms)];

    for &(start_ms, end_ms, weight) in intervals {
        let start_ms = start_ms.max(0.0);
        let end_ms = end_ms.max(start_ms);
        if end_ms <= start_ms {
            continue;
        }
        let first_frame = (start_ms / frame_ms_f).floor() as usize;
        let last_frame = ((end_ms / frame_ms_f).ceil() as usize).saturating_sub(1);
        let last_frame = last_frame.min(raster.len().saturating_sub(1));
        for (frame, slot) in raster
            .iter_mut()
            .enumerate()
            .take(last_frame + 1)
            .skip(first_frame)
        {
            let frame_start = frame as f64 * frame_ms_f;
            let frame_end = frame_start + frame_ms_f;
            let overlap = end_ms.min(frame_end) - start_ms.max(frame_start);
            if overlap > 0.0 {
                let coverage = (overlap / frame_ms_f * weight) as f32;
                if coverage > *slot {
                    *slot = coverage;
                }
            }
        }
    }
    raster
}

/// Rasterizes alignable dialogue events at a hypothetical `scale`:
/// event times are mapped `t * scale` before rasterization (FPS hypothesis
/// testing). Long cues are weight-capped (see [`MAX_EFFECTIVE_CUE_MS`]).
pub fn rasterize_events(events: &[DialogueEvent], frame_ms: u32, scale: f64) -> Vec<f32> {
    let intervals: Vec<(f64, f64, f64)> = events
        .iter()
        .filter(|event| event.kind == EventKind::Dialogue)
        .map(|event| {
            let start = event.start.as_millis() as f64 * scale;
            let end = event.end.as_millis() as f64 * scale;
            let duration = (end - start).max(0.0);
            let weight = if duration > MAX_EFFECTIVE_CUE_MS {
                MAX_EFFECTIVE_CUE_MS / duration
            } else {
                1.0
            };
            (start, end, weight)
        })
        .collect();
    rasterize_intervals(&intervals, frame_ms)
}

/// Rasterizes detected speech segments to a 0/1 activity vector with
/// fractional edges. Used by the [`Aligner`](super::Aligner) trait adapter,
/// which receives segments rather than continuous VAD scores.
///
/// [`Aligner`]: super::Aligner
pub fn rasterize_segments(segments: &[SpeechSegment], frame_ms: u32) -> Vec<f32> {
    let intervals: Vec<(f64, f64, f64)> = segments
        .iter()
        .map(|segment| {
            (
                segment.start.as_millis() as f64,
                segment.end.as_millis() as f64,
                1.0,
            )
        })
        .collect();
    rasterize_intervals(&intervals, frame_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle::EventKind;
    use crate::types::{ByteSpan, TimeMs};

    fn event(kind: EventKind, start: i64, end: i64) -> DialogueEvent {
        DialogueEvent {
            index: 0,
            kind,
            start: TimeMs::new(start),
            end: TimeMs::new(end),
            start_span: ByteSpan::new(0, 0),
            end_span: ByteSpan::new(0, 0),
            text: String::new(),
        }
    }

    #[test]
    fn fractional_edge_coverage() {
        // Event [10, 30) ms on a 20 ms grid covers half of frames 0 and 1.
        let raster = rasterize_events(&[event(EventKind::Dialogue, 10, 30)], 20, 1.0);
        assert_eq!(raster, vec![0.5, 0.5]);
        // Event [0, 40) covers both frames fully.
        let raster = rasterize_events(&[event(EventKind::Dialogue, 0, 40)], 20, 1.0);
        assert_eq!(raster, vec![1.0, 1.0]);
    }

    #[test]
    fn only_dialogue_events_are_rasterized() {
        let events = [
            event(EventKind::SignOrEffect, 0, 1_000),
            event(EventKind::Comment, 0, 1_000),
            event(EventKind::Dialogue, 40, 60),
        ];
        let raster = rasterize_events(&events, 20, 1.0);
        assert_eq!(raster.len(), 3);
        assert_eq!(raster, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn scaling_moves_event_times() {
        // [1000, 2000) at scale 2 -> [2000, 4000): frames 100..200 at 20 ms.
        let raster = rasterize_events(&[event(EventKind::Dialogue, 1_000, 2_000)], 20, 2.0);
        assert_eq!(raster.len(), 200);
        assert_eq!(raster[99], 0.0);
        assert_eq!(raster[100], 1.0);
        assert_eq!(raster[199], 1.0);
    }

    #[test]
    fn long_cue_weight_is_capped() {
        // A 60 s cue gets weight 0.5 everywhere (30 s cap), not full 1.0.
        let raster = rasterize_events(&[event(EventKind::Dialogue, 0, 60_000)], 20, 1.0);
        assert_eq!(raster.len(), 3_000);
        assert!(raster.iter().all(|value| (*value - 0.5).abs() < 1e-6));
    }
}
