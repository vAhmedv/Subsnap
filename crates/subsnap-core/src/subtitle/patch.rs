//! Surgical byte-span patch engine.
//!
//! A [`SubtitlePatch`] rewrites exactly two timestamp spans in the original
//! subtitle buffer. Applying patches never re-serializes anything: the
//! output is built in a single pass from the original bytes plus the
//! replacement timestamp strings, so BOMs, CRLF line endings, headers,
//! `[Fonts]`, comments, coordinate suffixes and every other untouched byte
//! survive by construction.
//!
//! Guarantees:
//!
//! * **Validation** — every span must satisfy `start <= end <= raw.len()`;
//!   overlapping spans (within one patch or across patches) are rejected.
//! * **Identity** — when a patched timestamp equals the timestamp already
//!   in the span, that span is left byte-for-byte alone. In particular a
//!   zero-offset [`SyncModel`] reproduces the input exactly, even for
//!   non-canonical originals such as a one-digit SRT hour.
//! * **Clamping** — negative results are clamped to `0 ms`, and a patch
//!   can never invert an event whose original `end >= start`.
//! * **Separator preservation (SRT)** — a `.`-millisecond original keeps
//!   its `.`; rendering only changes digits inside the span.

use serde::{Deserialize, Serialize};

use super::{ParsedSubtitle, SubtitleFormat};
use crate::error::{Result, SubsnapError};
use crate::types::{ByteSpan, DialogueEvent, SyncModel, TimeMs};

/// A single lossless edit: replace the start and end timestamp bytes of one
/// event with new timestamps.
///
/// A patch carries *times*, not pre-rendered strings; the patch engine
/// renders them (SRT comma/dot milliseconds vs. ASS nearest centiseconds,
/// preserving the original SRT separator where applicable). Spans always
/// refer to the original raw buffer the event was parsed from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubtitlePatch {
    /// [`DialogueEvent::index`] of the event being patched.
    ///
    /// [`DialogueEvent::index`]: crate::types::DialogueEvent::index
    pub event_index: usize,
    /// Byte range of the original start timestamp in the raw buffer.
    pub start_span: ByteSpan,
    /// Byte range of the original end timestamp in the raw buffer.
    pub end_span: ByteSpan,
    /// New start timestamp to render into `start_span`.
    pub new_start: TimeMs,
    /// New end timestamp to render into `end_span`.
    pub new_end: TimeMs,
}

impl SubtitlePatch {
    /// Creates a patch after checking that each span is well-formed
    /// (`start <= end`) and that the two spans do not overlap each other.
    ///
    /// Checking spans against a concrete buffer length and against *other*
    /// patches happens in [`validate_patches`].
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] for inverted or mutually
    /// overlapping spans.
    pub fn new(
        event_index: usize,
        start_span: ByteSpan,
        end_span: ByteSpan,
        new_start: TimeMs,
        new_end: TimeMs,
    ) -> Result<Self> {
        let invalid = |reason: &str| SubsnapError::InvalidArgument {
            reason: format!("invalid patch for event {event_index}: {reason}"),
        };
        if start_span.start > start_span.end {
            return Err(invalid("start timestamp span is inverted"));
        }
        if end_span.start > end_span.end {
            return Err(invalid("end timestamp span is inverted"));
        }
        if start_span.start < end_span.end && end_span.start < start_span.end {
            return Err(invalid("start and end timestamp spans overlap"));
        }
        Ok(Self {
            event_index,
            start_span,
            end_span,
            new_start,
            new_end,
        })
    }

    /// Creates a patch for a parsed event, taking its timestamp spans.
    ///
    /// The spans are trusted to be the ones a parser recorded; use
    /// [`SubtitlePatch::new`] for externally supplied spans.
    pub fn from_event(event: &DialogueEvent, new_start: TimeMs, new_end: TimeMs) -> Self {
        Self {
            event_index: event.index,
            start_span: event.start_span,
            end_span: event.end_span,
            new_start,
            new_end,
        }
    }

    /// Renders `new_start` in the given format's canonical syntax.
    ///
    /// Note: SRT rendering here always uses the canonical `,` separator;
    /// [`apply_patches`] additionally preserves a `.` separator found in
    /// the original span.
    pub fn render_start(&self, format: SubtitleFormat) -> String {
        format.format_timestamp(self.new_start)
    }

    /// Renders `new_end` in the given format's canonical syntax.
    ///
    /// See [`SubtitlePatch::render_start`] regarding the SRT separator.
    pub fn render_end(&self, format: SubtitleFormat) -> String {
        format.format_timestamp(self.new_end)
    }
}

fn invalid_argument(reason: String) -> SubsnapError {
    SubsnapError::InvalidArgument { reason }
}

/// Validates a patch set against a buffer length.
///
/// Every span must satisfy `start <= end <= raw_len`, and no two spans
/// (from the same or different patches) may overlap. Touching spans
/// (`prev.end == next.start`) do not overlap.
///
/// # Errors
///
/// Returns [`SubsnapError::InvalidArgument`] describing the first problem.
pub fn validate_patches(raw_len: usize, patches: &[SubtitlePatch]) -> Result<()> {
    let mut spans: Vec<ByteSpan> = Vec::with_capacity(patches.len() * 2);
    for patch in patches {
        for (label, span) in [("start", patch.start_span), ("end", patch.end_span)] {
            if span.start > span.end {
                return Err(invalid_argument(format!(
                    "patch for event {} has an inverted {label} span {}..{}",
                    patch.event_index, span.start, span.end
                )));
            }
            if span.end > raw_len {
                return Err(invalid_argument(format!(
                    "patch for event {} has a {label} span {}..{} outside a buffer of length {raw_len}",
                    patch.event_index, span.start, span.end
                )));
            }
            spans.push(span);
        }
    }
    spans.sort_by_key(|span| (span.start, span.end));
    for pair in spans.windows(2) {
        let (previous, current) = (pair[0], pair[1]);
        if current.start < previous.end {
            return Err(invalid_argument(format!(
                "patch spans {}..{} and {}..{} overlap",
                previous.start, previous.end, current.start, current.end
            )));
        }
    }
    Ok(())
}

/// Parses a timestamp token found in an original span, if possible.
///
/// Returns `None` for tokens the strict timestamp parsers reject; the
/// identity guarantee then falls back to byte comparison of the rendering.
fn parse_original_timestamp(format: SubtitleFormat, original: &[u8]) -> Option<TimeMs> {
    let text = std::str::from_utf8(original).ok()?.trim();
    match format {
        SubtitleFormat::Srt => TimeMs::parse_srt_timestamp(text).ok(),
        SubtitleFormat::Ass | SubtitleFormat::Ssa => TimeMs::parse_ass_timestamp(text).ok(),
    }
}

/// Renders `instant` for one span, preserving an SRT `.` millisecond
/// separator found in the original span bytes.
fn render_for_span(format: SubtitleFormat, instant: TimeMs, original: &[u8]) -> Vec<u8> {
    match format {
        SubtitleFormat::Srt => {
            let canonical = instant.to_srt_timestamp();
            let original_text = std::str::from_utf8(original).unwrap_or("");
            if original_text.contains('.') && !original_text.contains(',') {
                canonical.replace(',', ".").into_bytes()
            } else {
                canonical.into_bytes()
            }
        }
        SubtitleFormat::Ass | SubtitleFormat::Ssa => instant.to_ass_timestamp().into_bytes(),
    }
}

/// One concrete byte replacement inside the output buffer.
struct Replacement {
    span: ByteSpan,
    bytes: Vec<u8>,
}

/// Applies timestamp patches to `raw`, returning a new buffer that differs
/// from the input only inside the patched spans.
///
/// Behaviour (see module documentation): patches are validated first;
/// negative new times clamp to `0 ms`; an event whose original
/// `end >= start` can never become inverted; spans whose new time equals
/// the original time are left completely untouched, which makes a zero
/// offset an exact byte-for-byte identity.
///
/// # Errors
///
/// Returns [`SubsnapError::InvalidArgument`] if any span is inverted, out
/// of bounds, or overlaps another span.
pub fn apply_patches(
    raw: &[u8],
    patches: &[SubtitlePatch],
    format: SubtitleFormat,
) -> Result<Vec<u8>> {
    validate_patches(raw.len(), patches)?;

    let mut replacements: Vec<Replacement> = Vec::new();
    for patch in patches {
        let original_start_bytes = patch
            .start_span
            .slice(raw)
            .expect("validate_patches guarantees in-bounds spans");
        let original_end_bytes = patch
            .end_span
            .slice(raw)
            .expect("validate_patches guarantees in-bounds spans");
        let original_start = parse_original_timestamp(format, original_start_bytes);
        let original_end = parse_original_timestamp(format, original_end_bytes);

        // Clamp negatives, then protect the end >= start invariant using
        // the parsed originals when they are available.
        let new_start = TimeMs::new(patch.new_start.as_millis().max(0));
        let mut new_end = TimeMs::new(patch.new_end.as_millis().max(0));
        if let (Some(orig_start), Some(orig_end)) = (original_start, original_end) {
            if orig_end >= orig_start && new_end < new_start {
                new_end = new_start;
            }
        }

        for (span, new_time, original_time, original_bytes) in [
            (
                patch.start_span,
                new_start,
                original_start,
                original_start_bytes,
            ),
            (patch.end_span, new_end, original_end, original_end_bytes),
        ] {
            // Identity guarantee: same value (or same rendering) means the
            // span is not touched at all.
            if original_time == Some(new_time) {
                continue;
            }
            let rendered = render_for_span(format, new_time, original_bytes);
            if rendered.as_slice() == original_bytes {
                continue;
            }
            replacements.push(Replacement {
                span,
                bytes: rendered,
            });
        }
    }

    replacements.sort_by_key(|replacement| replacement.span.start);

    let extra: usize = replacements
        .iter()
        .map(|r| r.bytes.len().saturating_sub(r.span.len()))
        .sum();
    let mut out = Vec::with_capacity(raw.len().saturating_add(extra));
    let mut cursor = 0usize;
    for replacement in &replacements {
        out.extend_from_slice(&raw[cursor..replacement.span.start]);
        out.extend_from_slice(&replacement.bytes);
        cursor = replacement.span.end;
    }
    out.extend_from_slice(&raw[cursor..]);
    Ok(out)
}

/// Applies a whole [`SyncModel`] to every *movable* event of a parsed
/// subtitle (dialogue plus signs/effects; comments are never moved) and
/// returns the patched raw buffer.
///
/// Negative results clamp to `0 ms`; no event with original
/// `end >= start` becomes inverted. A model that maps an event onto itself
/// leaves its bytes completely untouched.
///
/// # Errors
///
/// Propagates [`SubsnapError::InvalidArgument`] if the recorded event spans
/// do not fit `raw` (i.e. `raw` is not the buffer that was parsed).
pub fn apply_sync_model(raw: &[u8], parsed: &ParsedSubtitle, model: &SyncModel) -> Result<Vec<u8>> {
    let mut patches = Vec::new();
    for event in parsed.movable_events() {
        let mut new_start = model.apply(event.start);
        let mut new_end = model.apply(event.end);
        new_start = TimeMs::new(new_start.as_millis().max(0));
        new_end = TimeMs::new(new_end.as_millis().max(0));
        if event.end >= event.start && new_end < new_start {
            new_end = new_start;
        }
        if new_start == event.start && new_end == event.end {
            continue;
        }
        patches.push(SubtitlePatch::from_event(event, new_start, new_end));
    }
    apply_patches(raw, &patches, parsed.format)
}

impl ParsedSubtitle {
    /// Applies a [`SyncModel`] to this parsed subtitle's raw buffer.
    ///
    /// Convenience wrapper around [`apply_sync_model`].
    pub fn apply_sync_model(&self, raw: &[u8], model: &SyncModel) -> Result<Vec<u8>> {
        apply_sync_model(raw, self, model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle::EventKind;
    use crate::types::DialogueEvent;

    fn patch(
        event_index: usize,
        start_span: ByteSpan,
        end_span: ByteSpan,
        new_start: i64,
        new_end: i64,
    ) -> SubtitlePatch {
        SubtitlePatch {
            event_index,
            start_span,
            end_span,
            new_start: TimeMs::new(new_start),
            new_end: TimeMs::new(new_end),
        }
    }

    #[test]
    fn apply_patches_replaces_only_spans() {
        let raw = b"00:00:01,000 --> 00:00:04,000 X1:000\r\nHello";
        // Span of "00:00:01,000" is 0..12, end timestamp starts at 17.
        let patches = [patch(
            0,
            ByteSpan::new(0, 12),
            ByteSpan::new(17, 29),
            3_500,
            6_500,
        )];
        let out = apply_patches(raw, &patches, SubtitleFormat::Srt).unwrap();
        assert_eq!(
            out,
            b"00:00:03,500 --> 00:00:06,500 X1:000\r\nHello".to_vec()
        );
    }

    #[test]
    fn identity_when_times_unchanged_even_if_noncanonical() {
        // One-digit hour is non-canonical; an unchanged start must be
        // preserved byte-for-byte instead of being re-rendered.
        let raw = b"0:00:01,000 --> 00:00:04,000\nHello";
        let patches = [patch(
            0,
            ByteSpan::new(0, 11),
            ByteSpan::new(16, 28),
            1_000,
            5_000,
        )];
        let out = apply_patches(raw, &patches, SubtitleFormat::Srt).unwrap();
        assert_eq!(out, b"0:00:01,000 --> 00:00:05,000\nHello".to_vec());
    }

    #[test]
    fn srt_dot_separator_is_preserved() {
        let raw = b"00:00:01.000 --> 00:00:04.250\nHello";
        let patches = [patch(
            0,
            ByteSpan::new(0, 12),
            ByteSpan::new(17, 29),
            2_000,
            5_250,
        )];
        let out = apply_patches(raw, &patches, SubtitleFormat::Srt).unwrap();
        assert_eq!(out, b"00:00:02.000 --> 00:00:05.250\nHello".to_vec());
    }

    #[test]
    fn overlapping_and_out_of_bounds_patches_are_rejected() {
        let raw = b"00:00:01,000 --> 00:00:04,000";
        let overlapping = [
            patch(0, ByteSpan::new(0, 12), ByteSpan::new(17, 29), 0, 1),
            patch(1, ByteSpan::new(5, 12), ByteSpan::new(17, 29), 0, 1),
        ];
        assert!(apply_patches(raw, &overlapping, SubtitleFormat::Srt).is_err());

        let out_of_bounds = [patch(0, ByteSpan::new(0, 12), ByteSpan::new(17, 999), 0, 1)];
        assert!(apply_patches(raw, &out_of_bounds, SubtitleFormat::Srt).is_err());

        let inverted = [patch(0, ByteSpan::new(12, 0), ByteSpan::new(17, 29), 0, 1)];
        assert!(apply_patches(raw, &inverted, SubtitleFormat::Srt).is_err());
        assert!(validate_patches(raw.len(), &inverted).is_err());
    }

    #[test]
    fn negative_times_clamp_and_never_invert() {
        let raw = b"00:00:01,000 --> 00:00:04,000\nHello";
        // Direct patch asking for a negative, inverted interval.
        let patches = [patch(
            0,
            ByteSpan::new(0, 12),
            ByteSpan::new(17, 29),
            -2_000,
            -5_000,
        )];
        let out = apply_patches(raw, &patches, SubtitleFormat::Srt).unwrap();
        assert_eq!(out, b"00:00:00,000 --> 00:00:00,000\nHello".to_vec());
    }

    fn parsed_one(kind: EventKind) -> ParsedSubtitle {
        ParsedSubtitle {
            format: SubtitleFormat::Srt,
            events: vec![DialogueEvent {
                index: 0,
                kind,
                start: TimeMs::new(1_000),
                end: TimeMs::new(4_000),
                start_span: ByteSpan::new(0, 12),
                end_span: ByteSpan::new(17, 29),
                text: String::new(),
            }],
        }
    }

    #[test]
    fn apply_sync_model_moves_only_movable_events() {
        let raw = b"00:00:01,000 --> 00:00:04,000\nHello";
        let shifted = b"00:00:02,000 --> 00:00:05,000\nHello".to_vec();

        // Dialogue moves.
        let out = parsed_one(EventKind::Dialogue)
            .apply_sync_model(raw, &SyncModel::constant(1_000))
            .unwrap();
        assert_eq!(out, shifted);

        // Signs/effects move with the model too (they are excluded from
        // VAD matching, not from being re-timed).
        let out = parsed_one(EventKind::SignOrEffect)
            .apply_sync_model(raw, &SyncModel::constant(1_000))
            .unwrap();
        assert_eq!(out, shifted);

        // Comments never move and are never patched.
        let out = parsed_one(EventKind::Comment)
            .apply_sync_model(raw, &SyncModel::constant(1_000))
            .unwrap();
        assert_eq!(out, raw.to_vec());

        // A zero model is an exact identity for movable events as well.
        let out = parsed_one(EventKind::Dialogue)
            .apply_sync_model(raw, &SyncModel::constant(0))
            .unwrap();
        assert_eq!(out, raw.to_vec());
    }

    #[test]
    fn patch_construction_validation_and_rendering() {
        let patch = SubtitlePatch::new(
            3,
            ByteSpan::new(10, 22),
            ByteSpan::new(27, 39),
            TimeMs::new(1_500),
            TimeMs::new(3_723_450),
        )
        .unwrap();
        assert_eq!(patch.render_start(SubtitleFormat::Srt), "00:00:01,500");
        assert_eq!(patch.render_end(SubtitleFormat::Ass), "1:02:03.45");

        let inverted = SubtitlePatch::new(
            0,
            ByteSpan::new(22, 10),
            ByteSpan::new(27, 39),
            TimeMs::ZERO,
            TimeMs::ZERO,
        );
        assert!(inverted.is_err());

        let overlapping = SubtitlePatch::new(
            0,
            ByteSpan::new(10, 30),
            ByteSpan::new(27, 39),
            TimeMs::ZERO,
            TimeMs::ZERO,
        );
        assert!(overlapping.is_err());
    }
}
