//! Subtitle formats, lossless parsers, classification and patching.
//!
//! Invariant (see `ARCHITECTURE.md`): a subtitle file is **never**
//! re-serialized from an AST. Parsers read the raw bytes once, record
//! [`DialogueEvent`]s together with the [`ByteSpan`] of each timestamp,
//! and alignment results are applied by rewriting only those spans.
//! BOMs, CRLF/LF line endings, `[Script Info]`, `[V4+ Styles]`, `[Fonts]`,
//! `[Aegisub Project Garbage]`, comments and override tags therefore
//! survive untouched.
//!
//! Module map:
//!
//! * [`srt`] — lossless `.srt` parser, [`SrtParser`].
//! * [`ass`] — lossless `.ass`/`.ssa` parser, [`AssParser`]/[`SsaParser`],
//!   with a dynamically parsed `[Events]` `Format:` line.
//! * [`classifier`] — dialogue vs. sign/effect classification.
//! * [`patch`] — the surgical byte-span patch engine and
//!   [`apply_sync_model`] for whole-file re-timing.
//!
//! Two event views matter to later phases (see [`ParsedSubtitle`]):
//! only [`EventKind::Dialogue`] events feed VAD matching, while dialogue
//! plus signs/effects are the *movable* events whose timestamps a
//! [`SyncModel`](crate::types::SyncModel) still shifts. Comments never move.
//!
//! [`DialogueEvent`]: crate::types::DialogueEvent
//! [`ByteSpan`]: crate::types::ByteSpan

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Result, SubsnapError};
use crate::types::{DialogueEvent, TimeMs};

pub mod ass;
pub mod classifier;
pub mod patch;
pub mod srt;

pub use ass::{parse_ass, AssParser, SsaParser};
pub use classifier::{
    classify_ass_event, classify_srt_text, effect_is_visual, strip_html_tags,
    strip_override_blocks, style_has_visual_token, text_has_definite_visual_override, visible_text,
};
pub use patch::{apply_patches, apply_sync_model, validate_patches, SubtitlePatch};
pub use srt::{parse_srt, SrtParser};

/// A subtitle container format understood by `subsnap`.
///
/// `Ssa` is kept distinct from `Ass` because legacy `.ssa` files differ in
/// header layout (`[V4 Styles]`, the `Marked` column), although the
/// `[Events]` record grammar and patching approach are shared with ASS.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SubtitleFormat {
    /// SubRip (`.srt`): comma-separated millisecond timestamps.
    Srt,
    /// Advanced SubStation Alpha (`.ass`): centisecond timestamps.
    Ass,
    /// Legacy SubStation Alpha (`.ssa`): centisecond timestamps.
    Ssa,
}

impl SubtitleFormat {
    /// Returns the canonical lower-case extension (`"srt"`, `"ass"`, `"ssa"`).
    pub const fn extension(&self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Ass => "ass",
            Self::Ssa => "ssa",
        }
    }

    /// Looks up a format from a file extension, with or without a leading
    /// dot and in any letter case. Returns `None` for unknown extensions.
    pub fn from_extension(extension: &str) -> Option<Self> {
        let normalized = extension.strip_prefix('.').unwrap_or(extension);
        match normalized.to_ascii_lowercase().as_str() {
            "srt" => Some(Self::Srt),
            "ass" => Some(Self::Ass),
            "ssa" => Some(Self::Ssa),
            _ => None,
        }
    }

    /// Looks up a format from a path's extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()?.to_str().and_then(Self::from_extension)
    }

    /// Renders a timestamp in this format's syntax.
    ///
    /// ASS/SSA rendering rounds to the nearest centisecond (never
    /// truncates, which would bias every shifted cue by up to -9 ms).
    pub fn format_timestamp(&self, instant: TimeMs) -> String {
        match self {
            Self::Srt => instant.to_srt_timestamp(),
            Self::Ass | Self::Ssa => instant.to_ass_timestamp(),
        }
    }

    /// Detects the format of `raw`, using `path`'s extension as a hint.
    ///
    /// Delegates to [`detect_format`].
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::Parse`] for UTF-16 BOMs, invalid UTF-8, and
    /// extension/content family mismatches; and
    /// [`SubsnapError::UnsupportedSubtitleFormat`] when neither content nor
    /// extension identifies a supported format.
    pub fn detect(raw: &[u8], path: Option<&Path>) -> Result<Self> {
        detect_format(raw, path)
    }
}

impl std::fmt::Display for SubtitleFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.extension())
    }
}

/// Classification of a parsed subtitle event.
///
/// Only [`EventKind::Dialogue`] lines are spoken subtitles and therefore
/// alignment (VAD matching) candidates. Signs/effects are bound to the
/// *picture*, not to speech, so they are excluded from matching — but
/// their timestamps still move with the local sync model (see
/// [`EventKind::is_movable`]). ASS `Comment:` lines are never moved and
/// never patched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    /// A spoken subtitle line; the only VAD-matching candidate.
    Dialogue,
    /// On-screen or non-speech text: ASS signs/typesetting, vector
    /// drawings, karaoke, and SRT hearing-impaired/sound-effect captions
    /// such as `[müzik]`. Excluded from VAD matching, still re-timed.
    SignOrEffect,
    /// A non-rendered comment line (ASS `Comment:`). Never moved.
    Comment,
    /// Any other event type (ASS `Picture`, `Sound`, `Movie`, `Command`, …).
    /// Preserved, never aligned, never moved.
    Other,
}

impl EventKind {
    /// Whether events of this kind participate in VAD alignment matching.
    pub const fn is_alignable(&self) -> bool {
        matches!(self, Self::Dialogue)
    }

    /// Whether events of this kind have their timestamps re-timed by a
    /// sync model: dialogue plus signs/effects. Comments and other
    /// preserved-only events never move.
    pub const fn is_movable(&self) -> bool {
        matches!(self, Self::Dialogue | Self::SignOrEffect)
    }

    /// Whether events of this kind are left byte-for-byte untouched.
    pub const fn is_preserved_only(&self) -> bool {
        !self.is_movable()
    }
}

/// The result of parsing a subtitle file's raw bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedSubtitle {
    /// Format that was detected/used for parsing.
    pub format: SubtitleFormat,
    /// All parsed events in file order, including preserved-only kinds.
    pub events: Vec<DialogueEvent>,
}

impl ParsedSubtitle {
    /// Total number of parsed events (all kinds).
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether the file contained no events at all.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Iterates only over alignable dialogue events — the events used for
    /// VAD/speech matching.
    pub fn alignable_events(&self) -> impl Iterator<Item = &DialogueEvent> {
        self.events.iter().filter(|event| event.is_speech())
    }

    /// Alias for [`ParsedSubtitle::alignable_events`]: the speech events.
    pub fn speech_events(&self) -> impl Iterator<Item = &DialogueEvent> {
        self.alignable_events()
    }

    /// Number of alignable dialogue events.
    pub fn alignable_count(&self) -> usize {
        self.alignable_events().count()
    }

    /// Iterates over every *movable* event: dialogue plus signs/effects.
    /// These are the events whose timestamps a sync model re-times.
    /// Comments (and other preserved-only kinds) are excluded.
    pub fn movable_events(&self) -> impl Iterator<Item = &DialogueEvent> {
        self.events.iter().filter(|event| event.kind.is_movable())
    }

    /// Number of movable events (dialogue + signs/effects).
    pub fn movable_count(&self) -> usize {
        self.movable_events().count()
    }
}

/// One raw source line: absolute byte range excluding the line ending,
/// plus its borrowed text. The line ending itself (LF or CRLF) is never
/// part of a line and therefore never touched by patching.
pub(crate) struct SourceLine<'a> {
    /// Absolute byte offset of the first byte of the line. The line's
    /// content ends at `start + text.len()` (before CR/LF).
    pub start: usize,
    /// 1-based line number, for error messages.
    pub number: usize,
    /// The line's text (without its line ending).
    pub text: &'a str,
}

/// Validates `raw` as UTF-8 subtitle text and reports where content starts.
///
/// A UTF-8 BOM is allowed and skipped (`content_offset == 3`); spans
/// produced by parsers still index into the original buffer, BOM included.
/// UTF-16 LE/BE BOMs and invalid UTF-8 are rejected fail-closed.
///
/// # Errors
///
/// Returns [`SubsnapError::Parse`] describing the encoding problem.
pub(crate) fn decode_source(raw: &[u8]) -> Result<(&str, usize)> {
    if raw.starts_with(&[0xFF, 0xFE]) || raw.starts_with(&[0xFE, 0xFF]) {
        return Err(SubsnapError::Parse {
            format: "subtitle encoding".to_string(),
            reason: "UTF-16/UTF-32 byte-order mark detected; convert the subtitle \
                     to UTF-8 first (bytes are never silently reinterpreted)"
                .to_string(),
        });
    }
    let text = std::str::from_utf8(raw).map_err(|error| SubsnapError::Parse {
        format: "subtitle encoding".to_string(),
        reason: format!(
            "invalid UTF-8 at byte {}: {error}; convert the subtitle to UTF-8 first",
            error.valid_up_to()
        ),
    })?;
    let content_offset = if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    Ok((text, content_offset))
}

/// Splits borrowed text into lines with absolute byte ranges.
///
/// Handles LF and CRLF (the `\r` of a CRLF pair is excluded from the line
/// range); a final line without a terminator is included. Offsets are
/// relative to the start of the original buffer: `text` must be the full
/// decoded buffer and `start_offset` the content start within it.
pub(crate) fn source_lines(text: &str, start_offset: usize) -> Vec<SourceLine<'_>> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let mut pos = start_offset;
    while pos < bytes.len() {
        let (content_end, next) = match bytes[pos..].iter().position(|b| *b == b'\n') {
            Some(relative) => {
                let newline = pos + relative;
                let content_end = if newline > pos && bytes[newline - 1] == b'\r' {
                    newline - 1
                } else {
                    newline
                };
                (content_end, newline + 1)
            }
            None => (bytes.len(), bytes.len()),
        };
        lines.push(SourceLine {
            start: pos,
            number: lines.len() + 1,
            text: &text[pos..content_end],
        });
        pos = next;
    }
    lines
}

/// Builds a [`SubsnapError::Parse`] with a format label and reason.
pub(crate) fn parse_error(format: &str, reason: impl Into<String>) -> SubsnapError {
    SubsnapError::Parse {
        format: format.to_string(),
        reason: reason.into(),
    }
}

/// Sniffs the format family from decoded content alone.
///
/// ASS-family content needs `[Events]` plus a script/styles header or an
/// event/format line; `[V4 Styles]` (without `+`) marks legacy SSA. SRT
/// content is recognized by a `-->` timestamp line.
fn sniff_format(text: &str) -> Option<SubtitleFormat> {
    let lowered = text.to_ascii_lowercase();
    let has_events_section = lowered.contains("[events]");
    let has_ass_header = [
        "[script info]",
        "[v4+ styles]",
        "[v4 styles]",
        "[aegisub project garbage]",
    ]
    .iter()
    .any(|header| lowered.contains(header));
    let has_event_line = lowered.lines().any(|line| {
        let line = line.trim();
        line.starts_with("dialogue:")
            || line.starts_with("comment:")
            || (has_events_section && line.starts_with("format:"))
    });
    if has_events_section && (has_ass_header || has_event_line) {
        return Some(if lowered.contains("[v4 styles]") {
            SubtitleFormat::Ssa
        } else {
            SubtitleFormat::Ass
        });
    }
    if lowered.lines().any(|line| line.contains("-->")) {
        return Some(SubtitleFormat::Srt);
    }
    None
}

fn is_ass_family(format: SubtitleFormat) -> bool {
    matches!(format, SubtitleFormat::Ass | SubtitleFormat::Ssa)
}

/// Detects the subtitle format from raw bytes plus an optional path hint.
///
/// Encoding is validated first (UTF-16 BOMs and invalid UTF-8 are rejected
/// fail-closed). Content sniffing takes precedence; a `.ssa` extension
/// disambiguates the ASS family to legacy SSA. An extension from the wrong
/// family (`.srt` over ASS content or vice versa) is a hard error rather
/// than a guess.
///
/// # Errors
///
/// Returns [`SubsnapError::Parse`] for encoding problems and
/// family mismatches, and [`SubsnapError::UnsupportedSubtitleFormat`]
/// when nothing identifies a supported format.
pub fn detect_format(raw: &[u8], path: Option<&Path>) -> Result<SubtitleFormat> {
    let (text, content_offset) = decode_source(raw)?;
    let content = &text[content_offset..];
    let sniffed = sniff_format(content);
    let extension_format = path.and_then(SubtitleFormat::from_path);

    if let Some(content_format) = sniffed {
        if let Some(hint) = extension_format {
            if is_ass_family(hint) != is_ass_family(content_format) {
                return Err(parse_error(
                    "subtitle",
                    format!(
                        "extension .{} suggests {hint} but the content is {content_format}; \
                         refusing to guess (fail-closed)",
                        hint.extension()
                    ),
                ));
            }
            if hint == SubtitleFormat::Ssa {
                return Ok(SubtitleFormat::Ssa);
            }
        }
        return Ok(content_format);
    }
    if let Some(format) = extension_format {
        return Ok(format);
    }
    Err(SubsnapError::UnsupportedSubtitleFormat {
        extension: path
            .and_then(|p| p.extension())
            .and_then(|ext| ext.to_str())
            .unwrap_or("unknown")
            .to_string(),
    })
}

/// Parses raw subtitle bytes, detecting the format from content and the
/// optional path hint.
///
/// # Errors
///
/// Propagates [`detect_format`] errors and the concrete parser's
/// [`SubsnapError::Parse`] failures.
pub fn parse_subtitle(raw: &[u8], path: Option<&Path>) -> Result<ParsedSubtitle> {
    match detect_format(raw, path)? {
        SubtitleFormat::Srt => SrtParser::new().parse(raw),
        SubtitleFormat::Ass => AssParser::ass().parse(raw),
        SubtitleFormat::Ssa => AssParser::ssa().parse(raw),
    }
}

/// Parser and patch applicator for one subtitle format.
///
/// Implementations uphold the lossless contract:
///
/// * [`parse`](SubtitleParser::parse) treats the input as raw bytes and
///   returns events whose spans index into that exact buffer. It does not
///   normalize line endings or strip a BOM.
/// * [`apply_patches`](SubtitleParser::apply_patches) validates every span
///   against the buffer, rejects overlapping patches, applies replacements
///   in one pass, and copies every other byte verbatim — including when a
///   replacement timestamp has a different length than the original.
pub trait SubtitleParser {
    /// The format this parser handles.
    fn format(&self) -> SubtitleFormat;

    /// Parses raw subtitle bytes into events with byte spans.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::Parse`] if the buffer is not a well-formed
    /// subtitle file of this parser's format (including UTF-16 BOMs and
    /// invalid UTF-8).
    fn parse(&self, raw: &[u8]) -> Result<ParsedSubtitle>;

    /// Renders a timestamp in this parser's format syntax.
    fn format_timestamp(&self, instant: TimeMs) -> String;

    /// Applies timestamp patches to the raw buffer, returning a new buffer
    /// that differs from the input only inside the patched spans.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] if any span is out of
    /// bounds, inverted, or overlaps another patch.
    fn apply_patches(&self, raw: &[u8], patches: &[SubtitlePatch]) -> Result<Vec<u8>>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ByteSpan;

    #[test]
    fn format_from_extension() {
        assert_eq!(
            SubtitleFormat::from_extension("srt"),
            Some(SubtitleFormat::Srt)
        );
        assert_eq!(
            SubtitleFormat::from_extension(".ASS"),
            Some(SubtitleFormat::Ass)
        );
        assert_eq!(
            SubtitleFormat::from_extension("ssa"),
            Some(SubtitleFormat::Ssa)
        );
        assert_eq!(SubtitleFormat::from_extension("vtt"), None);
        assert_eq!(
            SubtitleFormat::from_path(Path::new("movie.SRT")),
            Some(SubtitleFormat::Srt)
        );
        assert_eq!(SubtitleFormat::Srt.to_string(), "srt");
    }

    #[test]
    fn format_timestamp_rendering() {
        let instant = TimeMs::new(3_723_450);
        assert_eq!(
            SubtitleFormat::Srt.format_timestamp(instant),
            "01:02:03,450"
        );
        assert_eq!(SubtitleFormat::Ass.format_timestamp(instant), "1:02:03.45");
        assert_eq!(SubtitleFormat::Ssa.format_timestamp(instant), "1:02:03.45");
        // Nearest-centisecond rounding: 1235 ms -> .24, not truncated .23.
        assert_eq!(
            SubtitleFormat::Ass.format_timestamp(TimeMs::new(1_235)),
            "0:00:01.24"
        );
    }

    #[test]
    fn event_kind_moving_and_aligning() {
        assert!(EventKind::Dialogue.is_alignable());
        assert!(EventKind::Dialogue.is_movable());
        assert!(EventKind::SignOrEffect.is_movable());
        assert!(!EventKind::SignOrEffect.is_alignable());
        assert!(EventKind::Comment.is_preserved_only());
        assert!(EventKind::Other.is_preserved_only());
    }

    #[test]
    fn parsed_subtitle_filters() {
        let make = |index: usize, kind: EventKind| DialogueEvent {
            index,
            kind,
            start: TimeMs::ZERO,
            end: TimeMs::ONE_SECOND,
            start_span: ByteSpan::new(0, 1),
            end_span: ByteSpan::new(2, 3),
            text: String::new(),
        };
        let parsed = ParsedSubtitle {
            format: SubtitleFormat::Ass,
            events: vec![
                make(0, EventKind::Dialogue),
                make(1, EventKind::SignOrEffect),
                make(2, EventKind::Dialogue),
                make(3, EventKind::Comment),
                make(4, EventKind::Other),
            ],
        };
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed.alignable_count(), 2);
        assert_eq!(parsed.movable_count(), 3, "dialogue + signs/effects");
        let speech: Vec<usize> = parsed.speech_events().map(|e| e.index).collect();
        assert_eq!(speech, vec![0, 2]);
        let movable: Vec<usize> = parsed.movable_events().map(|e| e.index).collect();
        assert_eq!(movable, vec![0, 1, 2]);
    }

    #[test]
    fn detection_by_content_and_extension() {
        let srt = b"1\n00:00:01,000 --> 00:00:02,000\nHi\n";
        assert_eq!(detect_format(srt, None).unwrap(), SubtitleFormat::Srt);
        assert_eq!(
            detect_format(srt, Some(Path::new("x.srt"))).unwrap(),
            SubtitleFormat::Srt
        );
        // Extension/content family mismatch fails closed.
        assert!(detect_format(srt, Some(Path::new("x.ass"))).is_err());

        let ass = b"[Script Info]\nScriptType: v4.00+\n\n[Events]\nFormat: Start, End, Text\nDialogue: 0:00:01.00,0:00:02.00,Hi\n";
        assert_eq!(detect_format(ass, None).unwrap(), SubtitleFormat::Ass);
        assert_eq!(
            detect_format(ass, Some(Path::new("x.ssa"))).unwrap(),
            SubtitleFormat::Ssa
        );

        let ssa = b"[Script Info]\n\n[V4 Styles]\nFormat: Name\n\n[Events]\nFormat: Marked, Start, End, Text\nDialogue: Marked=0,0:00:01.00,0:00:02.00,Hi\n";
        assert_eq!(detect_format(ssa, None).unwrap(), SubtitleFormat::Ssa);

        // Unknown content without a usable extension is unsupported.
        assert!(matches!(
            detect_format(b"just some text\n", None),
            Err(SubsnapError::UnsupportedSubtitleFormat { .. })
        ));
        // Unknown content with a known extension falls back to it.
        assert_eq!(
            detect_format(b"", Some(Path::new("empty.srt"))).unwrap(),
            SubtitleFormat::Srt
        );
    }

    #[test]
    fn encoding_is_fail_closed() {
        // UTF-16LE BOM.
        let utf16le: &[u8] = b"\xFF\xFE1\x000\x00:\x000\x00:\x00";
        let error = detect_format(utf16le, Some(Path::new("x.srt"))).unwrap_err();
        assert!(error.to_string().contains("UTF-16"), "{error}");
        // UTF-16BE BOM.
        let utf16be: &[u8] = b"\xFE\xFF\x001\x00";
        assert!(detect_format(utf16be, None).is_err());
        // Invalid UTF-8 (a lone continuation byte).
        assert!(detect_format(b"hello \x80 world", None).is_err());
        assert!(parse_subtitle(b"hello \x80 world", Some(Path::new("x.srt"))).is_err());
        // A UTF-8 BOM is fine and skipped for sniffing.
        let mut bommed: Vec<u8> = vec![0xEF, 0xBB, 0xBF];
        bommed.extend_from_slice(b"1\n00:00:01,000 --> 00:00:02,000\nHi\n");
        assert_eq!(detect_format(&bommed, None).unwrap(), SubtitleFormat::Srt);
    }

    #[test]
    fn parse_subtitle_dispatches_by_hint() {
        let parsed = parse_subtitle(
            b"[Events]\nFormat: Start, End, Text\nDialogue: 0:00:01.00,0:00:02.00,Hi\n",
            Some(Path::new("legacy.ssa")),
        )
        .unwrap();
        assert_eq!(parsed.format, SubtitleFormat::Ssa);
        assert_eq!(parsed.events.len(), 1);
    }
}
