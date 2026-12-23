//! Lossless `.srt` parser.
//!
//! The parser works on the raw bytes: it only *reads* line and timestamp
//! spans, it never rebuilds the file. Both CRLF and LF endings are
//! supported, the millisecond separator may be `,` or `.`, and anything on
//! the timestamp line after the end time (for example `X1:...` coordinates)
//! is preserved simply by never being part of a span.

use super::classifier::classify_srt_text;
use super::patch::apply_patches;
use super::{
    decode_source, detect_format, parse_error, source_lines, ParsedSubtitle, SourceLine,
    SubtitleFormat, SubtitleParser, SubtitlePatch,
};
use crate::error::Result;
use crate::types::{ByteSpan, DialogueEvent, TimeMs};

/// Parser for SubRip (`.srt`) files.
#[derive(Debug, Default, Clone, Copy)]
pub struct SrtParser;

impl SrtParser {
    /// Creates the SRT parser.
    pub const fn new() -> Self {
        Self
    }
}

/// A parsed timestamp line: both times plus their exact byte spans.
struct TimestampLine {
    start: TimeMs,
    end: TimeMs,
    start_span: ByteSpan,
    end_span: ByteSpan,
}

/// Trims ASCII spaces/tabs from both ends of `segment` (which starts at
/// absolute byte offset `segment_start`) and returns the span of the
/// remaining token together with the token text.
fn trimmed_token_span(segment_start: usize, segment: &str) -> (ByteSpan, &str) {
    let bytes = segment.as_bytes();
    let mut start = 0;
    while start < bytes.len() && (bytes[start] == b' ' || bytes[start] == b'\t') {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && (bytes[end - 1] == b' ' || bytes[end - 1] == b'\t') {
        end -= 1;
    }
    (
        ByteSpan::new(segment_start + start, segment_start + end),
        &segment[start..end],
    )
}

/// Attempts to parse `line` as an SRT timestamp line.
///
/// Returns `Ok(None)` when the line contains no `-->` at all (it is some
/// other line), and a [`SubsnapError::Parse`] when it looks like a timestamp
/// line but either token is malformed.
fn try_parse_timestamp_line(line: &SourceLine<'_>) -> Result<Option<TimestampLine>> {
    let Some(arrow) = line.text.find("-->") else {
        return Ok(None);
    };
    let line_number = line.number;
    let parse_token = |token: &str, label: &str| -> Result<TimeMs> {
        TimeMs::parse_srt_timestamp(token).map_err(|error| {
            parse_error(
                "srt",
                format!("malformed {label} timestamp {token:?} on line {line_number}: {error}"),
            )
        })
    };

    let (start_span, start_token) = trimmed_token_span(line.start, &line.text[..arrow]);
    let right_start = arrow + 3;
    let (end_span, end_token) =
        trimmed_token_span(line.start + right_start, &line.text[right_start..]);
    // A trailing position suffix (`X1:...`) may follow the end token after
    // whitespace; the token is only the first whitespace-delimited word.
    let end_token = end_token.split([' ', '\t']).next().unwrap_or("");
    let end_span = ByteSpan::new(end_span.start, end_span.start + end_token.len());

    let start = parse_token(start_token, "start")?;
    let end = parse_token(end_token, "end")?;
    Ok(Some(TimestampLine {
        start,
        end,
        start_span,
        end_span,
    }))
}

/// Whether `line` is a bare SRT sequence number.
fn is_sequence_line(line: &SourceLine<'_>) -> bool {
    let trimmed = line.text.trim();
    !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit())
}

/// Parses raw SRT bytes into events with byte spans.
///
/// # Errors
///
/// Returns [`SubsnapError::Parse`] for a malformed timestamp line, content
/// outside a cue, or a sequence number not followed by a timestamp line;
/// encoding errors (UTF-16 BOM, invalid UTF-8) propagate from
/// [`decode_source`].
pub fn parse_srt(raw: &[u8]) -> Result<ParsedSubtitle> {
    // Fail closed when the content clearly belongs to another format.
    if let Ok(detected) = detect_format(raw, None) {
        if detected != SubtitleFormat::Srt {
            return Err(parse_error(
                "srt",
                format!("content looks like {detected}, not srt"),
            ));
        }
    }
    let (text, content_offset) = decode_source(raw)?;
    let lines = source_lines(text, content_offset);

    let mut events: Vec<DialogueEvent> = Vec::new();
    let mut index = 0usize;
    while index < lines.len() {
        if lines[index].text.trim().is_empty() {
            index += 1;
            continue;
        }

        // Optional sequence number line.
        let mut timestamp_index = index;
        if is_sequence_line(&lines[index]) {
            timestamp_index = index + 1;
            if timestamp_index >= lines.len() {
                let line_number = index + 1;
                return Err(parse_error(
                    "srt",
                    format!(
                        "sequence number on line {line_number} is not followed by a timestamp line"
                    ),
                ));
            }
        }

        let Some(timestamp) = try_parse_timestamp_line(&lines[timestamp_index])? else {
            let line_number = timestamp_index + 1;
            let preview = lines[timestamp_index].text;
            return Err(parse_error(
                "srt",
                format!(
                    "expected a timestamp line at line {line_number}, found {preview:.40?} outside a cue"
                ),
            ));
        };
        index = timestamp_index + 1;

        // Cue text until a blank line, the next cue, or EOF.
        let mut text_parts: Vec<&str> = Vec::new();
        while index < lines.len() && !lines[index].text.trim().is_empty() {
            if try_parse_timestamp_line(&lines[index])?.is_some() {
                break;
            }
            if is_sequence_line(&lines[index])
                && index + 1 < lines.len()
                && lines[index + 1].text.contains("-->")
            {
                break;
            }
            text_parts.push(lines[index].text);
            index += 1;
        }

        let text = text_parts.join("\n");
        let kind = classify_srt_text(&text);
        events.push(DialogueEvent {
            index: events.len(),
            kind,
            start: timestamp.start,
            end: timestamp.end,
            start_span: timestamp.start_span,
            end_span: timestamp.end_span,
            text,
        });
    }

    Ok(ParsedSubtitle {
        format: SubtitleFormat::Srt,
        events,
    })
}

impl SubtitleParser for SrtParser {
    fn format(&self) -> SubtitleFormat {
        SubtitleFormat::Srt
    }

    fn parse(&self, raw: &[u8]) -> Result<ParsedSubtitle> {
        parse_srt(raw)
    }

    fn format_timestamp(&self, instant: TimeMs) -> String {
        instant.to_srt_timestamp()
    }

    fn apply_patches(&self, raw: &[u8], patches: &[SubtitlePatch]) -> Result<Vec<u8>> {
        apply_patches(raw, patches, SubtitleFormat::Srt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle::EventKind;

    fn span_text(raw: &[u8], span: ByteSpan) -> &str {
        std::str::from_utf8(span.slice(raw).unwrap()).unwrap()
    }

    #[test]
    fn parses_crlf_bom_and_coordinates() {
        let mut raw: Vec<u8> = vec![0xEF, 0xBB, 0xBF];
        raw.extend_from_slice(
            b"1\r\n00:00:01,000 --> 00:00:04,000 X1:000 Y1:020\r\nHello <i>world</i>\r\n\r\n2\r\n00:00:05.500 --> 00:00:07.250\r\n[m\xc3\xbczik]\r\n",
        );
        let parsed = SrtParser::new().parse(&raw).unwrap();
        assert_eq!(parsed.format, SubtitleFormat::Srt);
        assert_eq!(parsed.events.len(), 2);

        let first = &parsed.events[0];
        assert_eq!(first.start, TimeMs::new(1_000));
        assert_eq!(first.end, TimeMs::new(4_000));
        assert_eq!(span_text(&raw, first.start_span), "00:00:01,000");
        assert_eq!(span_text(&raw, first.end_span), "00:00:04,000");
        assert_eq!(first.kind, EventKind::Dialogue);
        assert!(first.text.contains("Hello"));

        let second = &parsed.events[1];
        assert_eq!(second.start, TimeMs::new(5_500));
        assert_eq!(span_text(&raw, second.start_span), "00:00:05.500");
        assert_eq!(second.kind, EventKind::SignOrEffect);
    }

    #[test]
    fn parses_lf_and_missing_trailing_blank() {
        let raw = b"00:00:01,000 --> 00:00:02,000\nNo index\nsecond line";
        let parsed = parse_srt(raw).unwrap();
        assert_eq!(parsed.events.len(), 1);
        assert_eq!(parsed.events[0].text, "No index\nsecond line");
    }

    #[test]
    fn malformed_timestamps_are_rejected() {
        for raw in [
            b"1\n00:00:XX,000 --> 00:00:04,000\nText\n".as_slice(),
            b"1\n00:00:01,000 --> 00:61:04,000\nText\n".as_slice(),
            b"1\n00:00:01 --> 00:00:04,000\nText\n".as_slice(),
            b"1\nnot a timestamp\nText\n".as_slice(),
        ] {
            assert!(parse_srt(raw).is_err(), "input {raw:?} must be rejected");
        }
    }

    #[test]
    fn spaces_around_arrow_are_excluded_from_spans() {
        let raw = b"1\n  00:00:01,000   -->   00:00:04,000  \nText\n";
        let parsed = parse_srt(raw).unwrap();
        let event = &parsed.events[0];
        assert_eq!(span_text(raw, event.start_span), "00:00:01,000");
        assert_eq!(span_text(raw, event.end_span), "00:00:04,000");
    }
}
