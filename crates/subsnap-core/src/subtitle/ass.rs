//! Lossless `.ass` / `.ssa` parser.
//!
//! Only the `[Events]` section is interpreted; every other section
//! (`[Script Info]`, `[Aegisub Project Garbage]`, `[V4+ Styles]`,
//! `[V4 Styles]`, `[Fonts]`, `[Graphics]`, …) is ignored by the parser and
//! therefore preserved byte-for-byte by the patch engine.
//!
//! The `[Events]` `Format:` line is parsed dynamically — column indices
//! for `Start`, `End`, `Style`, `Name`, `Effect` and `Text` are never
//! hardcoded, so non-standard column orders and the SSA `Marked` column
//! work. `Text` is always the last column and may itself contain commas:
//! event lines are split on the first `columns - 1` commas only.

use std::collections::HashSet;

use super::classifier::classify_ass_event;
use super::patch::apply_patches;
use super::{
    decode_source, detect_format, parse_error, source_lines, ParsedSubtitle, SourceLine,
    SubtitleFormat, SubtitleParser, SubtitlePatch,
};
use crate::error::{Result, SubsnapError};
use crate::types::{ByteSpan, DialogueEvent, TimeMs};

/// Parser for Advanced SubStation Alpha (`.ass`) and legacy
/// SubStation Alpha (`.ssa`) files. The two formats share the `[Events]`
/// record grammar this parser needs; they differ only in which format the
/// resulting [`ParsedSubtitle`] is stamped with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssParser {
    format: SubtitleFormat,
}

/// Alias emphasising the legacy SSA flavour of [`AssParser`].
pub type SsaParser = AssParser;

impl AssParser {
    /// Creates an ASS parser.
    pub const fn ass() -> Self {
        Self {
            format: SubtitleFormat::Ass,
        }
    }

    /// Creates an SSA parser.
    pub const fn ssa() -> Self {
        Self {
            format: SubtitleFormat::Ssa,
        }
    }

    /// Creates a parser for `format`, or `None` for the SRT format (use
    /// [`super::SrtParser`] instead).
    pub const fn new(format: SubtitleFormat) -> Option<Self> {
        match format {
            SubtitleFormat::Ass => Some(Self::ass()),
            SubtitleFormat::Ssa => Some(Self::ssa()),
            SubtitleFormat::Srt => None,
        }
    }
}

impl Default for AssParser {
    fn default() -> Self {
        Self::ass()
    }
}

/// Dynamic `[Events]` column layout from a `Format:` line.
struct EventFormat {
    /// Lower-cased, trimmed column names in file order.
    columns: Vec<String>,
    start_index: usize,
    end_index: usize,
    text_index: usize,
    style_index: Option<usize>,
    effect_index: Option<usize>,
}

impl EventFormat {
    fn parse(line: &SourceLine<'_>) -> Result<Self> {
        let Some(colon) = line.text.find(':') else {
            return Err(parse_error(
                "ass",
                format!("malformed Format line {}: missing ':'", line.number),
            ));
        };
        let columns: Vec<String> = line.text[colon + 1..]
            .split(',')
            .map(|column| column.trim().to_ascii_lowercase())
            .filter(|column| !column.is_empty())
            .collect();

        let mut seen: HashSet<&str> = HashSet::new();
        for column in &columns {
            if !seen.insert(column.as_str()) {
                return Err(parse_error(
                    "ass",
                    format!("duplicate column {column:?} in Format line {}", line.number),
                ));
            }
        }
        let find = |name: &str| columns.iter().position(|column| column == name);
        let (Some(start_index), Some(end_index), Some(text_index)) =
            (find("start"), find("end"), find("text"))
        else {
            return Err(parse_error(
                "ass",
                format!(
                    "Format line {} must define Start, End and Text columns: {columns:?}",
                    line.number
                ),
            ));
        };
        if text_index != columns.len() - 1 {
            return Err(parse_error(
                "ass",
                format!(
                    "Text must be the last column in the Format line {} (columns: {columns:?})",
                    line.number
                ),
            ));
        }
        let style_index = find("style");
        let effect_index = find("effect");
        Ok(Self {
            columns,
            start_index,
            end_index,
            text_index,
            style_index,
            effect_index,
        })
    }

    /// Splits one event line's field data into raw column segments.
    ///
    /// Returns `(start, end)` byte ranges *within the data string* (the
    /// part after `Dialogue:`): the first `columns - 1` commas delimit the
    /// leading columns and the remainder — commas included — is `Text`.
    fn segments(&self, data: &str, line_number: usize) -> Result<Vec<(usize, usize)>> {
        let mut segments = Vec::with_capacity(self.columns.len());
        let mut cursor = 0usize;
        for _ in 1..self.columns.len() {
            match data[cursor..].find(',') {
                Some(relative) => {
                    let comma = cursor + relative;
                    segments.push((cursor, comma));
                    cursor = comma + 1;
                }
                None => {
                    return Err(parse_error(
                        "ass",
                        format!(
                            "event line {line_number} has fewer fields than the {} Format columns",
                            self.columns.len()
                        ),
                    ));
                }
            }
        }
        segments.push((cursor, data.len()));
        Ok(segments)
    }
}

/// Trims spaces/tabs from a raw field segment. `segment_start` is the
/// segment's absolute byte offset in the source buffer.
fn trimmed_field(segment_start: usize, segment: &str) -> (ByteSpan, &str) {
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

/// If `line` is a section header (`[Events]`), returns its normalized name.
fn section_name(line: &SourceLine<'_>) -> Option<String> {
    let trimmed = line.text.trim();
    let inner = trimmed.strip_prefix('[')?.strip_suffix(']')?;
    Some(inner.trim().to_ascii_lowercase())
}

/// Parses one `Dialogue:`/`Comment:` line using the dynamic format.
fn parse_event_line(
    line: &SourceLine<'_>,
    format: &EventFormat,
    is_comment: bool,
    index: usize,
) -> Result<DialogueEvent> {
    let colon = line
        .text
        .find(':')
        .expect("callers only pass lines containing ':'");
    let data_start_in_line = colon + 1;
    let data = &line.text[data_start_in_line..];
    let data_start_abs = line.start + data_start_in_line;
    let segments = format.segments(data, line.number)?;

    let field = |column_index: usize| -> (ByteSpan, &str) {
        let (local_start, local_end) = segments[column_index];
        let segment = &data[local_start..local_end];
        trimmed_field(data_start_abs + local_start, segment)
    };

    let parse_timestamp = |column_index: usize, label: &str| -> Result<(TimeMs, ByteSpan)> {
        let (span, token) = field(column_index);
        let value = TimeMs::parse_ass_timestamp(token).map_err(|error| {
            parse_error(
                "ass",
                format!(
                    "malformed {label} timestamp {token:?} on line {}: {error}",
                    line.number
                ),
            )
        })?;
        Ok((value, span))
    };

    let (start, start_span) = parse_timestamp(format.start_index, "start")?;
    let (end, end_span) = parse_timestamp(format.end_index, "end")?;

    let style = format
        .style_index
        .map(|column| field(column).1)
        .unwrap_or("");
    let effect = format
        .effect_index
        .map(|column| field(column).1)
        .unwrap_or("");
    let (text_local_start, text_local_end) = segments[format.text_index];
    let text = &data[text_local_start..text_local_end];

    let kind = if is_comment {
        super::EventKind::Comment
    } else {
        classify_ass_event(style, effect, text)
    };

    Ok(DialogueEvent {
        index,
        kind,
        start,
        end,
        start_span,
        end_span,
        text: text.to_string(),
    })
}

/// Parses raw ASS/SSA bytes into events with byte spans.
///
/// # Errors
///
/// Returns [`SubsnapError::Parse`] when the content is clearly another
/// format, when `[Events]` has events before any `Format:` line, when the
/// `Format:` line is unusable (missing/duplicate columns, `Text` not last),
/// when an event line has too few fields, or when a timestamp is malformed.
/// Encoding errors (UTF-16 BOM, invalid UTF-8) propagate from
/// [`decode_source`].
pub fn parse_ass(raw: &[u8]) -> Result<ParsedSubtitle> {
    AssParser::ass().parse(raw)
}

/// Parses raw ASS/SSA bytes with an explicitly declared flavour.
///
/// [`ParsedSubtitle::format`] is stamped from content detection, except
/// that an SSA parser always stamps [`SubtitleFormat::Ssa`].
fn parse_with_parser(raw: &[u8], parser: AssParser) -> Result<ParsedSubtitle> {
    let detected_format = match detect_format(raw, None) {
        Ok(format) => {
            if format == SubtitleFormat::Srt {
                return Err(parse_error("ass", "content looks like srt, not ass/ssa"));
            }
            format
        }
        Err(SubsnapError::UnsupportedSubtitleFormat { .. }) => parser.format,
        Err(error) => return Err(error),
    };
    let format = if parser.format == SubtitleFormat::Ssa {
        SubtitleFormat::Ssa
    } else {
        detected_format
    };

    let (text, content_offset) = decode_source(raw)?;
    let lines = source_lines(text, content_offset);

    let mut events: Vec<DialogueEvent> = Vec::new();
    let mut current_section: Option<String> = None;
    let mut event_format: Option<EventFormat> = None;

    for line in &lines {
        if let Some(section) = section_name(line) {
            current_section = Some(section);
            continue;
        }
        if current_section.as_deref() != Some("events") {
            continue;
        }

        let trimmed_start = line.text.trim_start_matches([' ', '\t']);
        let Some(colon) = trimmed_start.find(':') else {
            continue;
        };
        let keyword = trimmed_start[..colon].trim().to_ascii_lowercase();
        match keyword.as_str() {
            "format" => {
                event_format = Some(EventFormat::parse(line)?);
            }
            "dialogue" | "comment" => {
                let Some(event_format_ref) = event_format.as_ref() else {
                    return Err(parse_error(
                        "ass",
                        format!(
                            "{} event on line {} appears before any Format line in [Events]",
                            if keyword == "comment" {
                                "Comment"
                            } else {
                                "Dialogue"
                            },
                            line.number
                        ),
                    ));
                };
                let event =
                    parse_event_line(line, event_format_ref, keyword == "comment", events.len())?;
                events.push(event);
            }
            _ => {
                // Picture/Sound/Movie/Command/... and any other event
                // lines are preserved untouched and yield no event record.
            }
        }
    }

    Ok(ParsedSubtitle { format, events })
}

impl SubtitleParser for AssParser {
    fn format(&self) -> SubtitleFormat {
        self.format
    }

    fn parse(&self, raw: &[u8]) -> Result<ParsedSubtitle> {
        parse_with_parser(raw, *self)
    }

    fn format_timestamp(&self, instant: TimeMs) -> String {
        instant.to_ass_timestamp()
    }

    fn apply_patches(&self, raw: &[u8], patches: &[SubtitlePatch]) -> Result<Vec<u8>> {
        apply_patches(raw, patches, self.format)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle::EventKind;

    fn span_text(raw: &[u8], span: ByteSpan) -> &str {
        std::str::from_utf8(span.slice(raw).unwrap()).unwrap()
    }

    const SAMPLE: &str = "[Script Info]\nTitle: t\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n[Fonts]\nAAAAfakefontdata\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:04.00,Default,,0,0,0,,Merhaba, dünya, virgüllü metin\nComment: 0,0:00:01.50,0:00:03.50,Default,,0,0,0,,Yorum\nDialogue: 1,0:00:05.00,0:00:07.00,Sign,,0,0,0,,{\\pos(320,120)}Tabela\n";

    #[test]
    fn parses_events_with_dynamic_format() {
        let parsed = AssParser::ass().parse(SAMPLE.as_bytes()).unwrap();
        assert_eq!(parsed.format, SubtitleFormat::Ass);
        assert_eq!(parsed.events.len(), 3);

        let dialogue = &parsed.events[0];
        assert_eq!(dialogue.start, TimeMs::new(1_000));
        assert_eq!(dialogue.end, TimeMs::new(4_000));
        assert_eq!(
            span_text(SAMPLE.as_bytes(), dialogue.start_span),
            "0:00:01.00"
        );
        assert_eq!(
            span_text(SAMPLE.as_bytes(), dialogue.end_span),
            "0:00:04.00"
        );
        assert_eq!(dialogue.text, "Merhaba, dünya, virgüllü metin");
        assert_eq!(dialogue.kind, EventKind::Dialogue);

        assert_eq!(parsed.events[1].kind, EventKind::Comment);
        assert_eq!(parsed.events[2].kind, EventKind::SignOrEffect);
    }

    #[test]
    fn non_standard_column_order_and_spaces_around_commas() {
        // Style before Start/End, Marked first, spaces around commas: the
        // timestamp spans must exclude those spaces.
        let raw = "[Events]\nFormat: Marked, Style, End, Start, Effect, Text\nDialogue: Marked=0, Default , 0:00:04.00 , 0:00:01.00, ,Gecikmeli metin\n";
        let parsed = parse_ass(raw.as_bytes()).unwrap();
        let event = &parsed.events[0];
        assert_eq!(event.start, TimeMs::new(1_000));
        assert_eq!(event.end, TimeMs::new(4_000));
        assert_eq!(span_text(raw.as_bytes(), event.start_span), "0:00:01.00");
        assert_eq!(span_text(raw.as_bytes(), event.end_span), "0:00:04.00");
        assert_eq!(event.kind, EventKind::Dialogue);
    }

    #[test]
    fn malformed_ass_inputs_are_rejected() {
        // Event before any Format line.
        let no_format = "[Events]\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Metin\n";
        assert!(parse_ass(no_format.as_bytes()).is_err());
        // Text not last.
        let text_not_last =
            "[Events]\nFormat: Text, Start, End\nDialogue: x,0:00:01.00,0:00:02.00\n";
        assert!(parse_ass(text_not_last.as_bytes()).is_err());
        // Missing End column.
        let missing_end =
            "[Events]\nFormat: Start, Style, Text\nDialogue: 0:00:01.00,Default,Metin\n";
        assert!(parse_ass(missing_end.as_bytes()).is_err());
        // Too few fields for the declared format.
        let too_few = "[Events]\nFormat: Layer, Start, End, Style, Text\nDialogue: 0,0:00:01.00\n";
        assert!(parse_ass(too_few.as_bytes()).is_err());
        // Corrupt timestamp.
        let corrupt = "[Events]\nFormat: Start, End, Text\nDialogue: 0:00:XX.00,0:00:02.00,Metin\n";
        assert!(parse_ass(corrupt.as_bytes()).is_err());
        // SRT content fed to the ASS parser.
        assert!(parse_ass(b"1\n00:00:01,000 --> 00:00:02,000\nHi\n").is_err());
    }

    #[test]
    fn fonts_block_lines_are_not_events() {
        // The SAMPLE [Fonts] payload contains no Dialogue: prefix; a fake
        // one inside [Fonts] must still be ignored because of the section.
        let raw = "[Fonts]\nDialogue: not-an-event\n\n[Events]\nFormat: Start, End, Text\nDialogue: 0:00:01.00,0:00:02.00,Gerçek\n";
        let parsed = parse_ass(raw.as_bytes()).unwrap();
        assert_eq!(parsed.events.len(), 1);
        assert_eq!(parsed.events[0].text, "Gerçek");
    }
}
