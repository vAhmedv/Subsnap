//! Dialogue vs. sign/effect classification.
//!
//! The classifier is deliberately deterministic and explainable. It only
//! ever looks at in-memory copies of event text/style/effect; the original
//! bytes are never touched.
//!
//! An ASS/SSA `Dialogue` event is a [`EventKind::SignOrEffect`] when any
//! *definite* visual signal is present:
//!
//! * a drawing tag `\p1`..`\p9` inside an override block (`\p0` alone is
//!   not a drawing start),
//! * an absolute-positioning tag inside an override block
//!   (`\pos(...)`, `\move(...)`, `\org(...)`),
//! * no visible text left after removing override blocks and HTML tags,
//! * a visual `Effect` value (`karaoke`, `fx`, `template`, `code`), or
//! * a visual token in the `Style` name (token-boundary matched).
//!
//! `\an8` is intentionally **not** a signal by itself: two characters
//! speaking at the same time are commonly placed at the top of the screen
//! with `{\an8}` while remaining real dialogue. Only other visual/style
//! signals classify such a line as a sign, and the `\an8` tag contributes
//! nothing either way.

use super::EventKind;

/// Style tokens that mark an event as typesetting/signs rather than dialogue.
///
/// Matching is token-boundary sensitive and case-insensitive: the style name
/// is split on `_`, `-`, `.`, whitespace and every other non-alphanumeric
/// separator, so `OP_Romaji` and `Sign-Top` match, while `Drop` and
/// `Default_People` (which merely contain the letters `op`) do not.
pub const VISUAL_STYLE_TOKENS: &[&str] = &[
    "sign", "signs", "title", "titles", "op", "ed", "opening", "ending", "karaoke", "kara",
    "romaji", "kanji", "lyric", "lyrics", "caption", "note", "notes", "typeset", "ts", "logo",
    "credit", "credits", "eyecatch", "next", "preview",
];

/// Effect values that mark an event as a visual effect rather than dialogue.
pub const VISUAL_EFFECT_TOKENS: &[&str] = &["karaoke", "fx", "template", "code"];

/// Removes ASS/SSA override blocks (`{...}`) from `text`.
///
/// An unclosed `{` removes everything up to the end of the string. This is
/// an in-memory view for classification only.
pub fn strip_override_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        match after_open.find('}') {
            Some(close) => rest = &after_open[close + 1..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Removes HTML-like tags (`<i>`, `</font>`, …) from `text`.
///
/// An unclosed `<` removes everything up to the end of the string. This is
/// an in-memory view for classification only; a `<` that is ordinary prose
/// (for example `a < b`) is kept when it is not tag-shaped.
pub fn strip_html_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open_rel) = rest.find('<') {
        let after_open = &rest[open_rel + 1..];
        let tag_shaped = after_open
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '/' || c == '!' || c == '?');
        if !tag_shaped {
            // Not a tag: keep everything up to and including this '<'.
            out.push_str(&rest[..=open_rel]);
            rest = after_open;
            continue;
        }
        out.push_str(&rest[..open_rel]);
        match after_open.find('>') {
            Some(close) => rest = &after_open[close + 1..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

/// Returns the text a viewer would actually see: override blocks and HTML
/// tags removed.
pub fn visible_text(text: &str) -> String {
    strip_html_tags(&strip_override_blocks(text))
}

/// Extracts the contents of every `{...}` override block in `text`.
fn override_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('{') {
        let after_open = &rest[open + 1..];
        match after_open.find('}') {
            Some(close) => {
                blocks.push(&after_open[..close]);
                rest = &after_open[close + 1..];
            }
            None => {
                blocks.push(after_open);
                break;
            }
        }
    }
    blocks
}

/// Whether any override block contains a definite visual tag: a drawing
/// tag `\p1`..=`\p9` or a positioning tag `\pos(`, `\move(`, `\org(`.
pub fn text_has_definite_visual_override(text: &str) -> bool {
    for block in override_blocks(text) {
        let lowered = block.to_ascii_lowercase();
        if lowered.contains("\\pos(") || lowered.contains("\\move(") || lowered.contains("\\org(") {
            return true;
        }
        let bytes = lowered.as_bytes();
        for index in 0..bytes.len().saturating_sub(1) {
            if bytes[index] == b'\\'
                && bytes[index + 1] == b'p'
                && index + 2 < bytes.len()
                && (b'1'..=b'9').contains(&bytes[index + 2])
            {
                return true;
            }
        }
    }
    false
}

/// Splits a style/effect name into lowercase alphanumeric tokens.
fn name_tokens(name: &str) -> Vec<String> {
    name.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect()
}

/// Whether `style` contains a visual token (see [`VISUAL_STYLE_TOKENS`]).
pub fn style_has_visual_token(style: &str) -> bool {
    name_tokens(style)
        .iter()
        .any(|token| VISUAL_STYLE_TOKENS.contains(&token.as_str()))
}

/// Whether `effect` contains a visual effect token (see
/// [`VISUAL_EFFECT_TOKENS`]). Token-boundary matched, so `Encode` does not
/// count as `code`.
pub fn effect_is_visual(effect: &str) -> bool {
    name_tokens(effect)
        .iter()
        .any(|token| VISUAL_EFFECT_TOKENS.contains(&token.as_str()))
}

/// Classifies one ASS/SSA `Dialogue` event from its `Style`, `Effect` and
/// raw `Text` fields.
///
/// `{\an8}` alone never makes a line a sign (see module documentation).
pub fn classify_ass_event(style: &str, effect: &str, text: &str) -> EventKind {
    if text_has_definite_visual_override(text)
        || visible_text(text).trim().is_empty()
        || effect_is_visual(effect)
        || style_has_visual_token(style)
    {
        EventKind::SignOrEffect
    } else {
        EventKind::Dialogue
    }
}

/// Whether one cleaned SRT line is entirely a hearing-impaired note rather
/// than spoken dialogue: a fully bracketed/parenthesized note such as
/// `[müzik]` or `(alkış)`, or a music line starting with `♪`.
fn is_sdh_only_line(cleaned_line: &str) -> bool {
    let line = cleaned_line.trim();
    if line.is_empty() {
        return true;
    }
    if line.starts_with('♪') {
        return true;
    }
    (line.starts_with('[') && line.ends_with(']') && line.len() >= 2)
        || (line.starts_with('(') && line.ends_with(')') && line.len() >= 2)
}

/// Classifies one SRT cue's (raw, joined) text.
///
/// HTML tags and ASS override blocks are stripped in memory only. A cue is
/// speech-excluded ([`EventKind::SignOrEffect`]) when nothing visible
/// remains, or when *every* remaining line is entirely an SDH/sound-effect
/// note (`[müzik]`, `(alkış)`, `♪ … ♪`). A cue with any spoken line is
/// [`EventKind::Dialogue`].
pub fn classify_srt_text(text: &str) -> EventKind {
    let cleaned = visible_text(text);
    let lines: Vec<&str> = cleaned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() || lines.iter().all(|line| is_sdh_only_line(line)) {
        EventKind::SignOrEffect
    } else {
        EventKind::Dialogue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn definite_visual_override_tags() {
        assert!(text_has_definite_visual_override(r"{\pos(320,120)}Tabela"));
        assert!(text_has_definite_visual_override(
            r"{\move(100,100,500,100)}Hareketli"
        ));
        assert!(text_has_definite_visual_override(r"{\org(320,120)}X"));
        assert!(text_has_definite_visual_override(r"{\an8\pos(1,2)}X"));
        assert!(text_has_definite_visual_override(
            r"{\p1}m 0 0 l 100 100{\p0}"
        ));
        assert!(text_has_definite_visual_override(r"{\c&HFF0000&\p4}Mümkün"));
        // \p0 alone does not start a drawing.
        assert!(!text_has_definite_visual_override(r"{\p0}Merhaba"));
        // Positioning spellings outside an override block are plain prose.
        assert!(!text_has_definite_visual_override(r"bak: \pos(1,2) dedim"));
        assert!(!text_has_definite_visual_override("düz metin"));
    }

    #[test]
    fn style_token_matching_is_boundary_sensitive() {
        for style in [
            "OP_Romaji",
            "Sign-Top",
            "Default - Opening",
            "sign",
            "Titles",
            "Karaoke.JP",
            "ED (Romaji)",
            "Eyecatch",
            "NextPreview", // one token "nextpreview": must NOT match below
        ] {
            let expected = style != "NextPreview";
            assert_eq!(style_has_visual_token(style), expected, "style {style:?}");
        }
        for style in ["Drop", "People", "Default_People", "Default", "Escape"] {
            assert!(
                !style_has_visual_token(style),
                "style {style:?} contains a visual substring but no visual token"
            );
        }
    }

    #[test]
    fn effect_token_matching() {
        for effect in ["Karaoke", "fx", "FX", "template", "Code", "karaoke-fx"] {
            assert!(effect_is_visual(effect), "effect {effect:?}");
        }
        for effect in ["", "Encode", "Decoder", "None"] {
            assert!(!effect_is_visual(effect), "effect {effect:?}");
        }
    }

    #[test]
    fn ass_classification_decisions() {
        let cases: &[(&str, &str, &str, EventKind)] = &[
            // Plain dialogue.
            ("Default", "", "Merhaba, dünya!", EventKind::Dialogue),
            // an8 alone: real top-of-screen dialogue, NOT a sign.
            (
                "Default",
                "",
                r"{\an8}Üstte konuşan kişi",
                EventKind::Dialogue,
            ),
            // an8 combined with a people style stays dialogue.
            (
                "Default_People",
                "",
                r"{\an8}Konuşan kişi",
                EventKind::Dialogue,
            ),
            // Definite visual overrides.
            (
                "Default",
                "",
                r"{\pos(320,120)}Tabela yazısı",
                EventKind::SignOrEffect,
            ),
            (
                "Default",
                "",
                r"{\move(100,100,500,100)}Hareketli tabela",
                EventKind::SignOrEffect,
            ),
            (
                "Default",
                "",
                r"{\p1}m 0 0 l 100 100{\p0}",
                EventKind::SignOrEffect,
            ),
            // Nothing visible after overrides are removed.
            ("Default", "", r"{\an8}   ", EventKind::SignOrEffect),
            ("Default", "", "", EventKind::SignOrEffect),
            // \p0 with real text is dialogue.
            ("Default", "", r"{\p0}Normal satır", EventKind::Dialogue),
            // Style-token signs.
            (
                "OP_Romaji",
                "",
                r"{\k50}Romaji şarkı sözü",
                EventKind::SignOrEffect,
            ),
            ("Sign-Top", "", "Üst yazı", EventKind::SignOrEffect),
            ("People", "", "Konuşma", EventKind::Dialogue),
            // Effect-column signs.
            ("Default", "Karaoke", "Söz", EventKind::SignOrEffect),
            ("Default", "Template", "Şablon", EventKind::SignOrEffect),
            ("Default", "", "Efekt yok", EventKind::Dialogue),
        ];
        for (style, effect, text, expected) in cases {
            assert_eq!(
                classify_ass_event(style, effect, text),
                *expected,
                "style={style:?} effect={effect:?} text={text:?}"
            );
        }
    }

    #[test]
    fn srt_classification_decisions() {
        let sign_cases = [
            "[müzik]",
            "[müzik çalıyor]",
            "(alkış)",
            "♪ şarkı sözü ♪",
            "<i>[müzik]</i>",
            "{\\an8}[müzik]",
            "<i></i>",
            "",
            "[müzik]\n[alkış]",
        ];
        for text in sign_cases {
            assert_eq!(
                classify_srt_text(text),
                EventKind::SignOrEffect,
                "text {text:?}"
            );
        }
        let dialogue_cases = [
            "Merhaba dünya",
            "<i>İyi akşamlar.</i>",
            "[müzik]\nHerkes şarkı söylüyor",
            "[Kaan] Merhaba!",
            "(fısıldayarak) Sana bir şey söyleyeceğim.",
        ];
        for text in dialogue_cases {
            assert_eq!(
                classify_srt_text(text),
                EventKind::Dialogue,
                "text {text:?}"
            );
        }
    }

    #[test]
    fn tag_stripping_views() {
        assert_eq!(
            visible_text(r"{\an8}<i>Merhaba</i> {sonra} {nokta}"),
            "Merhaba  "
        );
        assert_eq!(strip_override_blocks(r"{\pos(1,2)}abc{def"), "abc");
        assert_eq!(strip_html_tags("a < b ve <b>kalın</b>"), "a < b ve kalın");
    }
}
