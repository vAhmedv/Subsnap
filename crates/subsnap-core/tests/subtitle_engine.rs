//! Phase 1 integration tests for the lossless subtitle engine.
//!
//! These drive the public API against the realistic fixtures in
//! `tests/fixtures/` and assert byte-level preservation: identity output,
//! CRLF/BOM survival, untouched `[Fonts]`/garbage/comment bytes, negative
//! clamping, centisecond rounding and linear/piecewise shifts.

use std::path::PathBuf;

use subsnap_core::subtitle::{
    apply_sync_model, parse_subtitle, AssParser, EventKind, SrtParser, SubtitleFormat,
    SubtitleParser, SubtitlePatch,
};
use subsnap_core::types::{ByteSpan, PiecewiseSegment, SyncModel, TimeMs};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn read_fixture(name: &str) -> Vec<u8> {
    let path = fixture_path(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
}

fn parsed_fixture(name: &str) -> (Vec<u8>, subsnap_core::subtitle::ParsedSubtitle) {
    let raw = read_fixture(name);
    let parsed = parse_subtitle(&raw, Some(&fixture_path(name)))
        .unwrap_or_else(|error| panic!("parsing {name}: {error}"));
    (raw, parsed)
}

fn as_text(raw: &[u8]) -> &str {
    std::str::from_utf8(raw).expect("output must remain valid UTF-8")
}

fn span_text(raw: &[u8], span: ByteSpan) -> &str {
    std::str::from_utf8(span.slice(raw).expect("span in bounds")).expect("span is UTF-8")
}

fn crlf_count(raw: &[u8]) -> usize {
    raw.windows(2).filter(|window| *window == b"\r\n").count()
}

fn lf_count(raw: &[u8]) -> usize {
    raw.iter().filter(|byte| **byte == b'\n').count()
}

#[test]
fn identity_shift_is_byte_for_byte_identical_for_all_fixtures() {
    for name in ["basic_crlf_bom.srt", "anime_complex.ass", "legacy.ssa"] {
        let (raw, parsed) = parsed_fixture(name);
        let out = apply_sync_model(&raw, &parsed, &SyncModel::constant(0))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(out, raw, "{name} must be reproduced byte-for-byte");
        // And via the ParsedSubtitle convenience method.
        let out2 = parsed
            .apply_sync_model(&raw, &SyncModel::identity())
            .unwrap();
        assert_eq!(out2, raw, "{name} identity via method");
    }
}

#[test]
fn srt_fixture_structure_and_classification() {
    let (raw, parsed) = parsed_fixture("basic_crlf_bom.srt");
    assert_eq!(parsed.format, SubtitleFormat::Srt);
    assert_eq!(parsed.events.len(), 5);

    let kinds: Vec<EventKind> = parsed.events.iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![
            EventKind::Dialogue,
            EventKind::SignOrEffect, // [müzik]
            EventKind::SignOrEffect, // ♪ şarkı sözü ♪
            EventKind::Dialogue,
            EventKind::SignOrEffect, // (alkış)
        ]
    );
    assert_eq!(parsed.alignable_count(), 2);
    assert_eq!(
        parsed.movable_count(),
        5,
        "SDH cues still move with the model"
    );

    let first = &parsed.events[0];
    assert_eq!(span_text(&raw, first.start_span), "00:00:01,000");
    assert_eq!(span_text(&raw, first.end_span), "00:00:04,000");
    assert!(first.text.contains("ğüşiöçİĞÜŞÖÇ"));

    let dot_cue = &parsed.events[2];
    assert_eq!(span_text(&raw, dot_cue.start_span), "00:00:10.000");
    assert_eq!(span_text(&raw, dot_cue.end_span), "00:00:12.250");
}

#[test]
fn srt_positive_shift_preserves_bom_crlf_dot_and_coordinates() {
    let (raw, parsed) = parsed_fixture("basic_crlf_bom.srt");
    let out = apply_sync_model(&raw, &parsed, &SyncModel::constant(2_500)).unwrap();
    let text = as_text(&out);

    assert!(out.starts_with(&[0xEF, 0xBB, 0xBF]), "UTF-8 BOM preserved");
    assert_eq!(crlf_count(&out), crlf_count(&raw), "CRLF endings preserved");
    assert_eq!(lf_count(&out), crlf_count(&out), "no bare LF introduced");

    assert!(text.contains("00:00:03,500 --> 00:00:06,500 X1:000 Y1:020"));
    assert!(text.contains("<i>Merhaba Dünya: ğüşiöçİĞÜŞÖÇ</i>"));
    // The dot-separator cue keeps its dots.
    assert!(text.contains("00:00:12.500 --> 00:00:14.750"), "{text}");
    assert!(text.contains("[müzik]"));
    assert!(text.contains("♪ şarkı sözü ♪"));
    assert!(text.contains("(alkış)"));
}

#[test]
fn srt_negative_shift_clamps_at_zero() {
    let (raw, parsed) = parsed_fixture("basic_crlf_bom.srt");
    let out = apply_sync_model(&raw, &parsed, &SyncModel::constant(-5_000)).unwrap();
    let text = as_text(&out);

    assert!(text.contains("00:00:00,000 --> 00:00:00,000 X1:000 Y1:020"));
    assert!(text.contains("00:00:00,000 --> 00:00:02,500"));
    assert!(
        text.contains("00:00:10,000 --> 00:00:12,000"),
        "15s/17s - 5s"
    );
    assert!(!text.contains("-00:"), "no negative timestamps: {text}");
}

#[test]
fn ass_fixture_classification() {
    let (raw, parsed) = parsed_fixture("anime_complex.ass");
    assert_eq!(parsed.format, SubtitleFormat::Ass);
    assert_eq!(parsed.events.len(), 8);

    let kinds: Vec<EventKind> = parsed.events.iter().map(|event| event.kind).collect();
    assert_eq!(
        kinds,
        vec![
            EventKind::Dialogue,     // normal line, commas in text
            EventKind::Comment,      // Comment:
            EventKind::SignOrEffect, // {\pos(...)}
            EventKind::SignOrEffect, // {\move(...)}
            EventKind::SignOrEffect, // {\p1} drawing
            EventKind::Dialogue,     // {\an8} only: real top dialogue
            EventKind::SignOrEffect, // OP_Romaji karaoke
            EventKind::Dialogue,     // Default_People: "op" is not a token
        ]
    );

    let alignable: Vec<usize> = parsed.speech_events().map(|e| e.index).collect();
    assert_eq!(alignable, vec![0, 5, 7]);
    assert_eq!(parsed.movable_count(), 7, "everything except the comment");

    let first = &parsed.events[0];
    assert_eq!(first.text, "Merhaba, dünya, bu bir testtir");
    assert_eq!(span_text(&raw, first.start_span), "0:00:01.00");
    assert_eq!(span_text(&raw, first.end_span), "0:00:04.00");
    assert!(parsed.events[5].text.contains("Üstte konuşan kişi"));
    assert_eq!(
        parsed.events[7].text,
        "İnsanlar konuşuyor, bu da diyalogdur"
    );
}

#[test]
fn ass_positive_shift_preserves_headers_fonts_and_comments() {
    let (raw, parsed) = parsed_fixture("anime_complex.ass");
    let out = apply_sync_model(&raw, &parsed, &SyncModel::constant(2_500)).unwrap();
    let text = as_text(&out);
    let raw_text = as_text(&raw);

    assert_eq!(crlf_count(&out), crlf_count(&raw));

    // Whole untouched regions survive byte-for-byte.
    let garbage_start = raw_text.find("[Aegisub Project Garbage]").unwrap();
    let events_start = raw_text.find("[Events]").unwrap();
    assert!(text.contains(&raw_text[garbage_start..events_start]));
    assert!(text.contains("ZGFzc2FkZGFkZHNhZGFkZHNhZHNhZGFkZHNhZGFkZA=="));
    assert!(text.contains(
        "Comment: 0,0:00:01.50,0:00:03.50,Default,,0,0,0,,Bu yorum satırı asla taşınmamalı"
    ));

    // Movable events shifted by exactly +2.5 s.
    assert!(text.contains("Dialogue: 0,0:00:03.50,0:00:06.50,Default,,0,0,0,,Merhaba"));
    assert!(text.contains(r"{\pos(320,120)}Konumlandırılmış tabela yazısı"));
    assert!(text.contains("Dialogue: 0,0:00:07.50,0:00:09.50,Default"));
    assert!(text.contains("Dialogue: 0,0:00:12.50,0:00:14.50,Default,,0,0,0,,{\\p1}"));
    assert!(text.contains("Dialogue: 0,0:00:18.50,0:00:21.50,OP_Romaji"));
}

#[test]
fn ass_negative_shift_clamps_and_leaves_comment() {
    let (raw, parsed) = parsed_fixture("anime_complex.ass");
    let out = apply_sync_model(&raw, &parsed, &SyncModel::constant(-5_000)).unwrap();
    let text = as_text(&out);

    assert!(text.contains("Dialogue: 0,0:00:00.00,0:00:00.00,Default,,0,0,0,,Merhaba"));
    assert!(text.contains("Dialogue: 0,0:00:00.00,0:00:02.00,Default"));
    assert!(text.contains("Dialogue: 0,0:00:03.00,0:00:04.50,Default"));
    assert!(text.contains("Comment: 0,0:00:01.50,0:00:03.50"), "{text}");
    assert!(!text.contains("-0:00"), "no negative ASS timestamps");
}

#[test]
fn legacy_ssa_fixture() {
    let (raw, parsed) = parsed_fixture("legacy.ssa");
    assert_eq!(parsed.format, SubtitleFormat::Ssa);
    assert_eq!(parsed.events.len(), 3);
    assert_eq!(parsed.events[0].kind, EventKind::Dialogue);
    assert_eq!(parsed.events[0].text, "Eski usul bir metin, virgüllü");
    assert_eq!(parsed.events[1].kind, EventKind::SignOrEffect);
    assert_eq!(parsed.events[2].kind, EventKind::Comment);
    assert_eq!(span_text(&raw, parsed.events[0].start_span), "0:00:01.00");

    let out = apply_sync_model(&raw, &parsed, &SyncModel::constant(1_000)).unwrap();
    let text = as_text(&out);
    assert!(text.contains("Marked=0,0:00:02.00,0:00:04.00,Default,Anlatıcı"));
    assert!(text.contains("Comment: Marked=0,0:00:06.00,0:00:07.00"));
}

#[test]
fn linear_fps_shift() {
    // 23.976 fps subtitles on a 25.0 fps timeline: pure scale, offset 0.
    let model = SyncModel::linear(25_000.0 / 23_976.0, 0);

    let (raw, parsed) = parsed_fixture("basic_crlf_bom.srt");
    let out = apply_sync_model(&raw, &parsed, &model).unwrap();
    let text = as_text(&out);
    // 1000 ms * 25/23.976 = 1042.7 -> 1043 ms; 4000 -> 4170.8 -> 4171 ms.
    assert!(text.contains("00:00:01,043 --> 00:00:04,171"), "{text}");

    let (raw, parsed) = parsed_fixture("anime_complex.ass");
    let out = apply_sync_model(&raw, &parsed, &model).unwrap();
    let text = as_text(&out);
    assert!(
        text.contains("Dialogue: 0,0:00:01.04,0:00:04.17,Default"),
        "{text}"
    );
}

#[test]
fn piecewise_shift_moves_signs_with_their_local_block() {
    // Cut at 10 s: events before get +1 s, events after get -2 s.
    let model = SyncModel::Piecewise {
        segments: vec![
            PiecewiseSegment {
                orig_start: TimeMs::ZERO,
                orig_end: TimeMs::new(10_000),
                scale: 1.0,
                offset_ms: 1_000,
            },
            PiecewiseSegment {
                orig_start: TimeMs::new(10_000),
                orig_end: TimeMs::new(30_000),
                scale: 1.0,
                offset_ms: -2_000,
            },
        ],
    };

    let (raw, parsed) = parsed_fixture("anime_complex.ass");
    let out = apply_sync_model(&raw, &parsed, &model).unwrap();
    let text = as_text(&out);
    // Before the cut.
    assert!(text.contains("Dialogue: 0,0:00:02.00,0:00:05.00,Default,,0,0,0,,Merhaba"));
    assert!(text.contains("Dialogue: 0,0:00:06.00,0:00:08.00,Default")); // \pos sign: 5->6
    assert!(text.contains("Dialogue: 0,0:00:09.00,0:00:10.50,Default")); // \move sign: 8->9
                                                                         // After the cut: signs take the second block's offset too.
    assert!(text.contains("Dialogue: 0,0:00:08.00,0:00:10.00,Default,,0,0,0,,{\\p1}")); // vector: 10->8
    assert!(text.contains("Dialogue: 0,0:00:14.00,0:00:17.00,OP_Romaji")); // 16->14
                                                                           // Comment never moves, even though it sits before the cut.
    assert!(text.contains("Comment: 0,0:00:01.50,0:00:03.50"));

    let (raw, parsed) = parsed_fixture("basic_crlf_bom.srt");
    let out = apply_sync_model(&raw, &parsed, &model).unwrap();
    let text = as_text(&out);
    assert!(text.contains("00:00:02,000 --> 00:00:05,000 X1:000"));
    assert!(
        text.contains("00:00:08.000 --> 00:00:10.250"),
        "dot cue after cut: {text}"
    );
}

#[test]
fn non_standard_ass_format_order() {
    // Text still last, but Style/Start/End are reordered and Marked leads.
    let raw = "[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\nFormat: Name\nStyle: Default,Arial\n\n[Events]\nFormat: Marked, Style, End, Start, Effect, Text\nDialogue: Marked=0, Default , 0:00:04.00 , 0:00:01.00, ,Yer değişmiş sütunlar, virgüllü\n";
    let parsed = parse_subtitle(raw.as_bytes(), Some(&fixture_path("custom.ass"))).unwrap();
    let event = &parsed.events[0];
    assert_eq!(event.start, TimeMs::new(1_000));
    assert_eq!(event.end, TimeMs::new(4_000));
    assert_eq!(span_text(raw.as_bytes(), event.start_span), "0:00:01.00");
    assert_eq!(span_text(raw.as_bytes(), event.end_span), "0:00:04.00");
    assert_eq!(event.text, "Yer değişmiş sütunlar, virgüllü");

    let out = apply_sync_model(raw.as_bytes(), &parsed, &SyncModel::constant(1_000)).unwrap();
    let reparsed = parse_subtitle(&out, Some(&fixture_path("custom.ass"))).unwrap();
    assert_eq!(reparsed.events[0].start, TimeMs::new(2_000));
    assert_eq!(reparsed.events[0].end, TimeMs::new(5_000));
    // Spaces around the timestamps survive the patch.
    assert!(as_text(&out).contains(", 0:00:05.00 , 0:00:02.00, ,"));
}

#[test]
fn ass_centisecond_rounding_is_nearest_not_truncation() {
    let raw = "[Events]\nFormat: Start, End, Text\nDialogue: 0:00:01.00,0:00:02.00,Metin\n";
    let parsed = parse_subtitle(raw.as_bytes(), Some(&fixture_path("round.ass"))).unwrap();

    // +15 ms puts both times exactly on a half-centisecond boundary:
    // nearest-centisecond rounding (half up) gives .02, truncation .01.
    let out = apply_sync_model(raw.as_bytes(), &parsed, &SyncModel::constant(15)).unwrap();
    assert!(
        as_text(&out).contains("0:00:01.02,0:00:02.02"),
        "{}",
        as_text(&out)
    );

    // +14 ms stays below the rounding boundary.
    let out = apply_sync_model(raw.as_bytes(), &parsed, &SyncModel::constant(14)).unwrap();
    assert!(
        as_text(&out).contains("0:00:01.01,0:00:02.01"),
        "{}",
        as_text(&out)
    );
}

#[test]
fn direct_parser_entry_points() {
    let srt_raw = read_fixture("basic_crlf_bom.srt");
    let parsed = SrtParser::new().parse(&srt_raw).unwrap();
    assert_eq!(parsed.events.len(), 5);

    let ass_raw = read_fixture("anime_complex.ass");
    let parsed = AssParser::ass().parse(&ass_raw).unwrap();
    assert_eq!(parsed.format, SubtitleFormat::Ass);

    let ssa_raw = read_fixture("legacy.ssa");
    let parsed = AssParser::ssa().parse(&ssa_raw).unwrap();
    assert_eq!(parsed.format, SubtitleFormat::Ssa);
}

#[test]
fn utf16_and_invalid_utf8_are_rejected_fail_closed() {
    let utf16le: &[u8] = b"\xFF\xFE1\x00\n\x00";
    let utf16be: &[u8] = b"\xFE\xFF\x00\x31";
    for raw in [utf16le, utf16be] {
        for hint in ["x.srt", "x.ass", "x.ssa"] {
            let error = parse_subtitle(raw, Some(&fixture_path(hint))).unwrap_err();
            assert!(error.to_string().contains("UTF-16"), "{error}");
        }
        assert!(SrtParser::new().parse(raw).is_err());
        assert!(AssParser::ass().parse(raw).is_err());
    }

    let invalid: &[u8] = b"1\n00:00:01,000 --> 00:00:02,000\n\x80\x81 broken\n";
    assert!(parse_subtitle(invalid, Some(&fixture_path("x.srt"))).is_err());
    assert!(SrtParser::new().parse(invalid).is_err());
}

#[test]
fn corrupt_timestamps_are_rejected() {
    let bad_srt = b"1\n00:00:XX,000 --> 00:00:04,000\nText\n";
    assert!(parse_subtitle(bad_srt, Some(&fixture_path("bad.srt"))).is_err());

    let bad_ass = "[Events]\nFormat: Start, End, Text\nDialogue: 0:00:01.00,yesterday,Metin\n";
    assert!(parse_subtitle(bad_ass.as_bytes(), Some(&fixture_path("bad.ass"))).is_err());
}

#[test]
fn overlapping_and_out_of_bounds_patches_are_rejected() {
    let (raw, parsed) = parsed_fixture("basic_crlf_bom.srt");
    let event = &parsed.events[0];
    let patch = SubtitlePatch::new(
        event.index,
        event.start_span,
        event.end_span,
        TimeMs::new(2_000),
        TimeMs::new(5_000),
    )
    .unwrap();

    // The same patch twice overlaps itself.
    assert!(SrtParser::new()
        .apply_patches(&raw, &[patch.clone(), patch.clone()])
        .is_err());

    // A span reaching past the end of the buffer.
    let bad_span = ByteSpan::new(raw.len() - 1, raw.len() + 5);
    let out_of_bounds = SubtitlePatch {
        start_span: bad_span,
        ..patch.clone()
    };
    assert!(SrtParser::new()
        .apply_patches(&raw, &[out_of_bounds])
        .is_err());

    // An inverted span cannot even be constructed.
    assert!(SubtitlePatch::new(
        0,
        ByteSpan::new(10, 2),
        event.end_span,
        TimeMs::ZERO,
        TimeMs::ZERO,
    )
    .is_err());
    let _ = patch;
}
