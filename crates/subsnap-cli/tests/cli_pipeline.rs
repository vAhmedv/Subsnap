//! Live end-to-end CLI tests (single-file pipeline).
//!
//! When `ffmpeg`/`ffprobe` are available, generates a two-track `.mkv`
//! whose English track carries tone bursts at 2–5 s, 7–10 s and 12–15 s,
//! plus a matching `.ass` whose dialogues sit exactly 1500 ms early.
//! The binary must find the +1500 ms offset, write the synced file
//! losslessly, and fail closed (exit 2) on an unrelated subtitle.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn tools_available() -> bool {
    let ok = |program: &str| {
        Command::new(program)
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    };
    ok("ffmpeg") && ok("ffprobe")
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "subsnap-cli-test-{label}-{}-{serial}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// The shifted ASS fixture written for the live tests.
fn ass_fixture() -> String {
    concat!(
        "[Script Info]\n",
        "Title: Faz 3 Canli Test\n",
        "ScriptType: v4.00+\n",
        "\n",
        "[V4+ Styles]\n",
        "Format: Name, Fontname, Fontsize\n",
        "Style: Default,Arial,20\n",
        "Style: Sign,Arial,24\n",
        "\n",
        "[Fonts]\n",
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldZWg==\n",
        "\n",
        "[Events]\n",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        "Comment: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Yorum satiri dokunulmaz\n",
        "Dialogue: 0,0:00:00.50,0:00:01.60,Default,,0,0,0,,Birinci konusma, virgul icinde\n",
        "Dialogue: 0,0:00:01.90,0:00:03.10,Default,,0,0,0,,Ikinci konusma\n",
        "Dialogue: 0,0:00:05.30,0:00:07.00,Default,,0,0,0,,Ucuncu konusma\n",
        "Dialogue: 0,0:00:07.40,0:00:09.40,Default,,0,0,0,,Dorduncu konusma\n",
        "Dialogue: 0,0:00:10.80,0:00:11.90,Default,,0,0,0,,Besinci konusma\n",
        "Dialogue: 0,0:00:12.20,0:00:12.70,Default,,0,0,0,,Altinci konusma\n",
        "Dialogue: 0,0:00:05.60,0:00:07.00,Sign,,0,0,0,,{\\pos(320,120)}Tabela yazisi\n",
    )
    .to_string()
}

/// Unrelated dialogue timings (mostly inside the audio gaps).
fn wrong_ass_fixture() -> String {
    concat!(
        "[Script Info]\n",
        "ScriptType: v4.00+\n",
        "\n",
        "[Events]\n",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        "Dialogue: 0,0:00:00.20,0:00:00.90,Default,,0,0,0,,Alakasiz bir\n",
        "Dialogue: 0,0:00:01.10,0:00:01.70,Default,,0,0,0,,Alakasiz iki\n",
        "Dialogue: 0,0:00:05.30,0:00:06.10,Default,,0,0,0,,Alakasiz uc\n",
        "Dialogue: 0,0:00:10.20,0:00:11.00,Default,,0,0,0,,Alakasiz dort\n",
        "Dialogue: 0,0:00:14.20,0:00:15.00,Default,,0,0,0,,Alakasiz bes\n",
    )
    .to_string()
}

struct Fixture {
    dir: PathBuf,
    mkv: PathBuf,
    ass: PathBuf,
    ass_bytes: Vec<u8>,
}

/// Generates a two-track mkv: track 0 flat 330 Hz tagged jpn, track 1 a
/// 440 Hz tone gated by `gate` (bursts) tagged eng.
fn generate_media(mkv: &Path, gate: &str, duration_secs: &str) {
    let jpn_dur = format!("sine=frequency=330:sample_rate=48000:duration={duration_secs}");
    let eng_dur = format!("sine=frequency=440:sample_rate=48000:duration={duration_secs}");
    let output = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            &jpn_dur,
            "-f",
            "lavfi",
            "-i",
            &eng_dur,
            "-filter_complex",
            gate,
            "-map",
            "0:a:0",
            "-map",
            "[eng]",
            "-c:a",
            "aac",
            "-metadata:s:a:0",
            "language=jpn",
            "-metadata:s:a:1",
            "language=eng",
        ])
        .arg(mkv)
        .output()
        .expect("run ffmpeg generation");
    assert!(
        output.status.success(),
        "ffmpeg generation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn setup(label: &str) -> Option<Fixture> {
    if !tools_available() {
        eprintln!("ffmpeg/ffprobe not available; skipping live CLI test");
        return None;
    }
    let dir = unique_temp_dir(label);
    let mkv = dir.join("movie.mkv");

    // Track 0 (jpn): flat 330 Hz tone (distractor).
    // Track 1 (eng): 440 Hz tone gated to irregular bursts at 2-4.6 s,
    // 6.8-10.9 s and 12.3-14.2 s via a per-frame volume expression.
    // (Irregular spacing avoids correlation aliases.)
    let gate = "[1:a]volume='if(between(t,2,4.6)+between(t,6.8,10.9)+between(t,12.3,14.2),1,0)':eval=frame[eng]";
    generate_media(&mkv, gate, "16");

    let ass = dir.join("ep01.ass");
    let ass_bytes = ass_fixture().into_bytes();
    std::fs::write(&ass, &ass_bytes).expect("write ass fixture");

    Some(Fixture {
        dir,
        mkv,
        ass,
        ass_bytes,
    })
}

fn run_cli(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_subsnap"))
        .args(args)
        .output()
        .expect("run subsnap binary")
}

fn run_json(args: &[&Path]) -> (i32, serde_json::Value) {
    let output = run_cli(args);
    let code = output.status.code().unwrap_or(-1);
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|error| {
        panic!(
            "stdout is not JSON ({error}):\n{text}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (code, value)
}

#[test]
fn live_default_sync_writes_synced_file() {
    let Some(fixture) = setup("default") else {
        return;
    };
    let synced = fixture.dir.join("ep01.synced.ass");

    let (code, json) = run_json(&[
        &fixture.mkv,
        &fixture.ass,
        Path::new("--lang"),
        Path::new("eng"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 0, "json: {json}");
    assert_eq!(json["status"], "success");
    let confidence = json["confidence"].as_f64().expect("confidence number");
    assert!(confidence >= 0.7, "confidence {confidence} below gate");
    assert_eq!(json["model"]["kind"], "constant");
    let offset = json["model"]["offset_ms"].as_i64().expect("offset");
    assert!(
        (offset - 1500).abs() <= 60,
        "offset {offset} not within 60 ms of +1500"
    );

    assert!(synced.exists(), "synced file must be written");
    let synced_bytes = std::fs::read(&synced).unwrap();
    let synced_text = std::str::from_utf8(&synced_bytes).unwrap();
    // Untouched regions byte-preserved.
    assert!(
        synced_text.contains("QUJDREVGR0hJSktMTU5PUFFSU1RVVldZWg=="),
        "Fonts preserved"
    );
    assert!(synced_text
        .contains("Comment: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Yorum satiri dokunulmaz"));
    // First dialogue (0.50 s) shifted by ~+1500 ms onto the 2.0 s burst edge.
    let reparsed = subsnap_core::subtitle::parse_subtitle(&synced_bytes, Some(&synced)).unwrap();
    let first_dialogue = reparsed
        .events
        .iter()
        .find(|event| event.kind == subsnap_core::subtitle::EventKind::Dialogue)
        .expect("dialogue in synced file");
    assert!(
        (first_dialogue.start.as_millis() - 2_000).abs() <= 100,
        "first dialogue at {} ms, expected ~2000 ms",
        first_dialogue.start.as_millis()
    );
    // The sign moved with the same offset: 5.60 -> ~7.10.
    let sign = reparsed
        .events
        .iter()
        .find(|event| event.kind == subsnap_core::subtitle::EventKind::SignOrEffect)
        .expect("sign in synced file");
    assert!(
        (sign.start.as_millis() - 7_100).abs() <= 100,
        "sign at {} ms, expected ~7100 ms",
        sign.start.as_millis()
    );

    let _ = std::fs::remove_dir_all(&fixture.dir);
}

#[test]
fn live_dry_run_writes_nothing() {
    let Some(fixture) = setup("dryrun") else {
        return;
    };
    let synced = fixture.dir.join("ep01.synced.ass");
    let backup = fixture.dir.join("ep01.ass.bak");

    let (code, json) = run_json(&[
        &fixture.mkv,
        &fixture.ass,
        Path::new("--lang"),
        Path::new("eng"),
        Path::new("--dry-run"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 0, "json: {json}");
    assert_eq!(json["status"], "dry_run");
    assert!(!synced.exists(), "dry-run must not write the synced file");
    assert!(!backup.exists(), "dry-run must not write a .bak");

    let _ = std::fs::remove_dir_all(&fixture.dir);
}

#[test]
fn live_in_place_backs_up_original() {
    let Some(fixture) = setup("inplace") else {
        return;
    };
    let backup = fixture.dir.join("ep01.ass.bak");

    let (code, json) = run_json(&[
        &fixture.mkv,
        &fixture.ass,
        Path::new("--lang"),
        Path::new("eng"),
        Path::new("--in-place"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 0, "json: {json}");
    assert_eq!(json["status"], "success");
    assert_eq!(
        std::fs::read(&backup).unwrap(),
        fixture.ass_bytes,
        ".bak must equal the original byte-for-byte"
    );
    let updated_bytes = std::fs::read(&fixture.ass).unwrap();
    let reparsed =
        subsnap_core::subtitle::parse_subtitle(&updated_bytes, Some(&fixture.ass)).unwrap();
    let first_dialogue = reparsed
        .events
        .iter()
        .find(|event| event.kind == subsnap_core::subtitle::EventKind::Dialogue)
        .expect("dialogue in updated file");
    assert!(
        (first_dialogue.start.as_millis() - 2_000).abs() <= 100,
        "first dialogue at {} ms after in-place sync",
        first_dialogue.start.as_millis()
    );
    assert!(!fixture.dir.join("ep01.synced.ass").exists());

    let _ = std::fs::remove_dir_all(&fixture.dir);
}

#[test]
fn live_wrong_subtitle_fails_closed() {
    let Some(fixture) = setup("wrong") else {
        return;
    };
    let wrong_ass = fixture.dir.join("wrong.ass");
    std::fs::write(&wrong_ass, wrong_ass_fixture()).unwrap();
    let synced = fixture.dir.join("wrong.synced.ass");

    let (code, json) = run_json(&[
        &fixture.mkv,
        &wrong_ass,
        Path::new("--lang"),
        Path::new("eng"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 2, "json: {json}");
    assert_eq!(json["status"], "skipped_low_confidence");
    let confidence = json["confidence"].as_f64().expect("confidence number");
    assert!(
        confidence < 0.7,
        "wrong alignment scored {confidence}, must fail the gate"
    );
    assert!(
        !synced.exists(),
        "fail-closed: no output file may be created"
    );

    let _ = std::fs::remove_dir_all(&fixture.dir);
}

#[test]
fn split_mode_runs_and_missing_batch_dir_fails_cleanly() {
    // --mode split is implemented (Phase 4): with dummy paths the pipeline
    // proceeds and fails at ffprobe, as a Failed report with exit 1.
    let (code, json) = run_json(&[
        Path::new("movie.mkv"),
        Path::new("movie.ass"),
        Path::new("--mode"),
        Path::new("split"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 1);
    assert_eq!(json["status"], "failed");
    assert_eq!(json["mode"], "piecewise_split");

    // A nonexistent batch directory is a single Failed batch item.
    let (code, json) = run_json(&[
        Path::new("--dir"),
        Path::new("some-dir"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 1);
    assert_eq!(json["total"], 1);
    assert_eq!(json["failed"], 1);
    assert_eq!(json["items"][0]["status"], "failed");
}

/// ASS fixture for the live split test: first half needs +1500 ms, second
/// half (after the inserted 6.2 s of audio) needs +7700 ms.
fn split_ass_fixture() -> String {
    concat!(
        "[Script Info]\n",
        "ScriptType: v4.00+\n",
        "\n",
        "[Fonts]\n",
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldZWg==\n",
        "\n",
        "[Events]\n",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        "Comment: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Yorum dokunulmaz\n",
        "Dialogue: 0,0:00:00.50,0:00:01.50,Default,,0,0,0,,Birinci blok bir\n",
        "Dialogue: 0,0:00:01.80,0:00:03.10,Default,,0,0,0,,Birinci blok iki\n",
        "Dialogue: 0,0:00:06.70,0:00:08.20,Default,,0,0,0,,Birinci blok uc\n",
        "Dialogue: 0,0:00:08.50,0:00:10.00,Default,,0,0,0,,Birinci blok dort\n",
        "Dialogue: 0,0:00:10.30,0:00:11.40,Default,,0,0,0,,Birinci blok bes\n",
        "Dialogue: 0,0:00:13.80,0:00:14.90,Default,,0,0,0,,Ikinci blok bir\n",
        "Dialogue: 0,0:00:15.20,0:00:16.30,Default,,0,0,0,,Ikinci blok iki\n",
        "Dialogue: 0,0:00:20.70,0:00:21.80,Default,,0,0,0,,Ikinci blok uc\n",
        "Dialogue: 0,0:00:22.10,0:00:23.80,Default,,0,0,0,,Ikinci blok dort\n",
        "Dialogue: 0,0:00:04.20,0:00:05.20,Sign,,0,0,0,,{\\pos(320,120)}Ilk yari tabela\n",
        "Dialogue: 0,0:00:17.50,0:00:18.50,Sign,,0,0,0,,{\\pos(320,120)}Ikinci yari tabela\n",
    )
    .to_string()
}

#[test]
fn live_split_mode_and_auto_find_two_segments() {
    if !tools_available() {
        eprintln!("ffmpeg/ffprobe not available; skipping live split test");
        return;
    }
    let dir = unique_temp_dir("split");
    let mkv = dir.join("movie.mkv");
    // Eng bursts (irregular spacing avoids correlation aliases):
    // 2-4.6 s, 8.2-12.9 s (first half, +1500 ms), then after a long
    // inserted silence 21.5-24 s, 28.4-31.5 s (second half, +7700 ms).
    let gate = "[1:a]volume='if(between(t,2,4.6)+between(t,8.2,12.9)+between(t,21.5,24)+between(t,28.4,31.5),1,0)':eval=frame[eng]";
    generate_media(&mkv, gate, "34");
    let ass = dir.join("ep01.ass");
    std::fs::write(&ass, split_ass_fixture()).unwrap();

    for mode in ["split", "auto"] {
        let ass_copy = dir.join(format!("ep01-{mode}.ass"));
        std::fs::copy(&ass, &ass_copy).unwrap();
        let synced = dir.join(format!("ep01-{mode}.synced.ass"));
        let (code, json) = run_json(&[
            &mkv,
            &ass_copy,
            Path::new("--lang"),
            Path::new("eng"),
            Path::new("--mode"),
            Path::new(mode),
            Path::new("--json"),
        ]);
        assert_eq!(code, 0, "mode {mode} json: {json}");
        assert_eq!(json["status"], "success", "mode {mode}");
        let segments = json["model"]["segments"]
            .as_array()
            .unwrap_or_else(|| panic!("mode {mode}: expected piecewise segments: {json}"));
        assert_eq!(segments.len(), 2, "mode {mode}: {json}");
        let first = segments[0]["offset_ms"].as_i64().unwrap();
        let second = segments[1]["offset_ms"].as_i64().unwrap();
        assert!(
            (first - 1500).abs() <= 60,
            "mode {mode} first offset {first}"
        );
        assert!(
            (second - 7700).abs() <= 60,
            "mode {mode} second offset {second}"
        );

        assert!(synced.exists(), "mode {mode}: synced file written");
        let bytes = std::fs::read(&synced).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(
            text.contains("QUJDREVGR0hJSktMTU5PUFFSU1RVVldZWg=="),
            "Fonts preserved"
        );
        assert!(text.contains("Comment: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Yorum dokunulmaz"));
        let reparsed = subsnap_core::subtitle::parse_subtitle(&bytes, Some(&synced)).unwrap();
        let signs: Vec<_> = reparsed
            .events
            .iter()
            .filter(|event| event.kind == subsnap_core::subtitle::EventKind::SignOrEffect)
            .collect();
        assert_eq!(signs.len(), 2, "mode {mode}");
        assert!(
            (signs[0].start.as_millis() - 5_700).abs() <= 100,
            "mode {mode}: first sign at {} ms (4.2 s sub + 1.5 s)",
            signs[0].start.as_millis()
        );
        assert!(
            (signs[1].start.as_millis() - 25_200).abs() <= 100,
            "mode {mode}: second sign at {} ms (17.5 s sub + 7.7 s)",
            signs[1].start.as_millis()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

fn batch_season_dir(label: &str, wrong_second: bool) -> Option<PathBuf> {
    if !tools_available() {
        eprintln!("ffmpeg/ffprobe not available; skipping live batch test");
        return None;
    }
    let dir = unique_temp_dir(label);
    let gate = "[1:a]volume='if(between(t,2,4.6)+between(t,6.8,10.9)+between(t,12.3,14.2),1,0)':eval=frame[eng]";
    let ep1_video = dir.join("Show.S01E01.mkv");
    generate_media(&ep1_video, gate, "16");
    std::fs::copy(&ep1_video, dir.join("Show.S01E02.mkv")).unwrap();
    std::fs::write(dir.join("Show - 01.ass"), ass_fixture()).unwrap();
    let ep2_subs = if wrong_second {
        wrong_ass_fixture()
    } else {
        ass_fixture()
    };
    std::fs::write(dir.join("Show - 02.ass"), ep2_subs).unwrap();
    Some(dir)
}

#[test]
fn live_batch_clean_and_low_confidence() {
    // Clean season: both episodes sync, exit 0, deterministic BatchReport.
    if let Some(dir) = batch_season_dir("batch-clean", false) {
        let (code, json) = run_json(&[
            Path::new("--dir"),
            &dir,
            Path::new("--lang"),
            Path::new("eng"),
            Path::new("--jobs"),
            Path::new("2"),
            Path::new("--json"),
        ]);
        assert_eq!(code, 0, "json: {json}");
        assert_eq!(json["total"], 2);
        assert_eq!(json["succeeded"], 2);
        assert_eq!(json["failed"], 0);
        assert_eq!(json["skipped_low_confidence"], 0);
        assert!(json["unmatched_subtitles"].as_array().unwrap().is_empty());
        // Items sorted by input subtitle path.
        let first_sub = json["items"][0]["input_subtitle"].as_str().unwrap();
        assert!(first_sub.contains("Show - 01"), "{first_sub}");
        assert!(dir.join("Show - 01.synced.ass").exists());
        assert!(dir.join("Show - 02.synced.ass").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Second episode's subtitles are unrelated: 1 success + 1 low-confidence
    // skip, exit 2, and no output for the skipped episode.
    if let Some(dir) = batch_season_dir("batch-wrong", true) {
        let (code, json) = run_json(&[
            Path::new("--dir"),
            &dir,
            Path::new("--lang"),
            Path::new("eng"),
            Path::new("--jobs"),
            Path::new("2"),
            Path::new("--json"),
        ]);
        assert_eq!(code, 2, "json: {json}");
        assert_eq!(json["total"], 2);
        assert_eq!(json["succeeded"], 1);
        assert_eq!(json["skipped_low_confidence"], 1);
        assert!(dir.join("Show - 01.synced.ass").exists());
        assert!(!dir.join("Show - 02.synced.ass").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn live_batch_recursive_out_preserves_subfolders() {
    if !tools_available() {
        eprintln!("ffmpeg/ffprobe not available; skipping live recursive batch test");
        return;
    }
    let season = unique_temp_dir("batch-recursive");
    let season1 = season.join("Season 1");
    let season2 = season.join("Season 2");
    std::fs::create_dir_all(&season1).unwrap();
    std::fs::create_dir_all(&season2).unwrap();

    let gate = "[1:a]volume='if(between(t,2,4.6)+between(t,6.8,10.9)+between(t,12.3,14.2),1,0)':eval=frame[eng]";
    let video1 = season1.join("ep01.mkv");
    generate_media(&video1, gate, "16");
    std::fs::copy(&video1, season2.join("ep01.mkv")).unwrap();
    std::fs::write(season1.join("ep01.ass"), ass_fixture()).unwrap();
    std::fs::write(season2.join("ep01.ass"), ass_fixture()).unwrap();

    let out_dir = season.join("synced-out");
    let (code, json) = run_json(&[
        Path::new("--dir"),
        &season,
        Path::new("--recursive"),
        Path::new("--out"),
        &out_dir,
        Path::new("--lang"),
        Path::new("eng"),
        Path::new("--jobs"),
        Path::new("2"),
        Path::new("--json"),
    ]);
    assert_eq!(code, 0, "json: {json}");
    assert_eq!(json["succeeded"], 2, "json: {json}");
    // Same-named subtitles in different seasons keep their subfolder:
    // neither overwrites the other.
    assert!(out_dir.join("Season 1").join("ep01.synced.ass").exists());
    assert!(out_dir.join("Season 2").join("ep01.synced.ass").exists());
    assert!(
        !out_dir.join("ep01.synced.ass").exists(),
        "flat collision path must not be used in recursive mode"
    );

    let _ = std::fs::remove_dir_all(&season);
}
