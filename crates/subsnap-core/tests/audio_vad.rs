//! Optional live smoke test: real `ffprobe` + `ffmpeg` + `SpectralVad`.
//!
//! Skips silently when either tool is missing from `PATH`. When present it
//! generates a tiny two-audio-track `.mkv` with `ffmpeg -f lavfi`, probes
//! it, selects the English track by language, streams its PCM, and runs
//! the spectral VAD over it.

use std::path::{Path, PathBuf};
use std::process::Command;

use subsnap_core::audio::{
    probe_audio_tracks, select_audio_track, AudioConfig, AudioStream, FfmpegAudioStream,
    TrackSelector,
};
use subsnap_core::vad::{run_vad, SpectralVad};

fn tools_available() -> bool {
    let ok = |program: &str| {
        // ffmpeg/ffprobe accept "-version" (single dash); "--version" is
        // treated as an unrecognized option by current builds.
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

fn unique_temp_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("subsnap-phase2-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir for smoke test");
    dir
}

#[test]
fn missing_input_file_is_an_explicit_probe_error() {
    if !tools_available() {
        eprintln!("ffmpeg/ffprobe not available; skipping live probe error check");
        return;
    }
    let missing = Path::new("subsnap-nonexistent-input-for-probe-test.mkv");
    let error = probe_audio_tracks(missing).unwrap_err();
    assert!(
        error.to_string().contains("audio probe"),
        "expected an AudioProbe error, got: {error}"
    );
}

#[test]
fn live_ffprobe_ffmpeg_and_vad_smoke() {
    if !tools_available() {
        eprintln!("ffmpeg/ffprobe not available; skipping live smoke test");
        return;
    }

    let dir = unique_temp_dir();
    let media_path = dir.join("two_tracks.mkv");

    // Two lavfi sine inputs mapped to two AAC audio streams tagged jpn/eng.
    let generate = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:sample_rate=44100:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=44100:duration=2",
            "-map",
            "0:a:0",
            "-map",
            "1:a:0",
            "-c:a",
            "aac",
            "-metadata:s:a:0",
            "language=jpn",
            "-metadata:s:a:1",
            "language=eng",
        ])
        .arg(&media_path)
        .output()
        .expect("run ffmpeg lavfi generation");
    assert!(
        generate.status.success(),
        "ffmpeg generation failed: {}",
        String::from_utf8_lossy(&generate.stderr)
    );

    // Probe + select English by its 639-1 spelling.
    let tracks = probe_audio_tracks(&media_path).expect("probe generated mkv");
    assert_eq!(tracks.len(), 2, "tracks: {tracks:?}");
    let english = select_audio_track(&tracks, &TrackSelector::Language("en".to_string()))
        .expect("select english track");
    assert_eq!(english.audio_index, 1);
    assert_eq!(english.language.as_deref(), Some("eng"));

    // Stream it frame by frame (also exercises EOF exit-status handling).
    let config = AudioConfig::standard();
    let mut stream = FfmpegAudioStream::open(&media_path, english, &config).expect("open stream");
    let mut frame_count = 0usize;
    while let Some(frame) = stream.next_frame().expect("stream frame") {
        assert_eq!(frame.sample_rate_hz, 16_000);
        assert_eq!(frame.samples.len(), 320);
        if frame_count == 0 {
            assert_eq!(frame.start_time.as_millis(), 0);
        }
        frame_count += 1;
    }
    // 2 s at 20 ms/frame ≈ 100 frames (AAC priming may shift a few).
    assert!(
        (90..=110).contains(&frame_count),
        "expected ~100 frames for 2 s, got {frame_count}"
    );
    drop(stream);

    // Full VAD pass over a fresh stream.
    let mut stream = FfmpegAudioStream::open(&media_path, english, &config).expect("reopen stream");
    let mut vad = SpectralVad::standard().expect("create VAD");
    let output = run_vad(&mut stream, &mut vad).expect("run VAD");
    assert_eq!(output.scores.len(), frame_count);
    assert_eq!(output.frame_duration_ms, 20);
    // A constant 660 Hz tone is not speech-like content per se, but the
    // pipeline must produce a complete, well-formed output regardless.
    assert!(output.mask.len() == output.scores.len());

    let _ = std::fs::remove_dir_all(&dir);
}
