# Subsnap

Lossless, audio-based subtitle synchronization in a single Rust binary.

Subsnap aligns a subtitle file to the actual speech in a media file — by
*listening* to the audio instead of guessing timestamps. Subtitles are never
re-serialized: only the timestamp bytes inside the original file are patched,
so headers, styles, fonts, comments, override tags, line endings and BOMs
survive byte-for-byte.

## Features

- **Lossless byte-span patching** for `.ass`, `.ssa`, and `.srt` — output is
  produced by rewriting only the timestamp spans in the original bytes.
- **Low-RAM streaming audio**: `ffmpeg` stdout is consumed as fixed 20 ms PCM
  frames (16 kHz mono); nothing is extracted to a temp `.wav` and the waveform
  is never held in memory.
- **Smart track selection**: language-aware `ffprobe` picking (ISO 639-1/2B/2T
  equivalents, commentary/descriptive tracks deprioritized, explicit index
  always honored or a hard error).
- **Pure-Rust spectral VAD**: 512-point Hann FFT per frame producing band
  energy/ratio, spectral flatness, and zero-crossing features, with an
  adaptive noise floor and hysteresis/morphology cleanup.
- **Alignment models**: constant offset, standard FPS-ratio drift
  (23.976 ↔ 24 ↔ 25), and DP/Viterbi piecewise split for mid-file cuts or
  inserted segments — all via zero-mean FFT cross-correlation of the VAD
  activity series against the rasterized dialogue.
- **Calibrated, fail-closed confidence**: peak prominence, peak separation,
  excess overlap over chance, and a minimum-evidence gate are fused into one
  score. Below `--min-confidence` (default `0.70`) nothing is written.
- **Batch mode**: season folders with smart video↔subtitle pairing
  (exact-stem and episode-number matching), one VAD pass per video shared by
  all its subtitles, bounded parallelism (`--jobs`), deterministic reports,
  and collision-safe `--recursive --out` directory mirroring.
- No heavy runtime: no Python, no ML models — just `ffmpeg`/`ffprobe` on PATH.

## Requirements

- `ffmpeg` and `ffprobe` available on `PATH`.

## Installation

```bash
cargo install --path crates/subsnap-cli
# or build from the repo:
cargo build --release -p subsnap-cli   # binary: target/release/subsnap
```

## Usage

Single file (writes `<stem>.synced.<ext>` next to the subtitle):

```bash
subsnap video.mkv sub.ass
```

Pick the Japanese track and preview without writing:

```bash
subsnap --lang jpn --dry-run video.mkv sub.ass
```

Synchronize in place (original backed up to `<subtitle>.bak` first):

```bash
subsnap --in-place video.mkv sub.ass
```

Piecewise split (e.g. a mid-episode ad insertion shifted the rest):

```bash
subsnap --mode split video.mkv sub.ass
```

Batch a season folder with 4 workers, JSON report:

```bash
subsnap --dir ./Season01 --jobs 4 --json
```

Recursive batch into a mirrored output tree:

```bash
subsnap --dir ./Season01 --recursive --out ./synced --jobs 4
```

Most useful flags: `--mode auto|offset|fps|split`, `--lang <code>`,
`--track-index <n>` (0-based among audio streams), `--out <path|dir>`,
`--min-confidence <0..1>`, `--dry-run`, `--json`, `-v` (repeat for verbosity).

See `subsnap --help` for the full list.

### Automation hook (Bazarr / scripts)

```bash
#!/usr/bin/env bash
set -u
subsnap --lang jpn "$VID" "$SUB" --json > report.json
code=$?
case "$code" in
  0) echo "synced: $SUB" ;;
  2) echo "skipped (low confidence), left untouched: $SUB" ;;
  *) echo "failed ($code), see report.json" >&2; exit "$code" ;;
esac
```

## Exit codes

| Code | Meaning |
|------|---------|
| `0` | Success (or a clean `--dry-run`) |
| `1` | Runtime / IO / argument error (incl. per-file failures in batch) |
| `2` | Low confidence: fail-closed skip, nothing written (batch: some items skipped) |

## Example JSON output

```json
{
  "status": "success",
  "input_video": "episode01.mkv",
  "input_subtitle": "episode01.ass",
  "output_subtitle": "episode01.synced.ass",
  "mode": "auto",
  "model": { "kind": "constant", "offset_ms": 1505 },
  "confidence": 0.787,
  "dry_run": false,
  "message": null,
  "stats": {
    "dialogue_events": 6,
    "matched_events": 6,
    "unmatched_events": 0,
    "speech_segments": 3
  }
}
```

Batch runs emit a `BatchReport` with per-file `items` plus
`total/succeeded/skipped_low_confidence/failed` counts and
`unmatched_subtitles` / `ambiguous_subtitles` lists.

## How it works (briefly)

1. `ffprobe` catalogs audio tracks; the selector picks one track
   (commentary/descriptive tracks deprioritized, explicit index honored).
2. `ffmpeg` streams 16 kHz mono PCM on stdout; a spectral VAD reduces each
   20 ms frame to four features, then an adaptive noise floor turns them
   into a continuous speech-activity series.
3. Dialogue events are rasterized onto the same frame grid. FFT
   cross-correlation (audio spectrum computed once) searches offsets for
   the constant model and each standard FPS ratio; `Auto` requires a
   clear win before drifting, and a DP/Viterbi split fit before cutting.
4. Confidence must clear `--min-confidence`, otherwise nothing is written.
5. The fitted model is applied as byte-span patches over the original
   subtitle bytes — signs/effects move with their local block, comments
   never move, everything else is copied verbatim.

See `ARCHITECTURE.md` for the full design and invariants.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p subsnap-cli
```

Live end-to-end tests use `ffmpeg`/`ffprobe` when present and skip otherwise.

## License

MIT — see [LICENSE](LICENSE).
