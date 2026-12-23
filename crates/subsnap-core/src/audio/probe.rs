//! `ffprobe` audio-track probing and selection.
//!
//! The pure core is [`parse_ffprobe_json`] + [`select_audio_track`]: both
//! are side-effect free and unit-tested without any media file.
//! [`probe_audio_tracks`] is the thin process-running wrapper around them.
//!
//! Index discipline (critical): every track carries both its container-wide
//! `global_index` and its 0-based `audio_index` among audio streams. The
//! user-facing [`TrackSelector::Index`] always means `audio_index`, which is
//! also what `ffmpeg -map 0:a:<audio_index>` consumes.

use std::ffi::OsString;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

use super::TrackSelector;
use crate::error::{Result, SubsnapError};
use crate::types::{AudioTrackInfo, TimeMs};

/// `ffprobe` argument (after `-show_entries`) requesting exactly the fields
/// [`parse_ffprobe_json`] consumes.
pub const FFPROBE_SHOW_ENTRIES: &str = "stream=index,codec_name,channels,sample_rate:\
stream_tags=language,title:\
stream_disposition=default,comment,dub,hearing_impaired,visual_impaired";

/// Builds the full `ffprobe` argument list for `path` (without the program name).
pub fn probe_command_args(path: &Path) -> Vec<OsString> {
    vec![
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-select_streams"),
        OsString::from("a"),
        OsString::from("-show_entries"),
        OsString::from(FFPROBE_SHOW_ENTRIES),
        OsString::from("-of"),
        OsString::from("json"),
        path.as_os_str().to_os_string(),
    ]
}

/// Runs `ffprobe` on `path` and parses its audio tracks.
///
/// # Errors
///
/// Returns [`SubsnapError::AudioProbe`] when `ffprobe` is missing from
/// `PATH`, exits non-zero, or emits output that cannot be interpreted.
pub fn probe_audio_tracks(path: &Path) -> Result<Vec<AudioTrackInfo>> {
    let output = Command::new("ffprobe")
        .args(probe_command_args(path))
        .output()
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                SubsnapError::AudioProbe {
                    reason: format!(
                        "ffprobe not found in PATH ({error}); install ffmpeg/ffprobe to probe audio tracks"
                    ),
                }
            } else {
                SubsnapError::AudioProbe {
                    reason: format!("failed to run ffprobe on {}: {error}", path.display()),
                }
            }
        })?;
    if !output.status.success() {
        let stderr: String = String::from_utf8_lossy(&output.stderr)
            .trim()
            .chars()
            .take(2048)
            .collect();
        return Err(SubsnapError::AudioProbe {
            reason: format!(
                "ffprobe failed on {} with {}: {stderr}",
                path.display(),
                output.status
            ),
        });
    }
    let stdout = String::from_utf8(output.stdout).map_err(|error| SubsnapError::AudioProbe {
        reason: format!(
            "ffprobe output for {} is not valid UTF-8: {error}",
            path.display()
        ),
    })?;
    parse_ffprobe_json(&stdout)
}

/// Reads a JSON value as `u64`, accepting both numbers and numeric strings
/// (`ffprobe` emits e.g. `sample_rate` as a string).
fn json_u64(value: Option<&Value>) -> Option<u64> {
    match value {
        Some(Value::Number(number)) => number.as_u64(),
        Some(Value::String(text)) => text.trim().parse().ok(),
        _ => None,
    }
}

fn json_string(value: Option<&Value>) -> Option<String> {
    match value {
        Some(Value::String(text)) if !text.is_empty() => Some(text.clone()),
        _ => None,
    }
}

/// Reads one `stream_disposition` flag: true for `1`/`"1"`/`true`.
fn disposition_flag(stream: &Value, key: &str) -> bool {
    match stream.get("stream_disposition").and_then(|d| d.get(key)) {
        Some(Value::Number(number)) => number.as_i64() == Some(1),
        Some(Value::String(text)) => text.trim() == "1",
        Some(Value::Bool(flag)) => *flag,
        _ => false,
    }
}

/// Parses `ffprobe -of json` output (audio streams only) into track infos.
///
/// `audio_index` is the position within the returned `streams` array;
/// `global_index` is each stream's container-wide `index` field.
///
/// # Errors
///
/// Returns [`SubsnapError::AudioProbe`] for invalid JSON or stream entries
/// without a usable container index.
pub fn parse_ffprobe_json(json: &str) -> Result<Vec<AudioTrackInfo>> {
    let value: Value = serde_json::from_str(json).map_err(|error| SubsnapError::AudioProbe {
        reason: format!("invalid ffprobe JSON output: {error}"),
    })?;
    let Some(streams) = value.get("streams") else {
        return Ok(Vec::new());
    };
    let Some(streams) = streams.as_array() else {
        return Err(SubsnapError::AudioProbe {
            reason: "ffprobe JSON field \"streams\" is not an array".to_string(),
        });
    };

    let mut tracks = Vec::with_capacity(streams.len());
    for (audio_index, stream) in streams.iter().enumerate() {
        let Some(stream_object) = stream.as_object() else {
            return Err(SubsnapError::AudioProbe {
                reason: format!("ffprobe stream entry #{audio_index} is not an object"),
            });
        };
        let global_index = json_u64(stream_object.get("index"))
            .and_then(|index| usize::try_from(index).ok())
            .ok_or_else(|| SubsnapError::AudioProbe {
                reason: format!(
                    "ffprobe audio stream #{audio_index} has no usable container index"
                ),
            })?;
        let tags = stream_object.get("tags");
        let language = tags
            .and_then(|tags| tags.get("language"))
            .and_then(|value| value.as_str())
            .filter(|raw| !raw.trim().is_empty())
            .map(canonical_language_code);
        let title = json_string(tags.and_then(|tags| tags.get("title")));
        let duration_ms = stream_object
            .get("duration")
            .and_then(|value| match value {
                Value::Number(number) => number.as_f64(),
                Value::String(text) => text.trim().parse().ok(),
                _ => None,
            })
            .map(TimeMs::from_seconds_f64);

        tracks.push(AudioTrackInfo {
            global_index,
            audio_index,
            codec: json_string(stream_object.get("codec_name"))
                .unwrap_or_else(|| "unknown".to_string()),
            language,
            title,
            channels: json_u64(stream_object.get("channels"))
                .and_then(|channels| u16::try_from(channels).ok())
                .unwrap_or(0),
            sample_rate_hz: json_u64(stream_object.get("sample_rate"))
                .and_then(|rate| u32::try_from(rate).ok())
                .unwrap_or(0),
            duration_ms,
            is_default: disposition_flag(stream, "default"),
            is_commentary: disposition_flag(stream, "comment"),
            is_dub: disposition_flag(stream, "dub"),
            is_hearing_impaired: disposition_flag(stream, "hearing_impaired"),
            is_visual_impaired: disposition_flag(stream, "visual_impaired"),
            bitrate_bps: json_u64(stream_object.get("bitrate")),
        });
    }
    Ok(tracks)
}

/// Canonicalizes an ISO 639 language code to a lowercase 639-2/T code.
///
/// Covers the 639-1, 639-2/B and 639-2/T spellings of the languages this
/// tool cares about (`ja`/`jpn`, `ger`/`deu`, `dut`/`nld`, …); unknown codes
/// pass through lowercased.
pub fn canonical_language_code(code: &str) -> String {
    let lowered = code.trim().to_ascii_lowercase();
    let canonical: &str = match lowered.as_str() {
        "ja" | "jpn" => "jpn",
        "en" | "eng" => "eng",
        "tr" | "tur" => "tur",
        "de" | "ger" | "deu" => "deu",
        "fr" | "fre" | "fra" => "fra",
        "es" | "spa" => "spa",
        "zh" | "chi" | "zho" => "zho",
        "ko" | "kor" => "kor",
        "ru" | "rus" => "rus",
        "it" | "ita" => "ita",
        "pt" | "por" => "por",
        "ar" | "ara" => "ara",
        "pl" | "pol" => "pol",
        "nl" | "dut" | "nld" => "nld",
        "cs" | "cze" | "ces" => "ces",
        other => other,
    };
    canonical.to_string()
}

/// Whether two language codes denote the same language under ISO 639
/// equivalence (`ja` ≡ `jpn`).
pub fn language_codes_match(left: &str, right: &str) -> bool {
    canonical_language_code(left) == canonical_language_code(right)
}

/// Title words (token-boundary matched) that mark a commentary track.
const COMMENTARY_TITLE_TOKENS: &[&str] = &["commentary", "director", "descriptive"];

/// Title phrases (substring matched, lowercased) that mark a commentary track.
const COMMENTARY_TITLE_PHRASES: &[&str] = &["audio description", "isolated score"];

/// Whether `track` is a commentary/descriptive track rather than a main track:
/// by disposition (`comment` or `visual_impaired`) or by title.
pub fn is_commentary_track(track: &AudioTrackInfo) -> bool {
    if track.is_commentary || track.is_visual_impaired {
        return true;
    }
    let Some(title) = track.title.as_deref() else {
        return false;
    };
    let lowered = title.to_ascii_lowercase();
    if COMMENTARY_TITLE_PHRASES
        .iter()
        .any(|phrase| lowered.contains(phrase))
    {
        return true;
    }
    lowered
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .any(|token| COMMENTARY_TITLE_TOKENS.contains(&token))
}

/// One-line summary of the available tracks, for error messages.
pub fn summarize_tracks(tracks: &[AudioTrackInfo]) -> String {
    if tracks.is_empty() {
        return "no audio tracks".to_string();
    }
    tracks
        .iter()
        .map(|track| {
            let title = track
                .title
                .as_deref()
                .map_or_else(String::new, |title| format!(" \"{title}\""));
            format!(
                "audio #{}:{} lang={}{}{}",
                track.audio_index,
                track.codec,
                track.language.as_deref().unwrap_or("-"),
                if track.is_default { " [default]" } else { "" },
                title,
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn track_not_found(selector: String, tracks: &[AudioTrackInfo]) -> SubsnapError {
    SubsnapError::TrackNotFound {
        selector: format!("{selector} (available: {})", summarize_tracks(tracks)),
    }
}

/// Picks the preferred track from a candidate set: commentary/descriptive
/// tracks are deprioritized (used only when they are the sole candidates),
/// then the container-default track wins, then the lowest `audio_index`.
fn preferred<'a>(candidates: &[&'a AudioTrackInfo]) -> Option<&'a AudioTrackInfo> {
    if candidates.is_empty() {
        return None;
    }
    let main: Vec<&AudioTrackInfo> = candidates
        .iter()
        .filter(|track| !is_commentary_track(track))
        .copied()
        .collect();
    let pool: &[&AudioTrackInfo] = if main.is_empty() { candidates } else { &main };
    pool.iter()
        .find(|track| track.is_default)
        .copied()
        .or_else(|| pool.iter().min_by_key(|track| track.audio_index).copied())
}

/// Selects one audio track according to `selector` (fail-closed).
///
/// Rules, in order:
///
/// 1. `Index(i)` — exactly the track with `audio_index == i`, even if it is
///    a commentary track; out of range is an error, never a silent fallback.
/// 2. `Language(lang)` — canonical-language matches only; no match is an
///    error naming the available tracks.
/// 3. Among multiple candidates (language matches, or all tracks for
///    `Default`), commentary/descriptive tracks are deprioritized, then
///    `is_default` wins, then the lowest `audio_index`.
/// 4. `FirstAudio` — the lowest `audio_index`, unconditionally.
///
/// # Errors
///
/// Returns [`SubsnapError::TrackNotFound`] when nothing matches.
pub fn select_audio_track<'a>(
    tracks: &'a [AudioTrackInfo],
    selector: &TrackSelector,
) -> Result<&'a AudioTrackInfo> {
    match selector {
        TrackSelector::Index(index) => tracks
            .iter()
            .find(|track| track.audio_index == *index)
            .ok_or_else(|| track_not_found(format!("index:{index}"), tracks)),
        TrackSelector::Language(language) => {
            let candidates: Vec<&AudioTrackInfo> = tracks
                .iter()
                .filter(|track| track.matches_language(language))
                .collect();
            preferred(&candidates)
                .ok_or_else(|| track_not_found(format!("language:{language}"), tracks))
        }
        TrackSelector::Default => {
            let candidates: Vec<&AudioTrackInfo> = tracks.iter().collect();
            preferred(&candidates).ok_or_else(|| track_not_found("default".to_string(), tracks))
        }
        TrackSelector::FirstAudio => tracks
            .iter()
            .min_by_key(|track| track.audio_index)
            .ok_or_else(|| track_not_found("first-audio".to_string(), tracks)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MULTI_TRACK_JSON: &str = r#"{
      "streams": [
        {"index": 0, "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "tags": {"language": "jpn", "title": "Main"},
         "stream_disposition": {"default": 1, "comment": 0, "dub": 0, "hearing_impaired": 0, "visual_impaired": 0}},
        {"index": 2, "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "tags": {"language": "eng", "title": "English dub"},
         "stream_disposition": {"default": 0, "comment": 0, "dub": 1, "hearing_impaired": 0, "visual_impaired": 0}},
        {"index": 3, "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "tags": {"language": "eng", "title": "Commentary"},
         "stream_disposition": {"default": 0, "comment": 1, "dub": 0, "hearing_impaired": 0, "visual_impaired": 0}},
        {"index": 5, "codec_name": "pcm_s16le", "channels": 1, "sample_rate": 44100,
         "tags": {"language": "und", "title": "Undetermined"},
         "stream_disposition": {"default": 0, "comment": 0, "dub": 0, "hearing_impaired": 0, "visual_impaired": 0}}
      ]
    }"#;

    fn manual_track(
        audio_index: usize,
        global_index: usize,
        language: Option<&str>,
        title: Option<&str>,
        is_default: bool,
        is_commentary: bool,
    ) -> AudioTrackInfo {
        AudioTrackInfo {
            global_index,
            audio_index,
            codec: "aac".to_string(),
            language: language.map(str::to_string),
            title: title.map(str::to_string),
            channels: 2,
            sample_rate_hz: 48_000,
            duration_ms: None,
            is_default,
            is_commentary,
            is_dub: false,
            is_hearing_impaired: false,
            is_visual_impaired: false,
            bitrate_bps: None,
        }
    }

    #[test]
    fn parses_multi_track_json_with_both_indices() {
        let tracks = parse_ffprobe_json(MULTI_TRACK_JSON).unwrap();
        assert_eq!(tracks.len(), 4);
        // Global indices are non-contiguous (video streams interspersed);
        // audio indices are dense.
        assert_eq!(tracks[0].global_index, 0);
        assert_eq!(tracks[1].global_index, 2);
        assert_eq!(tracks[2].global_index, 3);
        assert_eq!(tracks[3].global_index, 5);
        for (expected, track) in tracks.iter().enumerate() {
            assert_eq!(track.audio_index, expected);
        }
        assert_eq!(tracks[0].language.as_deref(), Some("jpn"));
        assert!(tracks[0].is_default);
        assert!(tracks[1].is_dub);
        assert!(tracks[2].is_commentary);
        assert_eq!(
            tracks[3].sample_rate_hz, 44_100,
            "numeric sample_rate accepted"
        );
        assert_eq!(tracks[3].codec, "pcm_s16le");
    }

    #[test]
    fn invalid_or_empty_json_handling() {
        assert!(parse_ffprobe_json("not json").is_err());
        assert!(parse_ffprobe_json(r#"{"streams": {}}"#).is_err());
        assert_eq!(parse_ffprobe_json("{}").unwrap().len(), 0);
        assert_eq!(parse_ffprobe_json(r#"{"streams": []}"#).unwrap().len(), 0);
        let missing_index = r#"{"streams": [{"codec_name": "aac"}]}"#;
        assert!(parse_ffprobe_json(missing_index).is_err());
    }

    #[test]
    fn language_canonicalization() {
        for (input, canonical) in [
            ("ja", "jpn"),
            ("JPN", "jpn"),
            ("en", "eng"),
            ("tr", "tur"),
            ("ger", "deu"),
            ("de", "deu"),
            ("fre", "fra"),
            ("fr", "fra"),
            ("spa", "spa"),
            ("chi", "zho"),
            ("kor", "kor"),
            ("rus", "rus"),
            ("ita", "ita"),
            ("por", "por"),
            ("ara", "ara"),
            ("pol", "pol"),
            ("dut", "nld"),
            ("cze", "ces"),
            ("und", "und"),
            ("xx", "xx"),
        ] {
            assert_eq!(canonical_language_code(input), canonical, "{input}");
        }
        assert!(language_codes_match("ja", "jpn"));
        assert!(language_codes_match("GER", "deu"));
        assert!(!language_codes_match("en", "jpn"));
    }

    #[test]
    fn selection_by_language_prefers_main_track_over_commentary() {
        let tracks = parse_ffprobe_json(MULTI_TRACK_JSON).unwrap();
        let ja = select_audio_track(&tracks, &TrackSelector::Language("ja".to_string())).unwrap();
        assert_eq!(ja.audio_index, 0);
        assert_eq!(ja.language.as_deref(), Some("jpn"));

        let en = select_audio_track(&tracks, &TrackSelector::Language("en".to_string())).unwrap();
        assert_eq!(en.audio_index, 1, "eng dub must win over eng commentary");
        assert!(en.is_dub);
    }

    #[test]
    fn selection_default_and_index_rules() {
        let tracks = parse_ffprobe_json(MULTI_TRACK_JSON).unwrap();
        let default = select_audio_track(&tracks, &TrackSelector::Default).unwrap();
        assert_eq!(default.audio_index, 0, "container-default jpn track");

        // Explicit index selects even a commentary track.
        let commentary = select_audio_track(&tracks, &TrackSelector::Index(2)).unwrap();
        assert!(commentary.is_commentary);

        // Out-of-range index fails closed.
        let error = select_audio_track(&tracks, &TrackSelector::Index(9)).unwrap_err();
        assert!(error.to_string().contains("index:9"), "{error}");
        assert!(
            error.to_string().contains("jpn"),
            "available tracks summarized: {error}"
        );

        // Unknown language fails closed with the available list.
        let error =
            select_audio_track(&tracks, &TrackSelector::Language("fra".to_string())).unwrap_err();
        assert!(error.to_string().contains("language:fra"), "{error}");
        assert!(error.to_string().contains("audio #0"), "{error}");

        // FirstAudio is literal.
        let first = select_audio_track(&tracks, &TrackSelector::FirstAudio).unwrap();
        assert_eq!(first.audio_index, 0);
    }

    #[test]
    fn default_commentary_is_deprioritized_behind_main_track() {
        let mut tracks = vec![
            manual_track(0, 1, Some("eng"), Some("Commentary"), true, false),
            manual_track(1, 2, Some("eng"), Some("Main"), false, false),
        ];
        tracks[0].is_commentary = true;
        let picked = select_audio_track(&tracks, &TrackSelector::Default).unwrap();
        assert_eq!(
            picked.audio_index, 1,
            "main track beats a commentary default"
        );

        // Title-based commentary detection (no disposition flag).
        let tracks = vec![
            manual_track(
                0,
                1,
                Some("eng"),
                Some("Director's Commentary"),
                false,
                false,
            ),
            manual_track(1, 2, Some("eng"), Some("Main"), false, false),
        ];
        assert!(is_commentary_track(&tracks[0]));
        let picked =
            select_audio_track(&tracks, &TrackSelector::Language("eng".to_string())).unwrap();
        assert_eq!(picked.audio_index, 1);

        // Commentary is still selectable when it is the only candidate.
        let only = vec![manual_track(
            0,
            1,
            Some("eng"),
            Some("Commentary"),
            false,
            true,
        )];
        let picked = select_audio_track(&only, &TrackSelector::Default).unwrap();
        assert_eq!(picked.audio_index, 0);
    }

    #[test]
    fn commentary_title_detection() {
        let titled = |title: &str| {
            let mut track = manual_track(0, 0, None, Some(title), false, false);
            track.is_commentary = false;
            is_commentary_track(&track)
        };
        assert!(titled("Commentary"));
        assert!(titled("Director commentary"));
        assert!(titled("Audio Description"));
        assert!(titled("Descriptive Audio"));
        assert!(titled("Isolated Score"));
        assert!(!titled("Main"));
        assert!(!titled("English"));
    }

    #[test]
    fn probe_command_args_shape() {
        let args = probe_command_args(Path::new("movie.mkv"));
        let strings: Vec<String> = args
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(strings[0], "-v");
        assert!(strings.contains(&FFPROBE_SHOW_ENTRIES.to_string()));
        assert_eq!(strings[strings.len() - 2], "json");
        assert_eq!(strings[strings.len() - 1], "movie.mkv");
    }

    #[test]
    fn empty_track_list_always_fails() {
        let tracks: Vec<AudioTrackInfo> = Vec::new();
        for selector in [
            TrackSelector::Index(0),
            TrackSelector::Language("eng".to_string()),
            TrackSelector::Default,
            TrackSelector::FirstAudio,
        ] {
            assert!(
                select_audio_track(&tracks, &selector).is_err(),
                "{selector}"
            );
        }
    }
}
