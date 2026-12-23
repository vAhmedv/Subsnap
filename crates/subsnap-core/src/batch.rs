//! Smart video↔subtitle pairing for batch mode (pure, filesystem-free).
//!
//! [`pair_media_files`] takes plain path lists and returns a deterministic
//! [`BatchPlan`]: exact-stem matches first (after stripping trailing
//! language/tag suffixes), then episode-number matches (`S01E01`, `1x02`,
//! anime absolute numbering). Our own `.synced.*` outputs and `.bak`
//! backups are excluded so re-running in the same folder never
//! double-syncs. A subtitle matching several videos at the same priority
//! is reported `ambiguous` instead of guessing (fail-closed), and
//! unmatched subtitles stay visible in the plan.

use std::path::{Path, PathBuf};

/// Supported video container extensions (lowercase, no dot).
pub const VIDEO_EXTENSIONS: &[&str] = &["mkv", "mp4", "m4v", "avi", "webm", "mov", "ts", "m2ts"];

/// Supported subtitle extensions (lowercase, no dot).
pub const SUBTITLE_EXTENSIONS: &[&str] = &["ass", "ssa", "srt"];

/// Trailing stem suffixes stripped before exact matching (lowercase).
const LANG_TAG_SUFFIXES: &[&str] = &[
    "tr", "en", "eng", "jpn", "forced", "sdh", "hi", "cc", "default",
];

/// One video with the subtitles paired to it (possibly several languages).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchPair {
    /// Video file path.
    pub video: PathBuf,
    /// Subtitle paths paired with this video, sorted.
    pub subtitles: Vec<PathBuf>,
}

/// The deterministic result of pairing a folder's media files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchPlan {
    /// Video→subtitles pairs, sorted by video path.
    pub pairs: Vec<BatchPair>,
    /// Subtitles with no matching video, sorted.
    pub unmatched_subtitles: Vec<PathBuf>,
    /// Subtitles matching multiple videos at equal priority (skipped).
    pub ambiguous_subtitles: Vec<PathBuf>,
    /// Videos with no paired subtitle, sorted.
    pub unmatched_videos: Vec<PathBuf>,
}

fn extension_lower(path: &Path) -> String {
    path.extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// Whether `path` looks like a supported video file.
pub fn is_video_file(path: &Path) -> bool {
    VIDEO_EXTENSIONS.contains(&extension_lower(path).as_str())
}

/// Whether `path` is one of our own generated outputs (`.synced.*` or `.bak`).
pub fn is_generated_output(path: &Path) -> bool {
    if extension_lower(path) == "bak" {
        return true;
    }
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    stem.ends_with(".synced")
}

/// Whether `path` is an eligible subtitle input (supported, not generated).
pub fn is_subtitle_file(path: &Path) -> bool {
    SUBTITLE_EXTENSIONS.contains(&extension_lower(path).as_str()) && !is_generated_output(path)
}

fn stem_lower(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// Strips trailing language/tag suffixes (`.tr`, `_en`, `-forced`, ` hi`, …)
/// repeatedly from a subtitle stem for exact matching.
fn strip_lang_suffixes(stem: &str) -> String {
    let mut result = stem.to_string();
    loop {
        let bytes = result.as_bytes();
        let mut stripped = false;
        for separator in *b"._- " {
            if let Some(pos) = bytes.iter().rposition(|byte| *byte == separator) {
                if pos == 0 {
                    continue;
                }
                let token = &result[pos + 1..];
                if LANG_TAG_SUFFIXES
                    .iter()
                    .any(|suffix| token.eq_ignore_ascii_case(suffix))
                {
                    result.truncate(pos);
                    stripped = true;
                    break;
                }
            }
        }
        if !stripped {
            return result;
        }
    }
}

/// Parsed episode identity from a file stem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EpisodeKey {
    season: Option<u32>,
    episode: u32,
}

fn episode_keys_match(left: EpisodeKey, right: EpisodeKey) -> bool {
    left.episode == right.episode
        && (left.season == right.season || left.season.is_none() || right.season.is_none())
}

/// Whether a digit run may be an episode number (noise rejection):
/// resolutions (`720p`, bare `1080`), years (1990–2035) and codec/bit
/// suffixes (`10bit`) are not episode numbers.
fn valid_episode_digits(digits: &str, following: Option<char>) -> Option<u32> {
    if digits.is_empty() || digits.len() > 3 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if following == Some('p') {
        return None; // 480p / 720p / 1080p / 2160p
    }
    let value: u32 = digits.parse().ok()?;
    if (1990..=2035).contains(&value) {
        return None; // release year
    }
    if matches!(value, 480 | 720 | 1080 | 2160) {
        return None; // bare resolution number
    }
    Some(value)
}

/// Reads the digit run starting at `start` in `lower` (ASCII-lowercased stem).
fn digit_run(lower: &[u8], start: usize) -> (usize, usize) {
    let mut end = start;
    while end < lower.len() && lower[end].is_ascii_digit() {
        end += 1;
    }
    (start, end)
}

fn following_char(lower: &[u8], end: usize) -> Option<char> {
    lower.get(end).map(|byte| *byte as char)
}

/// `S01E01` season/episode pattern.
fn find_season_episode(lower: &[u8]) -> Option<EpisodeKey> {
    for index in 0..lower.len().saturating_sub(5) {
        if lower[index] != b's' || lower[index + 3] != b'e' {
            continue;
        }
        let season_digits = &lower[index + 1..index + 3];
        let episode_digits = &lower[index + 4..index + 6];
        if season_digits.iter().all(|b| b.is_ascii_digit())
            && episode_digits.iter().all(|b| b.is_ascii_digit())
        {
            let parse = |bytes: &[u8]| std::str::from_utf8(bytes).ok()?.parse::<u32>().ok();
            if let (Some(season), Some(episode)) = (parse(season_digits), parse(episode_digits)) {
                return Some(EpisodeKey {
                    season: Some(season),
                    episode,
                });
            }
        }
    }
    None
}

/// `1x02` pattern.
fn find_x_episode(lower: &[u8]) -> Option<EpisodeKey> {
    for index in 0..lower.len() {
        if lower[index] != b'x' {
            continue;
        }
        // 1–2 digits immediately before, exactly 2 after.
        let before_start = (0..index)
            .rev()
            .take_while(|&i| lower[i].is_ascii_digit())
            .last()
            .unwrap_or(index);
        let before = &lower[before_start..index];
        let (digits_start, digits_end) = digit_run(lower, index + 1);
        let after = &lower[digits_start..digits_end];
        if before.is_empty() || before.len() > 2 || after.len() != 2 {
            continue;
        }
        if before_start > 0 && lower[before_start - 1].is_ascii_alphanumeric() {
            continue;
        }
        if let Some(episode) = valid_episode_digits(
            std::str::from_utf8(after).ok()?,
            following_char(lower, digits_end),
        ) {
            return Some(EpisodeKey {
                season: None,
                episode,
            });
        }
    }
    None
}

/// Prefixed patterns: ` - 01`, `EP01`, `E01`, `[01]` (in that priority).
fn find_anime_episode(lower: &[u8]) -> Option<EpisodeKey> {
    // ` - NN`
    if let Some(pos) = find_subslice(lower, b" - ") {
        let (start, end) = digit_run(lower, pos + 3);
        if end > start && !lower[end..].starts_with(b"bit") {
            if let Some(episode) = valid_episode_digits(
                std::str::from_utf8(&lower[start..end]).ok()?,
                following_char(lower, end),
            ) {
                return Some(EpisodeKey {
                    season: None,
                    episode,
                });
            }
        }
    }
    // `EPNN`
    if let Some(episode) = find_prefixed(lower, b"ep") {
        return Some(EpisodeKey {
            season: None,
            episode,
        });
    }
    // `[NN]`
    for (open, _) in lower.iter().enumerate().filter(|(_, b)| **b == b'[') {
        let close = lower[open..]
            .iter()
            .position(|b| *b == b']')
            .map(|relative| open + relative);
        if let Some(close) = close {
            let content = &lower[open + 1..close];
            // 8-hex CRC32 and other non-episode brackets are skipped by
            // the digit/length validation (content must be 1-3 digits).
            if let Some(episode) =
                valid_episode_digits(std::str::from_utf8(content).ok()?, Some(']'))
            {
                // Reject bit-suffixed numbers like [10bit] via content check:
                if std::str::from_utf8(content)
                    .is_ok_and(|text| text.bytes().all(|b| b.is_ascii_digit()))
                {
                    return Some(EpisodeKey {
                        season: None,
                        episode,
                    });
                }
            }
        }
    }
    // `ENN` (single letter, boundary before)
    if let Some(episode) = find_prefixed(lower, b"e") {
        return Some(EpisodeKey {
            season: None,
            episode,
        });
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Finds `prefix` (e.g. `ep`) followed by 1–3 episode digits, with a
/// non-alphanumeric boundary before the prefix.
fn find_prefixed(lower: &[u8], prefix: &[u8]) -> Option<u32> {
    for start in 0..=lower.len().saturating_sub(prefix.len()) {
        if &lower[start..start + prefix.len()] != prefix {
            continue;
        }
        if start > 0 && lower[start - 1].is_ascii_alphanumeric() {
            continue;
        }
        let (digits_start, digits_end) = digit_run(lower, start + prefix.len());
        let digits = &lower[digits_start..digits_end];
        if digits.is_empty() || digits.len() > 3 {
            continue;
        }
        if lower[digits_end..].starts_with(b"bit") {
            continue;
        }
        if let Some(episode) = valid_episode_digits(
            std::str::from_utf8(digits).ok()?,
            following_char(lower, digits_end),
        ) {
            return Some(episode);
        }
    }
    None
}

/// Extracts an episode key from a stem, or `None` when no pattern matches.
fn extract_episode(stem: &str) -> Option<EpisodeKey> {
    let lower = stem.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    find_season_episode(bytes)
        .or_else(|| find_x_episode(bytes))
        .or_else(|| find_anime_episode(bytes))
        .or_else(|| {
            // Fallback: first standalone 1–3 digit token that is not noise.
            lower
                .split(|c: char| !c.is_alphanumeric())
                .filter(|token| !token.is_empty())
                .find_map(|token| {
                    valid_episode_digits(token, None).map(|episode| EpisodeKey {
                        season: None,
                        episode,
                    })
                })
        })
}

/// Pairs videos with subtitles deterministically (see module docs).
///
/// # Matching priority
///
/// 1. Exact stem match after stripping subtitle language/tag suffixes.
/// 2. Episode-number match (`S01E01` / `1x02` / anime absolute numbers),
///    with resolution/codec/year/CRC noise excluded.
///
/// A subtitle with several same-priority candidates is `ambiguous` and is
/// not paired. Inputs may contain unsupported or generated files; those are
/// filtered out.
pub fn pair_media_files(videos: &[PathBuf], subtitles: &[PathBuf]) -> BatchPlan {
    let mut video_files: Vec<PathBuf> = videos
        .iter()
        .filter(|path| is_video_file(path))
        .cloned()
        .collect();
    video_files.sort();
    let mut subtitle_files: Vec<PathBuf> = subtitles
        .iter()
        .filter(|path| is_subtitle_file(path))
        .cloned()
        .collect();
    subtitle_files.sort();

    let video_stems: Vec<String> = video_files.iter().map(|p| stem_lower(p)).collect();
    let video_episodes: Vec<Option<EpisodeKey>> = video_files
        .iter()
        .map(|path| extract_episode(&stem_lower(path)))
        .collect();

    let mut assignments: Vec<(usize, PathBuf)> = Vec::new();
    let mut unmatched_subtitles: Vec<PathBuf> = Vec::new();
    let mut ambiguous_subtitles: Vec<PathBuf> = Vec::new();

    for subtitle in &subtitle_files {
        let raw_stem = stem_lower(subtitle);
        let stripped = strip_lang_suffixes(&raw_stem).to_ascii_lowercase();

        let mut candidates: Vec<usize> = video_stems
            .iter()
            .enumerate()
            .filter(|(_, stem)| **stem == stripped)
            .map(|(index, _)| index)
            .collect();
        if candidates.is_empty() {
            if let Some(sub_episode) = extract_episode(&raw_stem) {
                candidates = video_episodes
                    .iter()
                    .enumerate()
                    .filter_map(|(index, video_episode)| {
                        video_episode
                            .filter(|key| episode_keys_match(*key, sub_episode))
                            .map(|_| index)
                    })
                    .collect();
            }
        }

        // Same-directory preference: in recursive season layouts, a
        // subtitle pairs with the video in its own folder when one exists
        // (same-stem files in other folders are fallbacks, not rivals).
        let same_dir: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&index| video_files[index].parent() == subtitle.parent())
            .collect();
        if !same_dir.is_empty() {
            candidates = same_dir;
        }

        match candidates.as_slice() {
            [only] => assignments.push((*only, subtitle.clone())),
            [] => unmatched_subtitles.push(subtitle.clone()),
            _ => ambiguous_subtitles.push(subtitle.clone()),
        }
    }

    let mut pairs: Vec<BatchPair> = Vec::new();
    for (video_index, video) in video_files.iter().enumerate() {
        let subs: Vec<PathBuf> = assignments
            .iter()
            .filter(|&&(index, _)| index == video_index)
            .map(|(_, subtitle)| subtitle.clone())
            .collect();
        if !subs.is_empty() {
            pairs.push(BatchPair {
                video: video.clone(),
                subtitles: subs,
            });
        }
    }
    let matched_videos: Vec<&Path> = pairs.iter().map(|pair| pair.video.as_path()).collect();
    let unmatched_videos: Vec<PathBuf> = video_files
        .iter()
        .filter(|video| !matched_videos.contains(&video.as_path()))
        .cloned()
        .collect();

    BatchPlan {
        pairs,
        unmatched_subtitles,
        ambiguous_subtitles,
        unmatched_videos,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths(names: &[&str]) -> Vec<PathBuf> {
        names.iter().map(PathBuf::from).collect()
    }

    #[test]
    fn exact_stem_with_language_suffix() {
        let plan = pair_media_files(
            &paths(&["Show.S01E01.BluRay.mkv"]),
            &paths(&["Show.S01E01.BluRay.tr.ass"]),
        );
        assert_eq!(plan.pairs.len(), 1);
        assert_eq!(plan.pairs[0].subtitles.len(), 1);
        assert!(plan.unmatched_subtitles.is_empty());
        assert!(plan.ambiguous_subtitles.is_empty());
    }

    #[test]
    fn episode_match_with_noise_tokens() {
        let plan = pair_media_files(
            &paths(&["Show.S01E01.1080p.BluRay.x265.10bit.mkv"]),
            &paths(&["Show - 01 [SubGroup][A1B2C3D4].tr.ass"]),
        );
        assert_eq!(plan.pairs.len(), 1, "plan: {plan:?}");
        assert_eq!(
            plan.pairs[0].video,
            PathBuf::from("Show.S01E01.1080p.BluRay.x265.10bit.mkv")
        );
    }

    #[test]
    fn year_and_resolution_are_not_episodes() {
        let plan = pair_media_files(
            &paths(&["Anime.2024.EP03.720p.mkv"]),
            &paths(&["Anime - 03.srt"]),
        );
        assert_eq!(plan.pairs.len(), 1, "plan: {plan:?}");
        // And the episode extraction itself:
        assert_eq!(
            extract_episode("anime.2024.ep03.720p").map(|k| k.episode),
            Some(3)
        );
        assert_eq!(extract_episode("show 2024 720p"), None);
    }

    #[test]
    fn one_video_two_subtitle_languages_both_pair() {
        let plan = pair_media_files(
            &paths(&["ep01.mkv"]),
            &paths(&["ep01.tr.ass", "ep01.en.srt"]),
        );
        assert_eq!(plan.pairs.len(), 1);
        assert_eq!(plan.pairs[0].subtitles.len(), 2);
    }

    #[test]
    fn generated_outputs_are_excluded() {
        let plan = pair_media_files(
            &paths(&["ep01.mkv", "ep01.synced.mkv"]),
            &paths(&["ep01.ass", "ep01.synced.ass", "ep01.ass.bak"]),
        );
        assert_eq!(plan.pairs.len(), 1);
        assert_eq!(plan.pairs[0].subtitles, paths(&["ep01.ass"]));
        assert!(
            plan.unmatched_subtitles.is_empty(),
            "generated files are ignored, not unmatched"
        );
    }

    #[test]
    fn ambiguous_subtitle_is_not_guessed() {
        // Season-less "Show - 01" matches both S01E01 and S02E01 equally.
        let plan = pair_media_files(
            &paths(&["Show.S01E01.mkv", "Show.S02E01.mkv"]),
            &paths(&["Show - 01.ass"]),
        );
        assert!(plan.pairs.is_empty(), "ambiguous must not pair: {plan:?}");
        assert_eq!(plan.ambiguous_subtitles, paths(&["Show - 01.ass"]));
    }

    #[test]
    fn same_stem_files_pair_within_their_own_directory() {
        let plan = pair_media_files(
            &paths(&["Season 1/ep01.mkv", "Season 2/ep01.mkv"]),
            &paths(&["Season 1/ep01.ass", "Season 2/ep01.ass"]),
        );
        assert_eq!(plan.pairs.len(), 2, "plan: {plan:?}");
        assert!(plan.ambiguous_subtitles.is_empty());
        for pair in &plan.pairs {
            assert_eq!(pair.video.parent(), pair.subtitles[0].parent());
        }
    }

    #[test]
    fn unmatched_subtitles_are_listed() {
        let plan = pair_media_files(
            &paths(&["ep01.mkv"]),
            &paths(&["ep01.ass", "ep99.ass", "notes.txt"]),
        );
        assert_eq!(plan.pairs.len(), 1);
        assert_eq!(plan.unmatched_subtitles, paths(&["ep99.ass"]));
        assert!(plan.unmatched_videos.is_empty());
    }

    #[test]
    fn x_pattern_and_case_insensitive_extensions() {
        let plan = pair_media_files(&paths(&["Show 1x02.MKV"]), &paths(&["show.s01e02.ASS"]));
        assert_eq!(plan.pairs.len(), 1, "plan: {plan:?}");
    }

    #[test]
    fn episode_extraction_patterns() {
        let cases = &[
            ("show.s01e01.1080p", Some((Some(1), 1))),
            ("show 1x02", Some((None, 2))),
            ("anime - 03", Some((None, 3))),
            ("anime ep03", Some((None, 3))),
            ("anime e03", Some((None, 3))),
            ("anime [03] fansub", Some((None, 3))),
            ("show 2024", None),
            ("show 720p", None),
            ("show x265 10bit", None),
            ("show [A1B2C3D4]", None),
        ];
        for (stem, expected) in cases {
            let actual = extract_episode(stem).map(|key| (key.season, key.episode));
            assert_eq!(actual, *expected, "stem {stem:?}");
        }
    }
}
