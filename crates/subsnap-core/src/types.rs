//! Small, format-independent value types shared by every subsystem.
//!
//! These types deliberately carry no I/O and no format-specific rendering
//! beyond timestamp formatting/parsing helpers. In particular, timings taken
//! from a subtitle file are stored twice in spirit: as [`TimeMs`] values for
//! arithmetic, and as [`ByteSpan`]s into the original file for lossless
//! patching (see [`DialogueEvent`]).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{Result, SubsnapError};
use crate::subtitle::EventKind;

/// A point (or duration) on the millisecond timeline.
///
/// Milliseconds are stored as `i64` so that *offsets* and intermediate
/// computations may legitimately be negative. Timestamps read from a
/// subtitle file are always `>= 0`; a negative result after applying a
/// [`SyncModel`] is the caller's responsibility to clamp or reject.
///
/// [`SyncModel`]: crate::types::SyncModel
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TimeMs(pub i64);

impl TimeMs {
    /// The zero instant / zero duration.
    pub const ZERO: Self = Self(0);

    /// One second, in milliseconds. Convenience for duration arithmetic.
    pub const ONE_SECOND: Self = Self(1_000);

    /// Creates a timestamp from a millisecond count.
    pub const fn new(ms: i64) -> Self {
        Self(ms)
    }

    /// Returns the raw millisecond count.
    pub const fn as_millis(self) -> i64 {
        self.0
    }

    /// Creates a timestamp from a whole-seconds count (`seconds * 1000`).
    pub const fn from_seconds(seconds: i64) -> Self {
        Self(seconds.saturating_mul(1_000))
    }

    /// Creates a timestamp from fractional seconds, rounded to the nearest
    /// millisecond. `NaN` maps to [`TimeMs::ZERO`]; out-of-range values
    /// saturate instead of wrapping.
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_seconds_f64(seconds: f64) -> Self {
        if seconds.is_nan() {
            return Self::ZERO;
        }
        Self((seconds * 1_000.0).round() as i64)
    }

    /// Creates a timestamp from a standard duration, saturating at
    /// [`i64::MAX`] milliseconds for absurdly large durations.
    pub fn from_std_duration(duration: std::time::Duration) -> Self {
        let ms = duration.as_millis();
        if ms > i64::MAX as u128 {
            Self(i64::MAX)
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let ms = ms as i64;
            Self(ms)
        }
    }

    /// Checked addition of a signed millisecond offset.
    pub const fn checked_add_ms(self, offset_ms: i64) -> Option<Self> {
        match self.0.checked_add(offset_ms) {
            Some(ms) => Some(Self(ms)),
            None => None,
        }
    }

    /// Checked subtraction of a signed millisecond offset.
    pub const fn checked_sub_ms(self, offset_ms: i64) -> Option<Self> {
        match self.0.checked_sub(offset_ms) {
            Some(ms) => Some(Self(ms)),
            None => None,
        }
    }

    /// Renders the timestamp in SRT syntax: `HH:MM:SS,mmm`.
    ///
    /// Negative values are rendered with a leading `-` applied to the
    /// absolute value; real subtitle timestamps are never negative.
    pub fn to_srt_timestamp(self) -> String {
        let (sign, abs) = split_sign(self.0);
        format!(
            "{sign}{:02}:{:02}:{:02},{:03}",
            abs / 3_600_000,
            (abs / 60_000) % 60,
            (abs / 1_000) % 60,
            abs % 1_000,
        )
    }

    /// Renders the timestamp in ASS/SSA syntax: `H:MM:SS.cc`.
    ///
    /// ASS timestamps have centisecond precision, so the value is rounded
    /// to the *nearest* centisecond (`1235 ms` -> `0:00:01.24`). Truncation
    /// would instead introduce a systematic -5 ms bias (up to -9 ms) in
    /// every shifted cue. Negative values are rendered with a leading `-`
    /// applied to the rounded magnitude.
    pub fn to_ass_timestamp(self) -> String {
        let (sign, abs) = split_sign(self.0);
        let total_cs = (abs + 5) / 10;
        format!(
            "{sign}{}:{:02}:{:02}.{:02}",
            total_cs / 360_000,
            (total_cs / 6_000) % 60,
            (total_cs / 100) % 60,
            total_cs % 100,
        )
    }

    /// Parses an SRT timestamp (`HH:MM:SS,mmm`).
    ///
    /// The millisecond separator may be `,` (standard SRT) or `.` (a common
    /// variant produced by other tools). Hours may have any number of
    /// digits; minutes and seconds must be below 60 and the millisecond
    /// part must have exactly three digits.
    pub fn parse_srt_timestamp(text: &str) -> Result<Self> {
        let separator = if text.contains(',') { ',' } else { '.' };
        parse_timestamp(text.trim(), separator, "srt timestamp", 3, 1)
    }

    /// Parses an ASS/SSA timestamp (`H:MM:SS.cc`).
    ///
    /// The fractional part must have exactly two digits (centiseconds) and
    /// is scaled to milliseconds.
    pub fn parse_ass_timestamp(text: &str) -> Result<Self> {
        parse_timestamp(text, '.', "ass timestamp", 2, 10)
    }
}

impl Default for TimeMs {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<i64> for TimeMs {
    fn from(ms: i64) -> Self {
        Self(ms)
    }
}

impl From<TimeMs> for i64 {
    fn from(value: TimeMs) -> Self {
        value.0
    }
}

impl std::ops::Add for TimeMs {
    type Output = Self;

    /// Saturating addition of two timestamps/durations.
    fn add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }
}

impl std::ops::Add<i64> for TimeMs {
    type Output = Self;

    /// Saturating addition of a millisecond offset.
    fn add(self, rhs: i64) -> Self {
        Self(self.0.saturating_add(rhs))
    }
}

impl std::ops::Sub for TimeMs {
    type Output = Self;

    /// Saturating subtraction; for two timestamps this is the signed
    /// duration between them.
    fn sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl std::ops::Sub<i64> for TimeMs {
    type Output = Self;

    /// Saturating subtraction of a millisecond offset.
    fn sub(self, rhs: i64) -> Self {
        Self(self.0.saturating_sub(rhs))
    }
}

impl std::ops::AddAssign<i64> for TimeMs {
    fn add_assign(&mut self, rhs: i64) {
        self.0 = self.0.saturating_add(rhs);
    }
}

/// Splits a signed millisecond count into a sign prefix and its magnitude.
fn split_sign(ms: i64) -> (&'static str, u64) {
    if ms < 0 {
        ("-", ms.unsigned_abs())
    } else {
        ("", ms as u64)
    }
}

/// Shared strict parser behind [`TimeMs::parse_srt_timestamp`] and
/// [`TimeMs::parse_ass_timestamp`].
fn parse_timestamp(
    text: &str,
    separator: char,
    format_name: &str,
    fraction_digits: usize,
    fraction_scale_ms: i64,
) -> Result<TimeMs> {
    let err = |reason: &str| SubsnapError::Parse {
        format: format_name.to_string(),
        reason: format!("invalid timestamp {text:?}: {reason}"),
    };

    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(err("empty timestamp"));
    }
    let (negative, body) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    let (hms, fraction) = body
        .split_once(separator)
        .ok_or_else(|| err("missing millisecond/centisecond separator"))?;
    if fraction.len() != fraction_digits || !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err("fractional part has the wrong number of digits"));
    }

    let mut parts = hms.split(':');
    let (Some(hours), Some(minutes), Some(seconds), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(err("expected H:MM:SS"));
    };
    let parse_component = |raw: &str, what: &str| -> Result<i64> {
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(err(&format!("{what} is not numeric")));
        }
        raw.parse::<i64>()
            .map_err(|_| err(&format!("{what} is out of range")))
    };
    let hours = parse_component(hours, "hours")?;
    let minutes = parse_component(minutes, "minutes")?;
    let seconds = parse_component(seconds, "seconds")?;
    if minutes > 59 || seconds > 59 {
        return Err(err("minutes and seconds must be below 60"));
    }
    let fraction_value: i64 = fraction
        .parse()
        .map_err(|_| err("fractional part is out of range"))?;

    let total_ms = hours
        .checked_mul(3_600_000)
        .and_then(|h| h.checked_add(minutes.checked_mul(60_000).unwrap_or(i64::MAX)))
        .and_then(|m| m.checked_add(seconds.checked_mul(1_000).unwrap_or(i64::MAX)))
        .and_then(|s| {
            s.checked_add(
                fraction_value
                    .checked_mul(fraction_scale_ms)
                    .unwrap_or(i64::MAX),
            )
        })
        .ok_or_else(|| err("timestamp is out of range"))?;

    Ok(TimeMs(if negative { -total_ms } else { total_ms }))
}

/// A half-open byte range `[start, end)` inside an original subtitle file.
///
/// This is the heart of the lossless-patching invariant: a parser records
/// where each timestamp lives in the raw bytes, and an aligner only ever
/// rewrites those ranges. Everything outside the spans — BOM, CRLF line
/// endings, headers, styles, comments, override tags — is copied verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ByteSpan {
    /// Inclusive byte offset of the first byte of the range.
    pub start: usize,
    /// Exclusive byte offset one past the last byte of the range.
    pub end: usize,
}

impl ByteSpan {
    /// Creates a span from its inclusive start and exclusive end offsets.
    ///
    /// The caller is responsible for `start <= end`; use
    /// [`ByteSpan::is_valid_for`] to check a span against a concrete buffer.
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Number of bytes covered by the span (`0` for an inverted span).
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Whether the span covers no bytes.
    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    /// Whether `start <= end <= buffer_len`.
    pub fn is_valid_for(&self, buffer_len: usize) -> bool {
        self.start <= self.end && self.end <= buffer_len
    }

    /// Returns the covered slice of `bytes`, or `None` if the span is out
    /// of bounds or inverted for this buffer.
    pub fn slice<'a>(&self, bytes: &'a [u8]) -> Option<&'a [u8]> {
        if self.is_valid_for(bytes.len()) {
            bytes.get(self.start..self.end)
        } else {
            None
        }
    }
}

/// A contiguous span of detected speech produced by VAD post-processing.
///
/// The interval is half-open, `[start, end)`. Segments are derived from the
/// streaming probability activity vector, merged across short silences and
/// padded as configured — that post-processing is a later phase; this type
/// is only the contract the aligner consumes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechSegment {
    /// Inclusive start of the speech span.
    pub start: TimeMs,
    /// Exclusive end of the speech span.
    pub end: TimeMs,
    /// Highest speech probability observed inside the segment, if the VAD
    /// backend reports probabilities.
    pub peak_probability: Option<ConfidenceScore>,
}

impl SpeechSegment {
    /// Length of the segment, clamped at zero for inverted spans.
    pub fn duration(&self) -> TimeMs {
        TimeMs(self.end.0.saturating_sub(self.start.0).max(0))
    }

    /// Whether `instant` lies in `[start, end)`.
    pub fn contains(&self, instant: TimeMs) -> bool {
        self.start <= instant && instant < self.end
    }

    /// Whether this segment overlaps `other` (half-open intervals).
    pub fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// A parsed subtitle event — a spoken dialogue line, a sign/effect, a
/// comment, or another preserved-only event, depending on [`EventKind`].
///
/// The name is historical (`DialogueEvent` is the mandated core type); the
/// [`kind`](DialogueEvent::kind) field carries the real classification and
/// only [`EventKind::Dialogue`] is an alignment candidate.
///
/// [`EventKind`]: crate::subtitle::EventKind
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DialogueEvent {
    /// Zero-based ordinal of this event among all parsed events, in file
    /// order (including comments and other non-dialogue events).
    pub index: usize,
    /// Classification of the event (dialogue vs. sign/effect vs. preserved).
    pub kind: EventKind,
    /// Original (pre-alignment) start timestamp.
    pub start: TimeMs,
    /// Original (pre-alignment) end timestamp.
    pub end: TimeMs,
    /// Byte range of the start timestamp inside the original file.
    pub start_span: ByteSpan,
    /// Byte range of the end timestamp inside the original file.
    pub end_span: ByteSpan,
    /// Decoded event text, used for classification and diagnostics only.
    ///
    /// It is never re-serialized into the output file: output is produced
    /// exclusively by patching [`start_span`](DialogueEvent::start_span)
    /// and [`end_span`](DialogueEvent::end_span) in the original bytes.
    pub text: String,
}

impl DialogueEvent {
    /// Whether this event should participate in speech alignment.
    pub fn is_speech(&self) -> bool {
        self.kind.is_alignable()
    }

    /// Original on-screen duration, clamped at zero for inverted spans.
    pub fn duration(&self) -> TimeMs {
        TimeMs(self.end.0.saturating_sub(self.start.0).max(0))
    }
}

/// One affine piece of a [`SyncModel::Piecewise`] model.
///
/// Maps an original timestamp `t` (milliseconds) inside
/// `[orig_start, orig_end)` to `round(t * scale) + offset_ms`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PiecewiseSegment {
    /// Inclusive original-timeline start covered by this piece.
    pub orig_start: TimeMs,
    /// Exclusive original-timeline end covered by this piece.
    pub orig_end: TimeMs,
    /// Multiplicative factor (e.g. an fps ratio such as `23.976 / 25.0`).
    pub scale: f64,
    /// Additive offset in milliseconds.
    pub offset_ms: i64,
}

impl PiecewiseSegment {
    /// Whether `instant` lies in `[orig_start, orig_end)`.
    pub fn contains(&self, instant: TimeMs) -> bool {
        self.orig_start <= instant && instant < self.orig_end
    }

    /// Applies this piece's affine mapping to `instant`.
    pub fn apply(&self, instant: TimeMs) -> TimeMs {
        apply_affine(instant, self.scale, self.offset_ms)
    }
}

/// The synchronization model solved by an aligner: how original subtitle
/// timestamps map onto the audio timeline.
///
/// * `Constant` — a single offset (the common "subs are 2 s late" case;
///   corresponds to CLI `--mode offset`).
/// * `Linear` — `t * scale + offset`; a pure fps conversion is the special
///   case `offset = 0` (corresponds to CLI `--mode fps`).
/// * `Piecewise` — independent affine pieces, e.g. after a split (a
///   mid-file cut/join) or scene-based re-anchoring (CLI `--mode split`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SyncModel {
    /// Constant offset: `t + offset_ms`.
    Constant {
        /// Offset added to every timestamp, in milliseconds.
        offset_ms: i64,
    },
    /// Linear (affine) mapping: `round(t * scale) + offset_ms`.
    Linear {
        /// Multiplicative factor applied to original timestamps.
        scale: f64,
        /// Additive offset in milliseconds, applied after scaling.
        offset_ms: i64,
    },
    /// Piecewise-affine mapping with one piece per timeline region.
    Piecewise {
        /// Ordered pieces; see [`SyncModel::apply`] for gap handling.
        segments: Vec<PiecewiseSegment>,
    },
}

impl SyncModel {
    /// The identity model: timestamps are returned unchanged.
    pub fn identity() -> Self {
        Self::Constant { offset_ms: 0 }
    }

    /// A purely constant-offset model.
    pub fn constant(offset_ms: i64) -> Self {
        Self::Constant { offset_ms }
    }

    /// A purely linear (affine) model.
    pub fn linear(scale: f64, offset_ms: i64) -> Self {
        Self::Linear { scale, offset_ms }
    }

    /// Whether this model leaves every timestamp unchanged.
    pub fn is_identity(&self) -> bool {
        match self {
            Self::Constant { offset_ms } => *offset_ms == 0,
            Self::Linear { scale, offset_ms } => *scale == 1.0 && *offset_ms == 0,
            Self::Piecewise { segments } => segments.is_empty(),
        }
    }

    /// Maps an original timestamp onto the audio timeline.
    ///
    /// For [`Piecewise`](SyncModel::Piecewise), the piece containing the
    /// timestamp is applied. Timestamps before the first piece use the
    /// first piece, timestamps after the last piece use the last piece, and
    /// timestamps in a gap between pieces use the next piece — extrapolation
    /// is therefore total and deterministic, though a well-formed aligner
    /// result covers the whole timeline.
    pub fn apply(&self, instant: TimeMs) -> TimeMs {
        match self {
            Self::Constant { offset_ms } => instant + *offset_ms,
            Self::Linear { scale, offset_ms } => apply_affine(instant, *scale, *offset_ms),
            Self::Piecewise { segments } => {
                let Some(first) = segments.first() else {
                    return instant;
                };
                let Some(last) = segments.last() else {
                    return instant;
                };
                let piece = if let Some(piece) = segments.iter().find(|p| p.contains(instant)) {
                    piece
                } else if instant < first.orig_start {
                    first
                } else if instant >= last.orig_end {
                    last
                } else {
                    // Instant falls in a gap between pieces: use the next piece.
                    segments
                        .iter()
                        .find(|p| p.orig_start > instant)
                        .unwrap_or(last)
                };
                piece.apply(instant)
            }
        }
    }
}

impl Default for SyncModel {
    fn default() -> Self {
        Self::identity()
    }
}

/// Applies `round(t * scale) + offset_ms` with saturating conversion.
#[allow(clippy::cast_possible_truncation)]
fn apply_affine(instant: TimeMs, scale: f64, offset_ms: i64) -> TimeMs {
    if !scale.is_finite() {
        // A non-finite scale is a bug in the aligner; fail soft to a pure
        // offset rather than producing garbage timestamps.
        return instant + offset_ms;
    }
    TimeMs((instant.as_millis() as f64 * scale).round() as i64) + offset_ms
}

/// A validated probability/confidence in the inclusive range `[0.0, 1.0]`.
///
/// Constructed via [`ConfidenceScore::new`] (fallible) or
/// [`ConfidenceScore::clamped`] (total). Serializes transparently as a JSON
/// number; deserialization rejects out-of-range values.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ConfidenceScore(f32);

impl ConfidenceScore {
    /// The lowest possible confidence.
    pub const ZERO: Self = Self(0.0);
    /// The highest possible confidence.
    pub const ONE: Self = Self(1.0);

    /// Creates a confidence from a raw probability.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] if `value` is `NaN`,
    /// infinite, or outside `[0.0, 1.0]`.
    pub fn new(value: f32) -> Result<Self> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(SubsnapError::InvalidArgument {
                reason: format!("confidence score {value} is outside the valid range [0.0, 1.0]"),
            });
        }
        Ok(Self(value))
    }

    /// Creates a confidence by clamping `value` into `[0.0, 1.0]`.
    ///
    /// `NaN` maps to [`ConfidenceScore::ZERO`].
    pub fn clamped(value: f32) -> Self {
        if value.is_nan() {
            Self::ZERO
        } else {
            Self(value.clamp(0.0, 1.0))
        }
    }

    /// Returns the underlying probability.
    pub const fn get(&self) -> f32 {
        self.0
    }

    /// Alias for [`ConfidenceScore::get`].
    pub const fn as_f32(&self) -> f32 {
        self.0
    }

    /// Whether this score meets or exceeds `threshold`.
    pub fn is_at_least(&self, threshold: Self) -> bool {
        self.0 >= threshold.0
    }
}

impl TryFrom<f32> for ConfidenceScore {
    type Error = SubsnapError;

    fn try_from(value: f32) -> std::result::Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl Serialize for ConfidenceScore {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_f32(self.0)
    }
}

impl<'de> Deserialize<'de> for ConfidenceScore {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = f32::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// Metadata describing one audio stream inside a media container, as
/// reported by `ffprobe` (see `crate::audio::probe`).
///
/// Two indices are kept strictly apart:
///
/// * `global_index` — the absolute stream index in the whole container
///   (what `ffprobe` reports as `index`; video/subtitle streams count too).
/// * `audio_index` — the 0-based index *among audio streams only*. This is
///   the user-facing index: [`TrackSelector::Index`] refers to it, and the
///   `ffmpeg` side maps the stream with `-map 0:a:<audio_index>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioTrackInfo {
    /// Absolute stream index within the whole container (`ffprobe` `index`).
    pub global_index: usize,
    /// 0-based index among audio streams only (`ffmpeg` `0:a:<audio_index>`).
    pub audio_index: usize,
    /// Codec name as reported by `ffprobe` (e.g. `"aac"`, `"dts"`, `"pcm_s16le"`).
    pub codec: String,
    /// Stream language metadata, canonicalized to a lowercase ISO 639 code
    /// (`"jpn"`/`"eng"`/…), if present. See
    /// [`crate::audio::probe::canonical_language_code`].
    pub language: Option<String>,
    /// Stream title metadata, if present.
    pub title: Option<String>,
    /// Number of audio channels in the source stream.
    pub channels: u16,
    /// Sample rate of the source stream in Hz (before any resampling).
    pub sample_rate_hz: u32,
    /// Stream duration, if the container reports one.
    pub duration_ms: Option<TimeMs>,
    /// Whether `ffprobe` flagged this stream as the default disposition.
    pub is_default: bool,
    /// Whether the disposition flags this track as commentary.
    pub is_commentary: bool,
    /// Whether the disposition flags this track as a dub.
    pub is_dub: bool,
    /// Whether the disposition flags this track for hearing-impaired viewers.
    pub is_hearing_impaired: bool,
    /// Whether the disposition flags this track as visual-impaired descriptive audio.
    pub is_visual_impaired: bool,
    /// Stream bitrate in bits per second, if reported.
    pub bitrate_bps: Option<u64>,
}

impl AudioTrackInfo {
    /// Whether the stream's language metadata equals `language` under ISO
    /// 639 code equivalence (`ja` ≡ `jpn`, `ger` ≡ `deu`, …), case-insensitive.
    /// See [`crate::audio::probe::canonical_language_code`].
    pub fn matches_language(&self, language: &str) -> bool {
        self.language
            .as_deref()
            .is_some_and(|own| crate::audio::probe::language_codes_match(own, language))
    }
}

impl std::fmt::Display for AudioTrackInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "stream #{} (audio #{}, {}, {} ch, {} Hz, lang={}, default={})",
            self.global_index,
            self.audio_index,
            self.codec,
            self.channels,
            self.sample_rate_hz,
            self.language.as_deref().unwrap_or("-"),
            self.is_default,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_track() -> AudioTrackInfo {
        AudioTrackInfo {
            global_index: 2,
            audio_index: 0,
            codec: "aac".to_string(),
            language: Some("JPN".to_string()),
            title: None,
            channels: 2,
            sample_rate_hz: 48_000,
            duration_ms: Some(TimeMs::from_seconds(90)),
            is_default: true,
            is_commentary: false,
            is_dub: false,
            is_hearing_impaired: false,
            is_visual_impaired: false,
            bitrate_bps: Some(192_000),
        }
    }

    #[test]
    fn time_ms_arithmetic() {
        let start = TimeMs::new(1_500);
        assert_eq!(start + TimeMs::new(500), TimeMs::new(2_000));
        assert_eq!(start + 250, TimeMs::new(1_750));
        assert_eq!(start - 2_000, TimeMs::new(-500));
        assert_eq!(TimeMs::new(2_000) - TimeMs::new(500), TimeMs::new(1_500));
        assert_eq!(start.checked_add_ms(-1_500), Some(TimeMs::ZERO));
        assert_eq!(TimeMs::new(i64::MAX).checked_add_ms(1), None);
        // Saturating operators never panic or wrap in debug builds.
        assert_eq!(TimeMs::new(i64::MAX) + 1, TimeMs::new(i64::MAX));
    }

    #[test]
    fn time_ms_from_seconds_variants() {
        assert_eq!(TimeMs::from_seconds(2), TimeMs::new(2_000));
        assert_eq!(TimeMs::from_seconds_f64(1.2344), TimeMs::new(1_234));
        assert_eq!(TimeMs::from_seconds_f64(1.2345), TimeMs::new(1_235));
        assert_eq!(TimeMs::from_seconds_f64(f64::NAN), TimeMs::ZERO);
        assert_eq!(
            TimeMs::from_std_duration(std::time::Duration::from_millis(42)),
            TimeMs::new(42)
        );
    }

    #[test]
    fn srt_timestamp_formats_and_parses() {
        let value = TimeMs::new(3_723_004);
        assert_eq!(value.to_srt_timestamp(), "01:02:03,004");
        assert_eq!(TimeMs::parse_srt_timestamp("01:02:03,004").unwrap(), value);
        assert_eq!(TimeMs::ZERO.to_srt_timestamp(), "00:00:00,000");
        assert!(
            TimeMs::parse_srt_timestamp(" 02:03,004 ").is_err(),
            "missing a component must fail"
        );
    }

    #[test]
    fn ass_timestamp_formats_and_parses() {
        // ASS has centisecond precision: round to nearest, never truncate.
        assert_eq!(TimeMs::new(1_234).to_ass_timestamp(), "0:00:01.23");
        assert_eq!(TimeMs::new(1_235).to_ass_timestamp(), "0:00:01.24");
        assert_eq!(TimeMs::new(59_999).to_ass_timestamp(), "0:01:00.00");
        assert_eq!(
            TimeMs::parse_srt_timestamp("00:00:01.500").unwrap(),
            TimeMs::new(1_500),
            "the dot-millisecond SRT variant must parse too"
        );
        assert_eq!(
            TimeMs::parse_ass_timestamp("1:02:03.45").unwrap(),
            TimeMs::new(3_723_450)
        );
        assert!(
            TimeMs::parse_ass_timestamp("0:00:01.234").is_err(),
            "three fractional digits are not valid ASS centiseconds"
        );
        assert!(
            TimeMs::parse_srt_timestamp("00:60:00,000").is_err(),
            "minutes >= 60 must be rejected"
        );
    }

    #[test]
    fn negative_timestamps_round_trip() {
        assert_eq!(TimeMs::new(-1_500).to_srt_timestamp(), "-00:00:01,500");
        assert_eq!(
            TimeMs::parse_srt_timestamp("-00:00:01,500").unwrap(),
            TimeMs::new(-1_500)
        );
    }

    #[test]
    fn byte_span_slicing() {
        let raw = b"00:00:01,000 --> 00:00:02,000";
        let span = ByteSpan::new(0, 12);
        assert_eq!(span.len(), 12);
        assert!(!span.is_empty());
        assert!(span.is_valid_for(raw.len()));
        assert_eq!(span.slice(raw), Some(b"00:00:01,000".as_slice()));
        assert_eq!(ByteSpan::new(0, 999).slice(raw), None);
        assert_eq!(ByteSpan::new(5, 2).slice(raw), None);
    }

    #[test]
    fn speech_segment_helpers() {
        let segment = SpeechSegment {
            start: TimeMs::new(1_000),
            end: TimeMs::new(2_500),
            peak_probability: Some(ConfidenceScore::clamped(0.9)),
        };
        assert_eq!(segment.duration(), TimeMs::new(1_500));
        assert!(segment.contains(TimeMs::new(1_000)));
        assert!(segment.contains(TimeMs::new(2_499)));
        assert!(!segment.contains(TimeMs::new(2_500)), "half-open interval");
        assert!(!segment.contains(TimeMs::new(999)));
    }

    #[test]
    fn dialogue_event_speech_classification() {
        let event = DialogueEvent {
            index: 0,
            kind: EventKind::Dialogue,
            start: TimeMs::new(1_000),
            end: TimeMs::new(3_000),
            start_span: ByteSpan::new(0, 12),
            end_span: ByteSpan::new(17, 29),
            text: "Hello".to_string(),
        };
        assert!(event.is_speech());
        assert_eq!(event.duration(), TimeMs::new(2_000));
    }

    #[test]
    fn sync_model_constant_and_linear_apply() {
        assert_eq!(
            SyncModel::constant(-250).apply(TimeMs::new(1_000)),
            TimeMs::new(750)
        );
        // 25 fps subs on a 23.976 fps timeline: pure scaling, offset 0.
        let fps = SyncModel::linear(25.0 / 23.976, 0);
        assert_eq!(fps.apply(TimeMs::ZERO), TimeMs::ZERO);
        assert_eq!(fps.apply(TimeMs::new(23_976)), TimeMs::new(25_000));
        assert!(SyncModel::identity().is_identity());
        assert!(SyncModel::constant(0).is_identity());
    }

    #[test]
    fn sync_model_piecewise_apply() {
        let model = SyncModel::Piecewise {
            segments: vec![
                PiecewiseSegment {
                    orig_start: TimeMs::ZERO,
                    orig_end: TimeMs::new(60_000),
                    scale: 1.0,
                    offset_ms: 1_000,
                },
                PiecewiseSegment {
                    orig_start: TimeMs::new(60_000),
                    orig_end: TimeMs::new(120_000),
                    scale: 1.0,
                    offset_ms: -2_000,
                },
            ],
        };
        assert_eq!(model.apply(TimeMs::new(59_500)), TimeMs::new(60_500));
        assert_eq!(model.apply(TimeMs::new(60_000)), TimeMs::new(58_000));
        // Before the first piece / after the last piece extrapolates.
        assert_eq!(model.apply(TimeMs::new(180_000)), TimeMs::new(178_000));
        let empty = SyncModel::Piecewise {
            segments: Vec::new(),
        };
        assert_eq!(empty.apply(TimeMs::new(42)), TimeMs::new(42));
    }

    #[test]
    fn confidence_score_validation_and_clamping() {
        assert_eq!(ConfidenceScore::new(0.5).unwrap().get(), 0.5);
        assert!(ConfidenceScore::new(1.5).is_err());
        assert!(ConfidenceScore::new(-0.1).is_err());
        assert!(ConfidenceScore::new(f32::NAN).is_err());
        assert_eq!(ConfidenceScore::clamped(7.0), ConfidenceScore::ONE);
        assert_eq!(ConfidenceScore::clamped(f32::NAN), ConfidenceScore::ZERO);
        assert!(ConfidenceScore::clamped(0.8).is_at_least(ConfidenceScore::clamped(0.7)));
        assert!(!ConfidenceScore::clamped(0.6).is_at_least(ConfidenceScore::clamped(0.7)));
    }

    #[test]
    fn confidence_score_json_round_trip() {
        let score = ConfidenceScore::clamped(0.75);
        assert_eq!(serde_json::to_string(&score).unwrap(), "0.75");
        let parsed: ConfidenceScore = serde_json::from_str("0.25").unwrap();
        assert_eq!(parsed.get(), 0.25);
        let invalid: std::result::Result<ConfidenceScore, serde_json::Error> =
            serde_json::from_str("1.5");
        assert!(invalid.is_err(), "out-of-range JSON must be rejected");
    }

    #[test]
    fn audio_track_language_matching() {
        let track = sample_track();
        assert!(track.matches_language("jpn"));
        assert!(track.matches_language(" JPN "));
        assert!(!track.matches_language("eng"));
        assert!(track.to_string().contains("stream #2"));
    }
}
