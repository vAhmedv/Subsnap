//! FFT-based linear cross-correlation of zero-mean activity signals.
//!
//! The audio spectrum is planned and transformed **once** per alignment
//! ([`PreparedAudio`]); every subtitle hypothesis (FPS scale) then only
//! needs its own FFT plus a spectral product `A * conj(S)` and one inverse
//! FFT. Zero padding to `next_power_of_two(audio_len + subtitle_len)` makes
//! the circular correlation equal to the linear one.
//!
//! Lag convention: `corr[lag]` (frames) is `Σ_i audio[i + lag] * sub[i]`
//! over zero-mean signals — i.e. how far subtitle time must be shifted
//! (`+lag` frames) to sit on the audio. The model offset in ms is
//! `lag_frames * frame_ms` (refined by parabolic interpolation).

use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::Fft;

use crate::types::TimeMs;

/// Smallest power of two `>= n` (at least 1).
pub fn next_power_of_two(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// Parabolic sub-sample peak offset from three neighbouring values.
///
/// Returns a delta in `[-1, 1]` (0 when the triple has no interior maximum).
pub fn parabolic_delta(ym1: f32, y0: f32, yp1: f32) -> f64 {
    let denominator = f64::from(ym1) - 2.0 * f64::from(y0) + f64::from(yp1);
    if denominator >= 0.0 {
        return 0.0;
    }
    let delta = 0.5 * (f64::from(ym1) - f64::from(yp1)) / denominator;
    delta.clamp(-1.0, 1.0)
}

/// One hypothesis' correlation curve over the searched lag window.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelationCurve {
    /// Correlation values for lags `-max_lag_frames..=+max_lag_frames`;
    /// index `lag + max_lag_frames`.
    pub values: Vec<f32>,
    /// Search bound actually used (frames).
    pub max_lag_frames: i64,
    /// Integer lag (frames) of the peak inside the window.
    pub peak_lag_frames: i64,
    /// Raw correlation value at the peak.
    pub peak_value: f32,
    /// Peak normalized by `‖audio_centered‖ * ‖subtitle_centered‖`
    /// (Pearson-style, in `[-1, 1]`); comparable across hypotheses.
    pub normalized_peak: f32,
}

impl CorrelationCurve {
    /// Value at an integer lag, or `None` outside the searched window.
    pub fn value_at(&self, lag_frames: i64) -> Option<f32> {
        let index = lag_frames.checked_add(self.max_lag_frames)?;
        usize::try_from(index)
            .ok()
            .and_then(|i| self.values.get(i).copied())
    }

    /// Fractional lag in frames after parabolic peak interpolation.
    pub fn fractional_lag_frames(&self) -> f64 {
        let center = (self.peak_lag_frames + self.max_lag_frames) as usize;
        let (Some(ym1), Some(y0), Some(yp1)) = (
            self.values.get(center.wrapping_sub(1)),
            self.values.get(center),
            self.values.get(center + 1),
        ) else {
            return self.peak_lag_frames as f64;
        };
        // At the very edge of the window a neighbour is missing: stay integer.
        if center == 0 || center + 1 >= self.values.len() {
            return self.peak_lag_frames as f64;
        }
        self.peak_lag_frames as f64 + parabolic_delta(*ym1, *y0, *yp1)
    }

    /// Fractional lag converted to a millisecond offset.
    pub fn offset_ms(&self, frame_ms: u32) -> TimeMs {
        TimeMs::new((self.fractional_lag_frames() * f64::from(frame_ms)).round() as i64)
    }
}

/// Audio side prepared once: centered signal's FFT (reused per hypothesis).
pub struct PreparedAudio {
    fft_size: usize,
    spectrum: Vec<Complex<f32>>,
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    norm: f32,
    audio_len: usize,
    max_lag_frames: i64,
}

impl PreparedAudio {
    /// Zero-means `audio_scores` and computes its FFT at a size that also
    /// fits the longest expected subtitle raster (`max_subtitle_len`).
    pub fn new(audio_scores: &[f32], max_subtitle_len: usize, max_lag_frames: i64) -> Self {
        // Size must also keep every searched lag unambiguous: lags are
        // read from circular bins, so |lag| >= fft_size/2 would alias onto
        // a negative lag with the identical bin value.
        let lag_span = (max_lag_frames.max(0) as usize)
            .saturating_mul(2)
            .saturating_add(1);
        let fft_size = next_power_of_two((audio_scores.len() + max_subtitle_len).max(lag_span));
        let mut planner = rustfft::FftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(fft_size);
        let inverse = planner.plan_fft_inverse(fft_size);

        let mean = mean_of(audio_scores);
        let mut spectrum = vec![Complex::new(0.0, 0.0); fft_size];
        let mut norm_sq = 0.0f32;
        for (index, score) in audio_scores.iter().enumerate() {
            let centered = score - mean;
            norm_sq += centered * centered;
            spectrum[index] = Complex::new(centered, 0.0);
        }
        forward.process(&mut spectrum);

        Self {
            fft_size,
            spectrum,
            forward,
            inverse,
            norm: norm_sq.sqrt(),
            audio_len: audio_scores.len(),
            max_lag_frames: max_lag_frames.max(0),
        }
    }

    /// FFT size in use (zero-padded linear-correlation size).
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Correlates one subtitle raster (any length ≤ the prepared bound)
    /// against the prepared audio. Searches lags within ±`max_offset`.
    pub fn correlate(&self, subtitle: &[f32]) -> CorrelationCurve {
        let sub_mean = mean_of(subtitle);
        let mut sub_norm_sq = 0.0f32;
        let mut sub_spectrum = vec![Complex::new(0.0, 0.0); self.fft_size];
        for (index, value) in subtitle.iter().enumerate().take(self.fft_size) {
            let centered = value - sub_mean;
            sub_norm_sq += centered * centered;
            sub_spectrum[index] = Complex::new(centered, 0.0);
        }
        let sub_norm = sub_norm_sq.sqrt();
        self.forward.process(&mut sub_spectrum);

        // Spectral product A * conj(S), then inverse FFT.
        let mut product: Vec<Complex<f32>> = self
            .spectrum
            .iter()
            .zip(sub_spectrum.iter())
            .map(|(audio, sub)| audio * sub.conj())
            .collect();
        self.inverse.process(&mut product);
        let scale = 1.0 / self.fft_size as f32;
        for value in &mut product {
            *value *= scale;
        }

        let bound = self
            .max_lag_frames
            .min((self.audio_len + subtitle.len()) as i64)
            .min((self.fft_size / 2) as i64)
            .max(0);
        let mut values = Vec::with_capacity((2 * bound + 1) as usize);
        let mut peak_lag: i64 = 0;
        let mut peak_value = f32::NEG_INFINITY;
        for lag in -bound..=bound {
            let circular = if lag >= 0 {
                lag as usize
            } else {
                self.fft_size - ((-lag) as usize)
            };
            let value = product[circular].re;
            if value > peak_value {
                peak_value = value;
                peak_lag = lag;
            }
            values.push(value);
        }

        let denominator = self.norm * sub_norm;
        let normalized_peak = if denominator > 0.0 {
            peak_value / denominator
        } else {
            0.0
        };

        CorrelationCurve {
            values,
            max_lag_frames: bound,
            peak_lag_frames: peak_lag,
            peak_value,
            normalized_peak,
        }
    }
}

fn mean_of(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bursts(len: usize, ranges: &[(usize, usize)]) -> Vec<f32> {
        let mut signal = vec![0.0f32; len];
        for &(start, end) in ranges {
            for slot in signal.iter_mut().take(end.min(len)).skip(start) {
                *slot = 1.0;
            }
        }
        signal
    }

    #[test]
    fn next_power_of_two_cases() {
        assert_eq!(next_power_of_two(0), 1);
        assert_eq!(next_power_of_two(1), 1);
        assert_eq!(next_power_of_two(5), 8);
        assert_eq!(next_power_of_two(1024), 1024);
    }

    #[test]
    fn finds_known_positive_lag() {
        // Subtitle bursts sit 7 frames earlier than the audio bursts, so
        // the subtitle must shift by +7 frames to align.
        let audio = bursts(200, &[(10, 20), (80, 90), (150, 165)]);
        let subtitle = bursts(200, &[(3, 13), (73, 83), (143, 158)]);
        let prepared = PreparedAudio::new(&audio, subtitle.len(), 50);
        let curve = prepared.correlate(&subtitle);
        assert_eq!(curve.peak_lag_frames, 7);
        assert!(
            curve.normalized_peak > 0.9,
            "normalized {}",
            curve.normalized_peak
        );
        assert_eq!(curve.offset_ms(20), TimeMs::new(140));
    }

    #[test]
    fn finds_known_negative_lag() {
        let audio = bursts(200, &[(50, 70), (120, 140)]);
        let subtitle = bursts(200, &[(62, 82), (132, 152)]);
        let prepared = PreparedAudio::new(&audio, subtitle.len(), 50);
        let curve = prepared.correlate(&subtitle);
        assert_eq!(curve.peak_lag_frames, -12);
        assert_eq!(curve.offset_ms(20), TimeMs::new(-240));
    }

    #[test]
    fn zero_mean_removes_constant_signals() {
        // Constant signals center to zero: no spurious peak, norm 0.
        let audio = vec![0.5f32; 128];
        let subtitle = vec![0.5f32; 128];
        let prepared = PreparedAudio::new(&audio, subtitle.len(), 20);
        let curve = prepared.correlate(&subtitle);
        assert_eq!(curve.normalized_peak, 0.0);
        assert!(curve.peak_value.abs() < 1e-6);
    }

    #[test]
    fn parabolic_delta_cases() {
        // Symmetric peak: no shift.
        assert_eq!(parabolic_delta(1.0, 2.0, 1.0), 0.0);
        // Right neighbour larger: shift right.
        let delta = parabolic_delta(0.0, 1.0, 0.5);
        assert!((0.0..=1.0).contains(&delta), "{delta}");
        assert!(delta > 0.0, "{delta}");
        // Left neighbour larger: shift left.
        let delta = parabolic_delta(0.5, 1.0, 0.0);
        assert!((-1.0..0.0).contains(&delta), "{delta}");
        // No interior maximum (convex): no shift.
        assert_eq!(parabolic_delta(2.0, 1.0, 2.0), 0.0);
    }

    #[test]
    fn large_lag_is_not_aliased_to_negative() {
        // Regression: with a search bound wider than fft_size/2, the true
        // peak bin also appears at a negative alias lag; the FFT sizing
        // must keep the searched window unambiguous.
        let audio = bursts(9_500, &[(6_000, 6_100), (8_000, 8_100)]);
        let subtitle = bursts(9_500, &[(0, 100), (2_000, 2_100)]);
        let prepared = PreparedAudio::new(&audio, subtitle.len(), 30_000);
        let curve = prepared.correlate(&subtitle);
        assert_eq!(curve.peak_lag_frames, 6_000);
    }

    #[test]
    fn lag_search_bound_is_respected() {
        let audio = bursts(300, &[(200, 220)]);
        let subtitle = bursts(300, &[(10, 30)]);
        let prepared = PreparedAudio::new(&audio, subtitle.len(), 40);
        let curve = prepared.correlate(&subtitle);
        assert_eq!(curve.max_lag_frames, 40);
        assert!(curve.peak_lag_frames.abs() <= 40);
        assert_eq!(curve.values.len(), 81);
    }
}
