//! Streaming `ffmpeg` PCM reader.
//!
//! [`FfmpegAudioStream`] owns an `ffmpeg` child process whose stdout is the
//! raw PCM pipe; [`PcmFrameReader`] is the transport-independent layer that
//! assembles arbitrarily chunked byte reads into exact frame-sized blocks.
//! Memory use is O(1) in the stream length: one reusable byte buffer plus a
//! bounded (32 KiB) stderr capture.
//!
//! Failure handling:
//!
//! * `ffmpeg` missing from `PATH` → [`SubsnapError::AudioDecode`] naming the
//!   problem (never a silent empty stream).
//! * `stderr` is drained by a background thread so a full pipe buffer can
//!   never deadlock the child; on non-zero exit the captured stderr summary
//!   is included in the error.
//! * Dropping the stream before EOF kills and reaps the child, so no
//!   orphaned `ffmpeg` processes survive early errors or cancellation.

use std::ffi::OsString;
use std::io::{self, Read};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

use super::{AudioConfig, AudioFrame, AudioStream, PcmFormat};
use crate::error::{Result, SubsnapError};
use crate::types::{AudioTrackInfo, TimeMs};

/// Maximum stderr bytes retained from `ffmpeg` (rest is drained and dropped).
pub const STDERR_CAPTURE_CAP: usize = 32 * 1024;

/// Bytes per sample for a pipe format.
fn bytes_per_sample(format: PcmFormat) -> usize {
    match format {
        PcmFormat::I16 => 2,
        PcmFormat::F32 => 4,
    }
}

/// The `-f` pipe format name for a config.
fn pipe_format_name(format: PcmFormat) -> &'static str {
    match format {
        PcmFormat::I16 => "s16le",
        PcmFormat::F32 => "f32le",
    }
}

/// Builds the `ffmpeg` argument list (without the program name) streaming
/// `audio_index` as mono PCM at the config's sample rate to stdout.
pub fn ffmpeg_command_args(path: &Path, audio_index: usize, config: &AudioConfig) -> Vec<OsString> {
    vec![
        OsString::from("-hide_banner"),
        OsString::from("-nostdin"),
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-i"),
        path.as_os_str().to_os_string(),
        OsString::from("-map"),
        OsString::from(format!("0:a:{audio_index}")),
        OsString::from("-vn"),
        OsString::from("-sn"),
        OsString::from("-dn"),
        OsString::from("-ac"),
        OsString::from("1"),
        OsString::from("-ar"),
        OsString::from(config.sample_rate_hz.to_string()),
        OsString::from("-f"),
        OsString::from(pipe_format_name(config.format)),
        OsString::from("pipe:1"),
    ]
}

/// Assembles a byte stream into fixed-size PCM [`AudioFrame`]s.
///
/// `Read` may return arbitrarily small chunks; reads are looped until a
/// full `frame_samples * bytes_per_sample` block is assembled. A final
/// partial frame with at least one complete sample is zero-padded and
/// yielded as the last frame; a trailing fragment with no complete sample
/// is a clean EOF. One reusable buffer is kept for the stream's lifetime.
pub struct PcmFrameReader<R: Read> {
    reader: R,
    config: AudioConfig,
    buffer: Vec<u8>,
    frame_index: u64,
    eof: bool,
}

impl<R: Read> PcmFrameReader<R> {
    /// Creates a reader for `config` (validated).
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::InvalidArgument`] for an invalid config.
    pub fn new(reader: R, config: AudioConfig) -> Result<Self> {
        config.validate()?;
        let frame_bytes = config.samples_per_frame() * bytes_per_sample(config.format);
        Ok(Self {
            reader,
            config,
            buffer: vec![0; frame_bytes],
            frame_index: 0,
            eof: false,
        })
    }

    /// The configuration this reader decodes to.
    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    /// Reads the next complete frame, or `Ok(None)` at clean EOF.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::AudioDecode`] on underlying read failures.
    pub fn next_frame(&mut self) -> Result<Option<AudioFrame>> {
        if self.eof {
            return Ok(None);
        }
        let mut filled = 0usize;
        while filled < self.buffer.len() {
            match self.reader.read(&mut self.buffer[filled..]) {
                Ok(0) => break,
                Ok(read) => filled += read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    return Err(SubsnapError::AudioDecode {
                        reason: format!("failed to read PCM stream: {error}"),
                    });
                }
            }
        }
        if filled < self.buffer.len() {
            self.eof = true;
        }

        let sample_bytes = bytes_per_sample(self.config.format);
        let complete_samples = filled / sample_bytes;
        if complete_samples == 0 {
            return Ok(None);
        }

        let frame_samples = self.config.samples_per_frame();
        let mut samples = Vec::with_capacity(frame_samples);
        match self.config.format {
            PcmFormat::I16 => {
                for index in 0..complete_samples {
                    let at = index * 2;
                    let raw = i16::from_le_bytes([self.buffer[at], self.buffer[at + 1]]);
                    samples.push(f32::from(raw) / 32_768.0);
                }
            }
            PcmFormat::F32 => {
                for index in 0..complete_samples {
                    let at = index * 4;
                    let raw = f32::from_le_bytes([
                        self.buffer[at],
                        self.buffer[at + 1],
                        self.buffer[at + 2],
                        self.buffer[at + 3],
                    ]);
                    samples.push(raw);
                }
            }
        }
        samples.resize(frame_samples, 0.0);

        let start_ms =
            (self.frame_index as i64).saturating_mul(i64::from(self.config.frame_duration_ms));
        self.frame_index = self.frame_index.saturating_add(1);
        Ok(Some(AudioFrame {
            start_time: TimeMs::new(start_ms),
            sample_rate_hz: self.config.sample_rate_hz,
            samples,
        }))
    }
}

/// Drains `reader` to EOF in a background thread, retaining at most
/// [`STDERR_CAPTURE_CAP`] bytes (prevents pipe-buffer deadlock).
fn spawn_stderr_drain<R: Read + Send + 'static>(mut reader: R) -> JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut captured: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => {
                    let room = STDERR_CAPTURE_CAP.saturating_sub(captured.len());
                    if room > 0 {
                        captured.extend_from_slice(&chunk[..read.min(room)]);
                    }
                }
                Err(_) => break,
            }
        }
        captured
    })
}

/// An [`AudioStream`] backed by an `ffmpeg` child process.
///
/// See the module documentation for deadlock/orphan-process handling.
pub struct FfmpegAudioStream {
    reader: PcmFrameReader<ChildStdout>,
    config: AudioConfig,
    track: AudioTrackInfo,
    child: Option<Child>,
    stderr_thread: Option<JoinHandle<Vec<u8>>>,
    finished: bool,
}

impl FfmpegAudioStream {
    /// Opens `path`'s `track` with the standard config (16 kHz mono, 20 ms frames).
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::AudioDecode`] when `ffmpeg` cannot be started.
    pub fn new(path: &Path, track: &AudioTrackInfo) -> Result<Self> {
        Self::open(path, track, &AudioConfig::standard())
    }

    /// Opens `path`'s `track` with an explicit config.
    ///
    /// The stream is selected with `-map 0:a:<track.audio_index>`.
    ///
    /// # Errors
    ///
    /// Returns [`SubsnapError::AudioDecode`] when `ffmpeg` is missing from
    /// `PATH` or cannot be spawned, and
    /// [`SubsnapError::InvalidArgument`] for an invalid config.
    pub fn open(path: &Path, track: &AudioTrackInfo, config: &AudioConfig) -> Result<Self> {
        config.validate()?;
        let args = ffmpeg_command_args(path, track.audio_index, config);
        let mut child = Command::new("ffmpeg")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    SubsnapError::AudioDecode {
                        reason: format!(
                            "ffmpeg not found in PATH ({error}); install ffmpeg to decode audio"
                        ),
                    }
                } else {
                    SubsnapError::AudioDecode {
                        reason: format!("failed to start ffmpeg for {}: {error}", path.display()),
                    }
                }
            })?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| SubsnapError::AudioDecode {
                reason: "ffmpeg stdout pipe was not available".to_string(),
            })?;
        let stderr_thread = child
            .stderr
            .take()
            .map(spawn_stderr_drain)
            .unwrap_or_else(|| std::thread::spawn(Vec::new));
        let reader = PcmFrameReader::new(stdout, config.clone())?;

        Ok(Self {
            reader,
            config: config.clone(),
            track: track.clone(),
            child: Some(child),
            stderr_thread: Some(stderr_thread),
            finished: false,
        })
    }

    /// Reaps the child after stdout EOF and surfaces a non-zero exit as an
    /// [`SubsnapError::AudioDecode`] carrying the captured stderr summary.
    fn finish(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        let status = child.wait().map_err(|error| SubsnapError::AudioDecode {
            reason: format!("failed to wait for ffmpeg: {error}"),
        })?;
        let stderr = self
            .stderr_thread
            .take()
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default();
        if !status.success() {
            let summary: String = String::from_utf8_lossy(&stderr)
                .trim()
                .chars()
                .take(2048)
                .collect();
            return Err(SubsnapError::AudioDecode {
                reason: format!("ffmpeg exited with {status}: {summary}"),
            });
        }
        Ok(())
    }
}

impl AudioStream for FfmpegAudioStream {
    fn config(&self) -> &AudioConfig {
        &self.config
    }

    fn track(&self) -> &AudioTrackInfo {
        &self.track
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>> {
        if self.finished {
            return Ok(None);
        }
        match self.reader.next_frame()? {
            Some(frame) => Ok(Some(frame)),
            None => {
                self.finish()?;
                Ok(None)
            }
        }
    }
}

impl Drop for FfmpegAudioStream {
    /// Kills and reaps the child so an early drop never orphans `ffmpeg`.
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::TimeMs;

    /// A `Read` that never returns more than `max_chunk` bytes per call.
    struct ChunkyReader {
        data: Vec<u8>,
        pos: usize,
        max_chunk: usize,
    }

    impl Read for ChunkyReader {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let amount = (self.data.len() - self.pos)
                .min(self.max_chunk)
                .min(out.len());
            out[..amount].copy_from_slice(&self.data[self.pos..self.pos + amount]);
            self.pos += amount;
            Ok(amount)
        }
    }

    /// Small config for tests: 1000 Hz × 20 ms = 20 samples (40 bytes) per frame.
    fn small_config() -> AudioConfig {
        AudioConfig {
            sample_rate_hz: 1_000,
            channels: 1,
            format: PcmFormat::I16,
            frame_duration_ms: 20,
        }
    }

    fn encode_i16(samples: &[i16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    fn chunky(data: Vec<u8>, max_chunk: usize) -> ChunkyReader {
        ChunkyReader {
            data,
            pos: 0,
            max_chunk,
        }
    }

    #[test]
    fn assembles_frames_across_tiny_reads_with_continuous_timestamps() {
        // 2.5 frames worth of samples (50 samples = 100 bytes).
        let samples: Vec<i16> = (0..50).map(|i| (i * 100) as i16).collect();
        let mut reader =
            PcmFrameReader::new(chunky(encode_i16(&samples), 7), small_config()).unwrap();

        let first = reader.next_frame().unwrap().expect("frame 0");
        assert_eq!(first.start_time, TimeMs::ZERO);
        assert_eq!(first.sample_count(), 20);
        // Values are normalized i16: sample[k] == k*100 / 32768.
        for (index, value) in first.samples.iter().enumerate() {
            let expected = (index as i16 * 100) as f32 / 32_768.0;
            assert!(
                (value - expected).abs() < 1e-7,
                "frame0[{index}] {value} != {expected}"
            );
        }

        let second = reader.next_frame().unwrap().expect("frame 1");
        assert_eq!(second.start_time, TimeMs::new(20));

        let third = reader.next_frame().unwrap().expect("padded final frame");
        assert_eq!(third.start_time, TimeMs::new(40));
        assert_eq!(third.sample_count(), 20);
        // Only 10 real samples remained; the rest is zero padding.
        assert!(third.samples[9].abs() > 0.0);
        assert_eq!(third.samples[10], 0.0);
        assert_eq!(third.samples[19], 0.0);

        assert!(reader.next_frame().unwrap().is_none());
        assert!(reader.next_frame().unwrap().is_none(), "EOF is sticky");
    }

    #[test]
    fn normalization_endpoints() {
        let samples = [0i16, 16_384, -16_384, i16::MAX, i16::MIN];
        let mut padded = samples.to_vec();
        padded.resize(20, 0);
        let mut reader =
            PcmFrameReader::new(chunky(encode_i16(&padded), 3), small_config()).unwrap();
        let frame = reader.next_frame().unwrap().unwrap();
        assert_eq!(frame.samples[0], 0.0);
        assert!((frame.samples[1] - 0.5).abs() < 1e-7);
        assert!((frame.samples[2] + 0.5).abs() < 1e-7);
        assert!((frame.samples[3] - 32_767.0 / 32_768.0).abs() < 1e-7);
        assert_eq!(frame.samples[4], -1.0);
    }

    #[test]
    fn partial_frame_padding_and_clean_eof_cases() {
        // One complete sample + one dangling byte: one padded frame, then EOF.
        let mut data = encode_i16(&[12_000]);
        data.push(0xAB);
        let mut reader = PcmFrameReader::new(chunky(data, 7), small_config()).unwrap();
        let frame = reader.next_frame().unwrap().expect("single padded frame");
        assert_eq!(frame.sample_count(), 20);
        assert!(frame.samples[0].abs() > 0.3);
        assert_eq!(frame.samples[1], 0.0);
        assert!(reader.next_frame().unwrap().is_none());

        // A lone byte (no complete sample) is a clean EOF, no frame.
        let mut reader = PcmFrameReader::new(chunky(vec![0x01], 7), small_config()).unwrap();
        assert!(reader.next_frame().unwrap().is_none());

        // Empty stream is a clean EOF.
        let mut reader = PcmFrameReader::new(chunky(Vec::new(), 7), small_config()).unwrap();
        assert!(reader.next_frame().unwrap().is_none());
    }

    #[test]
    fn invalid_config_is_rejected() {
        let bad = AudioConfig {
            sample_rate_hz: 0,
            ..small_config()
        };
        assert!(PcmFrameReader::new(chunky(Vec::new(), 7), bad).is_err());
    }

    #[test]
    fn ffmpeg_command_args_shape() {
        let args = ffmpeg_command_args(Path::new("movie.mkv"), 2, &AudioConfig::standard());
        let strings: Vec<String> = args
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(strings.contains(&"-map".to_string()));
        assert!(
            strings.contains(&"0:a:2".to_string()),
            "audio_index mapping: {strings:?}"
        );
        assert!(strings.contains(&"16000".to_string()));
        assert!(strings.contains(&"s16le".to_string()));
        assert_eq!(strings.last().map(String::as_str), Some("pipe:1"));
        assert!(strings.contains(&"-nostdin".to_string()));
    }
}
