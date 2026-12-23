# subsnap — Mimari

`subsnap`, tek binary olarak çalışan, ses tabanlı (VAD) ve **kayıpsız** bir
altyazı senkronizasyon aracıdır. Bu belge değişmez mühendislik kurallarını,
crate sorumluluklarını ve faz planını sabitler. **Faz 1** itibarıyla
kayıpsız SRT/ASS/SSA altyazı motoru (parser + sınıflandırıcı + yama motoru)
gerçek implementasyon olarak hazırdır. **Faz 2** itibarıyla `ffprobe`
kanal seçimi, `ffmpeg` akışkan PCM okuyucu ve saf-Rust spektral VAD de
hazırdır. **Faz 3–4** itibarıyla FFT korelasyon hizalayıcısı (Constant /
LinearFps / PiecewiseSplit / Auto), kalibre güven skoru, tek-dosya boru
hattı ve paralel batch işleme de uçtan uca hazırdır. Projenin adı
`subsnap`tır (<https://github.com/vAhmedv/Subsnap>).

## 1. Değişmez Kurallar

### 1.1 Kayıpsız Altyazı Yaması (Byte-Span Patching)

- `.ass`, `.ssa` ve `.srt` dosyaları **asla** bir AST'den baştan
  serileştirilmez.
- Parser, dosyanın ham baytlarını (`&[u8]`) okur; UTF-8 BOM, CRLF/LF satır
  sonları, `[Script Info]`, `[V4+ Styles]`, `[Fonts]`,
  `[Aegisub Project Garbage]`, override etiketleri ve yorum satırları
  korunur.
- Her zaman damgası için `ByteSpan { start, end }` (yarı-açık `[start, end)`)
  kaydedilir. Hizalama yalnızca bu aralıkları yama (`SubtitlePatch`) olarak
  yeniden yazar; diğer her bayt birebir kopyalanır.
- ASS zaman damgası hassasiyeti centisaniyedir (`H:MM:SS.cc`); milisaniyeden
  centisaniyeye **en yakın değere yuvarlanır** (kesme, kaydırılan her
  satırda sistematik negatif kayma üretirdi). SRT `HH:MM:SS,mmm` kullanır;
  `.` ayırıcılı SRT varyantı da okunur ve yamada orijinal ayırıcı korunur.
- Encoding fail-closed'dır: UTF-8 BOM korunur ve parse BOM sonrasından
  başlar; UTF-16 LE/BE BOM veya geçersiz UTF-8 açık `SubsnapError` ile
  reddedilir, baytlar sessizce yeniden yorumlanmaz.
- Olay sınıflandırması (`EventKind`): yalnızca `Dialogue` VAD eşleşmesine
  girer. Tabela/efektler (`SignOrEffect`) VAD dışıdır ama yerel
  `SyncModel` kaymasıyla taşınır (bkz. `ParsedSubtitle::movable_events`);
  yorumlar (`Comment`) ve diğer olaylar (`Other`) asla taşınmaz.

### 1.2 Düşük RAM / Akışkan Ses Okuma

- Ses, diske geçici `.wav` olarak çıkarılmaz ve tamamı belleğe alınmaz.
- `ffmpeg`, stdout üzerinden 16 kHz mono PCM (`i16` varsayılan, `f32`
  seçenek) üretir; akış sabit boyutlu çerçevelerle (`AudioFrame`, varsayılan
  20 ms) okunur ve anlık olarak VAD aktivite vektörüne indirgenir.
- Varsayılanlar: `AudioConfig` (16 kHz, mono, 20 ms), `VadConfig`
  (eşik 0.5, min. konuşma 100 ms, min. sessizlik 300 ms, pad 50 ms).

### 1.3 Fail-Closed Çalışma

- Varsayılan modda orijinal altyazı dosyasının üzerine **yazılmaz**; yeni
  dosya üretilir. `--in-place` yalnızca açıkça istenirse kullanılır ve önce
  `<dosya>.bak` yedeği alınır.
- Güven skoru (`--min-confidence`, varsayılan 0.70) altındaysa çıktı
  yazılmaz, rapor `SkippedLowConfidence` olur.
- `--dry-run`, hiçbir dosya yazmadan ne olacağını raporlar.

### 1.4 Çıkış Kodları

| Kod | Anlam |
|-----|-------|
| `0` | Başarılı (veya `--dry-run` temiz tamamlandı). `--help`/`--version` da `0`. |
| `1` | Çalışma zamanı / IO / argüman hatası (clap parse hataları dahil; henüz uygulanmamış pipeline'ın `NotImplemented` çıkışı da buraya düşer). |
| `2` | Düşük güven skoru nedeniyle atlandı (fail-closed; çıktı yok). |

Not: `clap` varsayılanında argüman hatalarını kod `2` ile bitirir; kod `2`
burada düşük güvene ayrıldığı için `main`, `Cli::try_parse()` hatalarını
kendi eşlemesine çevirir. Çekirdekteki `SyncStatus::exit_code()` bu tabloyu
tek kaynak olarak tutar.

### 1.5 Sıfır Ağır Bağımlılık

- Python, Whisper veya ağır ML runtime'ı yok. Sistemde `ffmpeg` ve
  `ffprobe` bulunduğu varsayılır.
- Rust bağımlılıkları yalnızca: `thiserror`, `serde`, `serde_json`, `clap`,
  `tracing`, `tracing-subscriber`.

## 2. Workspace ve Crate'ler

```
Cargo.toml                  # workspace (edition 2021) + ortak bağımlılıklar
ARCHITECTURE.md             # bu belge
tests/fixtures/             # basic_crlf_bom.srt, anime_complex.ass, legacy.ssa
crates/
  subsnap-core/
    src/lib.rs              # modül haritası + re-export'lar
    src/error.rs            # SubsnapError (thiserror) + Result<T>
    src/types.rs            # TimeMs, ByteSpan, SpeechSegment, DialogueEvent,
                            # SyncModel, ConfidenceScore, AudioTrackInfo
    src/subtitle/mod.rs     # SubtitleFormat, EventKind, ParsedSubtitle,
                            # format tespiti, SubtitleParser trait
    src/subtitle/srt.rs     # kayıpsız .srt parser (SrtParser)
    src/subtitle/ass.rs     # kayıpsız .ass/.ssa parser (AssParser, dinamik Format)
    src/subtitle/classifier.rs # tabela/efekt sınıflandırıcısı
    src/subtitle/patch.rs   # SubtitlePatch + byte-span yama motoru + apply_sync_model
    src/audio/mod.rs        # AudioConfig, AudioFrame, PcmFormat,
                            # TrackSelector, AudioStream trait
    src/audio/probe.rs      # ffprobe JSON parse + akıllı kanal seçimi
    src/audio/ffmpeg.rs     # FfmpegAudioStream + PcmFrameReader
    src/vad/mod.rs          # VadConfig, VadEngine trait, VadOutput, run_vad
    src/vad/spectral.rs     # SpectralVad (512-pt FFT özellik çıkarımı)
    src/vad/segments.rs     # uyarlanabilir taban + skor + morfoloji
    src/align/mod.rs        # AlignMode, AlignResult, AlignStats, Aligner trait
    src/align/raster.rs     # diyalog aktivite rasterizasyonu
    src/align/correlation.rs # zero-mean FFT çapraz korelasyon
    src/align/confidence.rs # kalibre güven skoru bileşenleri
    src/align/engine.rs     # CorrelationAligner (Constant/LinearFps/Auto)
    src/align/split.rs      # PiecewiseSplit (DP/Viterbi + refinement)
    src/batch.rs            # saf video↔altyazı eşleştirici (pair_media_files)
    src/pipeline.rs         # tek-dosya boru hattı + video başına tek VAD
    src/report.rs           # SyncStatus, SyncReport, BatchReport (JSON)
  subsnap-cli/
    src/main.rs             # tracing + çıkış kodu eşlemesi + insan özeti
    src/cli.rs              # clap derive argümanları + validate()
    src/batch.rs            # paralel batch çalıştırıcı (thread::scope)
    src/output.rs           # güvenli/atomik çıktı yazımı (.synced/.bak)
```

Bağımlılık yönü tek yönlüdür: `subsnap-cli → subsnap-core`. Core; clap,
süreç çalıştırma veya IO bilmez — bu sayede trait'ler ve veri tipleri
birim testleriyle izole doğrulanır.

### Crate sorumlulukları

- **`subsnap-core`** — zaman ve bayt-aralığı tipleri, trait arayüzleri
  (`SubtitleParser`, `AudioStream`, `VadEngine`, `Aligner`), senkronizasyon
  modeli ve JSON rapor şeması; ayrıca Faz 1'de gerçekleyen kayıpsız
  SRT/ASS/SSA **altyazı motoru** (`subtitle::{srt, ass, classifier, patch}`:
  ham-bayt parser'lar, tabela/efekt sınıflandırıcısı, cerrahi yama motoru
  ve `apply_sync_model`), Faz 2'de gerçekleyen **ses/VAD katmanı**
  (`audio::{probe, ffmpeg}`, `vad::{spectral, segments}`: akıllı kanal
  seçimi, akışkan PCM, spektral VAD) ve Faz 3–4'te gerçekleyen **hizalama
  motoru** (`align::{raster, correlation, confidence, engine, split}`:
  FFT korelasyon, standart FPS hipotezleri, DP parçalı kayma) ile
  `batch` eşleştiricisi ve `pipeline` koordinasyonu.
- **`subsnap-cli`** — argüman ayrıştırma (`--video`, `--sub`, `--out`,
  `--dir`, `--recursive`, `--jobs`, `--in-place`, `--lang`,
  `--track-index`, `--mode`, `--min-confidence`, `--dry-run`, `--json`,
  `-v/--verbose`), loglama, çıkış kodu politikası ve paralel batch
  çalıştırıcısı. Tek dosya ve klasör (batch) modları uçtan uca çalışır.

### Çekirdek tipler (özet)

- `TimeMs(i64)` — ms cinsinden zaman; SRT/ASS biçimlendirme+parse, doyumlu
  (saturating) aritmetik.
- `ByteSpan` — orijinal dosyada yarı-açık bayt aralığı; `slice()` güvenli.
- `SpeechSegment` — VAD sonrası `[start, end)` konuşma aralığı.
- `DialogueEvent` — olay + `EventKind` + zaman damgası span'leri; metin
  yalnızca sınıflandırma/tanı içindir, asla yeniden serileştirilmez.
- `SyncModel` — `Constant{offset_ms}` | `Linear{scale, offset_ms}` |
  `Piecewise{segments}`; `apply(TimeMs) -> TimeMs` toplam/tanımlı.
- `ConfidenceScore` — `[0.0, 1.0]` arası doğrulanmış olasılık; JSON'da
  düz sayı, aralık dışı değer reddedilir.
- `AudioTrackInfo` / `TrackSelector` — `ffprobe` metaverisi ve seçim
  kuralı (index > language > default/first).

## 3. Hedef Veri Akışı (sonraki fazlar)

```
CLI ─► ffprobe: TrackSelector ─► ffmpeg(stdout, 16kHz mono PCM)
                                      │  AudioFrame'ler (akışkan)
                                      ▼
                              VadEngine ─► SpeechSegment[]
                                      │
subtitle ham baytlar ─► SubtitleParser ─► DialogueEvent[] (+ ByteSpan)   [Faz 1 ✅]
                                      │
                              Aligner ─► SyncModel + ConfidenceScore
                                      │     (+ SubtitlePatch[])
                    confidence < eşik ise fail-closed (exit 2)
                                      ▼
                              apply_patches ─► çıktı dosyası
                                      ▼
                        SyncReport (JSON, --json ise stdout)
```

## 4. Faz Planı

| Faz | Kapsam | Durum |
|-----|--------|-------|
| 0 | Workspace iskeleti, veri tipleri, trait kontratları, CLI argümanları, testler | ✅ tamam |
| 1 | SRT/ASS/SSA ham-bayt parser'ları + sınıflandırıcı + byte-span patch motoru | ✅ tamam |
| 2 | `ffprobe` probing + `ffmpeg` stdout PCM akışı (`AudioStream`) | ✅ tamam |
| 3 | VAD motoru (ağır runtime olmadan) + aktivite→segment post-processing | ✅ tamam (Faz 2 ile) |
| 4 | Parçalı (split) DP hizalama + `Auto` entegrasyonu + paralellik sınırlı batch (eşleştirici + video başına tek VAD) | ✅ tamam |
| 5 | Uçtan uca CLI pipeline (tek dosya), `--in-place`/yedek, raporlama (Faz 3), batch CLI (Faz 4 ile) | ✅ tamam |

## 5. Kalite Kapıları

Teslim öncesi şunlar sıfır uyarı/hata ile geçmelidir:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p subsnap-cli -- --help
```

## 6. Varsayımlar ve Açık Kararlar

- `ffmpeg`/`ffprobe`, `PATH` üzerinde bulunabilir kabul edilir.
- Altyazı baytları UTF-8 (BOM'lu veya BOM'suz) olmak zorundadır; UTF-16
  BOM ve geçersiz UTF-8 fail-closed reddedilir. Span'lar her durumda ham
  baytlara göre hesaplanır.
- `--track-index`, mutlak `ffprobe` stream index'idir
  (`ffmpeg -map 0:<index>`).
- Konum bağımsız değişkenler: `<video> <subtitle>` çifti ya da çoklu
  yol/dizin (batch). Kesin eşleştirme kuralları Faz 5'te netleşecek.
- VAD motoru seçimi (enerji tabanlı / hafif model) ve güven skoru formülü
  Faz 3–4'te, bu kontratları değiştirmeden kararlaştırılacak.
