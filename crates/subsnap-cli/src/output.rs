//! Safe subtitle output writing.
//!
//! Rules enforced here:
//!
//! * Default target is `<stem>.synced.<ext>` next to the input subtitle.
//! * `--out` may never point at the input subtitle itself (that would be
//!   an accidental overwrite); `--in-place` is the explicit way to do that.
//! * `--in-place` first copies the original to `<subtitle>.bak` byte-for-byte;
//!   if the backup fails, nothing is touched.
//! * Content is written to a temp file in the target directory, flushed,
//!   and renamed over the target (atomic on Unix; on Windows the existing
//!   target is first staged aside and restored if the rename fails).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use subsnap_core::error::{Result, SubsnapError};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_temp_tag() -> String {
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{nanos}-{counter}", std::process::id())
}

/// Default output path: `<stem>.synced.<ext>` in the subtitle's directory
/// (`ep01.ass` → `ep01.synced.ass`); extensionless names get `.synced` appended.
pub fn synced_output_path(subtitle: &Path) -> PathBuf {
    let mut out = subtitle.to_path_buf();
    let stem = subtitle
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "subtitle".to_string());
    let file_name = match subtitle.extension() {
        Some(ext) => format!("{stem}.synced.{}", ext.to_string_lossy()),
        None => format!("{stem}.synced"),
    };
    out.set_file_name(file_name);
    out
}

/// Backup path for `--in-place`: `<subtitle>.bak` (appended to the full name,
/// e.g. `ep01.ass.bak`).
pub fn backup_path(subtitle: &Path) -> PathBuf {
    let mut file_name = subtitle
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_else(|| subtitle.as_os_str().to_os_string());
    file_name.push(".bak");
    let mut backup = subtitle.to_path_buf();
    backup.set_file_name(file_name);
    backup
}

/// Whether `a` and `b` denote the same file (canonical comparison when
/// possible, absolute-path comparison otherwise).
pub fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => match (std::path::absolute(a), std::path::absolute(b)) {
            (Ok(left), Ok(right)) => left == right,
            _ => a == b,
        },
    }
}

fn temp_sibling(target: &Path, tag: &str) -> PathBuf {
    let mut temp = target.to_path_buf();
    let base = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "subsnap-output".to_string());
    temp.set_file_name(format!(".{base}.tmp-{tag}"));
    temp
}

/// Writes `bytes` to `path` via a same-directory temp file + rename.
/// Missing parent directories (e.g. preserved `--recursive --out`
/// subfolders) are created first.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tag = next_temp_tag();
    let temp = temp_sibling(path, &tag);

    let write_result = (|| -> Result<()> {
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }

    #[cfg(windows)]
    {
        // Windows rename cannot overwrite an existing destination: stage
        // the current file aside, move the new one in, then delete the old.
        if path.exists() {
            let staged = temp_sibling(path, &format!("old-{tag}"));
            std::fs::rename(path, &staged)?;
            match std::fs::rename(&temp, path) {
                Ok(()) => {
                    let _ = std::fs::remove_file(&staged);
                    return Ok(());
                }
                Err(error) => {
                    let _ = std::fs::rename(&staged, path);
                    let _ = std::fs::remove_file(&temp);
                    return Err(error.into());
                }
            }
        }
    }

    match std::fs::rename(&temp, path) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = std::fs::remove_file(&temp);
            Err(error.into())
        }
    }
}

/// Writes patched subtitle `bytes` to its destination.
///
/// * `in_place = true`: backs up the original to `<subtitle>.bak` first
///   (failure aborts before touching the original), then atomically
///   replaces the subtitle itself.
/// * otherwise writes to `out`; if `out` is the subtitle file itself the
///   write is refused (accidental-overwrite protection).
pub fn write_output(subtitle: &Path, out: &Path, bytes: &[u8], in_place: bool) -> Result<PathBuf> {
    if in_place {
        let backup = backup_path(subtitle);
        std::fs::copy(subtitle, &backup).map_err(SubsnapError::from)?;
        write_atomic(subtitle, bytes)?;
        return Ok(subtitle.to_path_buf());
    }
    if same_file(out, subtitle) {
        return Err(SubsnapError::InvalidArgument {
            reason: format!(
                "--out {} points at the input subtitle itself; refusing to overwrite it \
                 (use --in-place with a .bak backup for that)",
                out.display()
            ),
        });
    }
    write_atomic(out, bytes)?;
    Ok(out.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "subsnap-output-test-{label}-{}-{}",
            std::process::id(),
            next_temp_tag()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn synced_and_backup_path_naming() {
        assert_eq!(
            synced_output_path(Path::new("series/ep01.ass")),
            Path::new("series/ep01.synced.ass")
        );
        assert_eq!(
            synced_output_path(Path::new("ep01.SRT")),
            Path::new("ep01.synced.SRT")
        );
        assert_eq!(
            synced_output_path(Path::new("noext")),
            Path::new("noext.synced")
        );
        assert_eq!(
            backup_path(Path::new("series/ep01.ass")),
            Path::new("series/ep01.ass.bak")
        );
    }

    #[test]
    fn atomic_write_creates_and_overwrites_without_leftovers() {
        let dir = unique_temp_dir("atomic");
        let target = dir.join("out.ass");
        write_atomic(&target, b"first").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        write_atomic(&target, b"second-longer-content").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"second-longer-content");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temp leftovers: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_creates_missing_parent_directories() {
        let dir = unique_temp_dir("nested");
        let target = dir.join("Season 1").join("ep01.synced.ass");
        write_atomic(&target, b"nested").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"nested");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_place_writes_backup_byte_identical() {
        let dir = unique_temp_dir("inplace");
        let subtitle = dir.join("ep01.ass");
        std::fs::write(&subtitle, b"original").unwrap();
        let written = write_output(&subtitle, &subtitle, b"patched", true).unwrap();
        assert_eq!(written, subtitle);
        assert_eq!(std::fs::read(backup_path(&subtitle)).unwrap(), b"original");
        assert_eq!(std::fs::read(&subtitle).unwrap(), b"patched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn out_pointing_at_subtitle_is_refused() {
        let dir = unique_temp_dir("refuse");
        let subtitle = dir.join("ep01.ass");
        std::fs::write(&subtitle, b"original").unwrap();
        assert!(write_output(&subtitle, &subtitle, b"x", false).is_err());
        // Also via a ./-style alias of the same file.
        let alias = dir.join("./ep01.ass");
        assert!(write_output(&subtitle, &alias, b"x", false).is_err());
        assert_eq!(std::fs::read(&subtitle).unwrap(), b"original");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
