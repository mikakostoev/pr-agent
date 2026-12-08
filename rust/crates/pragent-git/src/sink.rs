//! Publishing to a plain-text channel instead of a hosted platform.
//!
//! Everything the M1 providers print goes through [`TextSink`], never through `print!`. The CLI
//! owns stdout, a run with `--output` owns a file, and a test can capture both without a
//! terminal. The sink strips control characters and normalises line endings the way
//! `PlainDiffGitProvider._write_output` does (`plain_diff_provider.py:159-190`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use pragent_core::{PragentError, PragentError as Error, Result};

/// Strip the control characters Python removes, keeping tabs and newlines.
///
/// Python's `_OUTPUT_CONTROL_CHARS` is `[\x00-\x08\x0b-\x1f]` (everything below space except
/// tab and newline, plus a standalone carriage return once `\r\n` is normalised).
fn sanitize(content: &str) -> String {
    content
        .replace("\r\n", "\n")
        .chars()
        .filter(|character| match character {
            '\t' | '\n' => true,
            '\u{0}'..='\u{8}' | '\u{b}'..='\u{1f}' => false,
            _ => true,
        })
        .collect()
}

/// Where a provider without a hosted platform writes its output.
pub trait TextSink: Send + Sync {
    /// Write one rendered document.
    fn write(&self, content: &str) -> Result<()>;
}

/// A sink that discards everything, for a run that only fills an artifact elsewhere.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullSink;

impl TextSink for NullSink {
    fn write(&self, _content: &str) -> Result<()> {
        Ok(())
    }
}

/// A sink that collects what was written, for tests and for the CLI to print afterwards.
#[derive(Debug, Default)]
pub struct MemorySink {
    written: Mutex<Vec<String>>,
}

impl MemorySink {
    /// An empty sink.
    pub fn new() -> Self {
        Self::default()
    }

    /// Everything written so far, in order.
    pub fn written(&self) -> Vec<String> {
        self.written.lock().map(|written| written.clone()).unwrap_or_default()
    }
}

impl TextSink for MemorySink {
    fn write(&self, content: &str) -> Result<()> {
        let mut written = self
            .written
            .lock()
            .map_err(|_| Error::Diff("the memory sink was poisoned by an earlier panic".to_owned()))?;
        written.push(sanitize(content));
        Ok(())
    }
}

/// A sink that writes to stdout.
#[derive(Debug, Clone, Copy, Default)]
pub struct StdoutSink;

impl TextSink for StdoutSink {
    fn write(&self, content: &str) -> Result<()> {
        let sanitized = sanitize(content);
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        writeln!(handle, "{sanitized}").map_err(PragentError::Io)?;
        handle.flush().map_err(PragentError::Io)
    }
}

/// A sink that writes one file, flushing before it returns.
#[derive(Debug, Clone)]
pub struct FileSink {
    path: PathBuf,
}

impl FileSink {
    /// Write to `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The destination.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl TextSink for FileSink {
    fn write(&self, content: &str) -> Result<()> {
        let sanitized = sanitize(content);
        // `--output` is an explicit user request, so a write failure surfaces
        // (`plain_diff_provider.py:180-190`).
        std::fs::write(&self.path, sanitized.as_bytes()).map_err(|error| {
            PragentError::Io(std::io::Error::new(
                error.kind(),
                format!("failed to write {}: {error}", self.path.display()),
            ))
        })
    }
}

/// Write to stdout and then, when configured, to a file.
pub struct TeeSink {
    sinks: Vec<Box<dyn TextSink>>,
}

impl TeeSink {
    /// Write to every sink in order, stopping at the first failure.
    pub fn new(sinks: Vec<Box<dyn TextSink>>) -> Self {
        Self { sinks }
    }
}

impl TextSink for TeeSink {
    fn write(&self, content: &str) -> Result<()> {
        for sink in &self.sinks {
            sink.write(content)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn control_characters_are_stripped_but_tabs_and_newlines_survive() {
        assert_eq!(sanitize("a\u{1b}[31mb\tc\r\nd\u{7}"), "a[31mb\tc\nd");
    }

    #[test]
    fn files_receive_sanitized_content() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("review.md");
        FileSink::new(&path).write("## title\n\nbody\u{0}").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "## title\n\nbody");
    }

    #[test]
    fn a_tee_writes_every_sink() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("out.md");
        let memory = std::sync::Arc::new(MemorySink::new());
        let tee = TeeSink::new(vec![
            Box::new(MemorySinkRef(memory.clone())),
            Box::new(FileSink::new(&path)),
        ]);
        tee.write("body").unwrap();
        assert_eq!(memory.written(), vec!["body".to_owned()]);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "body");
    }

    struct MemorySinkRef(std::sync::Arc<MemorySink>);

    impl TextSink for MemorySinkRef {
        fn write(&self, content: &str) -> Result<()> {
            self.0.write(content)
        }
    }
}
