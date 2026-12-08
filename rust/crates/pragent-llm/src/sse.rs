//! Server-sent events, as both streaming providers send them.
//!
//! OpenAI-compatible endpoints send `data: {json}` lines terminated by `data: [DONE]`; Anthropic
//! sends `event: <name>` plus `data: {json}` per block. The decoder here is byte-oriented and
//! keeps partial lines between chunks, so a chunk boundary inside a line (or inside a multi-byte
//! character) cannot corrupt the stream.

/// One decoded event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    /// The `event:` field, when the stream sets one.
    pub event: Option<String>,
    /// The concatenated `data:` field.
    pub data: String,
}

/// Longest buffered line, so a provider that never sends a newline cannot exhaust memory.
pub const MAX_LINE_BYTES: usize = 8 * 1024 * 1024;

/// Incremental server-sent-events decoder.
#[derive(Debug, Default)]
pub struct SseDecoder {
    buffer: Vec<u8>,
    event: Option<String>,
    data: String,
}

impl SseDecoder {
    /// A decoder with no buffered state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one chunk and return every event it completed.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();
        while let Some(index) = self.buffer.iter().position(|byte| *byte == b'\n') {
            let mut line: Vec<u8> = self.buffer.drain(..=index).collect();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let text = String::from_utf8_lossy(&line).into_owned();
            if let Some(event) = self.line(&text) {
                events.push(event);
            }
        }
        if self.buffer.len() > MAX_LINE_BYTES {
            // Drop the oversized fragment: it cannot be a valid event and keeping it would grow
            // without bound.
            self.buffer.clear();
            self.data.clear();
            self.event = None;
        }
        events
    }

    fn line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.take_event();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        match field {
            "event" => {
                self.event = Some(value.to_string());
                None
            }
            "data" => {
                if !self.data.is_empty() {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                None
            }
            // `id` and `retry` are irrelevant to a single completion.
            _ => None,
        }
    }

    fn take_event(&mut self) -> Option<SseEvent> {
        let event = self.event.take();
        let data = std::mem::take(&mut self.data);
        if event.is_none() && data.is_empty() {
            return None;
        }
        Some(SseEvent { event, data })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn openai_style_data_lines_decode() {
        let mut decoder = SseDecoder::new();
        let events = decoder.push(b"data: {\"a\":1}\n\ndata: [DONE]\n\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "{\"a\":1}");
        assert!(events[0].event.is_none());
        assert_eq!(events[1].data, "[DONE]");
    }

    #[test]
    fn anthropic_style_named_events_decode() {
        let mut decoder = SseDecoder::new();
        let events = decoder.push(b"event: content_block_delta\ndata: {\"text\":\"hi\"}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("content_block_delta"));
        assert_eq!(events[0].data, "{\"text\":\"hi\"}");
    }

    #[test]
    fn split_chunks_across_lines_and_multibyte_characters_are_reassembled() {
        let mut decoder = SseDecoder::new();
        assert!(decoder.push(b"data: {\"text\":\"caf").is_empty());
        let bytes = "é\"}\n\n".as_bytes();
        assert!(decoder.push(&bytes[..1]).is_empty());
        let events = decoder.push(&bytes[1..]);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "{\"text\":\"café\"}");
    }

    #[test]
    fn comments_and_crlf_are_handled() {
        let mut decoder = SseDecoder::new();
        let events = decoder.push(b": ping\r\ndata: x\r\n\r\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "x");
    }

    #[test]
    fn multi_line_data_is_joined_with_newlines() {
        let mut decoder = SseDecoder::new();
        let events = decoder.push(b"data: a\ndata: b\n\n");
        assert_eq!(events[0].data, "a\nb");
    }
}
