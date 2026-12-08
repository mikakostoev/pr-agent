//! The fixed text the providers publish, loaded from `pr_agent/settings/i18n/<locale>.toml`.
//!
//! The TOML files stay the single source of that text (`rust/CONVENTIONS.md`: prompts,
//! configuration and i18n are shared data, not ported code). This module keeps a translation
//! table that the loader can fill, and ships the English values
//! (`pr_agent/settings/i18n/en.toml`) as the default so a provider works without a loaded
//! catalogue and produces byte-identical English output.

use std::collections::BTreeMap;

/// The `review` messages a provider renders itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Messages {
    /// `review.updated_until_commit`.
    pub review_updated_until_commit: String,
    /// `review.persistent_link`.
    pub review_persistent_link: String,
    /// `review.persistent_updated`.
    pub review_persistent_updated: String,
}

impl Default for Messages {
    fn default() -> Self {
        Self::english()
    }
}

impl Messages {
    /// The shipped English text, byte for byte the values in `pr_agent/settings/i18n/en.toml`.
    pub fn english() -> Self {
        Self {
            review_updated_until_commit: "Review updated until commit {commit}".to_owned(),
            review_persistent_link: "Persistent review".to_owned(),
            review_persistent_updated: "{link} updated to latest commit {commit}".to_owned(),
        }
    }

    /// Override one message by its dotted i18n key, for example `review.persistent_link`.
    ///
    /// A key this crate does not render is ignored rather than rejected, so a catalogue for the
    /// whole product can be handed over without filtering.
    pub fn with_override(mut self, key: &str, value: impl Into<String>) -> Self {
        let value = value.into();
        match key {
            "review.updated_until_commit" => self.review_updated_until_commit = value,
            "review.persistent_link" => self.review_persistent_link = value,
            "review.persistent_updated" => self.review_persistent_updated = value,
            _ => {}
        }
        self
    }

    /// Build from a `[section] key = "value"` map keyed by `section.key`.
    pub fn from_map(messages: &BTreeMap<String, String>) -> Self {
        let mut catalog = Self::english();
        for (key, value) in messages {
            catalog = catalog.with_override(key, value.clone());
        }
        catalog
    }

    /// `format_persistent_update_header` (`git_provider.py:57-63`).
    pub fn persistent_update_header(&self, name: &str, commit: &str) -> String {
        let text = if name == "review" {
            fill(&self.review_updated_until_commit, &[("commit", commit)])
        } else {
            format!("{} updated until commit {commit}", capitalize(name))
        };
        format!("#### ({text})\n")
    }

    /// `format_persistent_update_notice` (`git_provider.py:66-71`).
    pub fn persistent_update_notice(&self, name: &str, comment_url: &str, commit: &str) -> String {
        if name == "review" {
            let link = format!("**[{}]({comment_url})**", self.review_persistent_link);
            fill(
                &self.review_persistent_updated,
                &[("link", link.as_str()), ("commit", commit)],
            )
        } else {
            format!("**[Persistent {name}]({comment_url})** updated to latest commit {commit}")
        }
    }
}

/// Python's `str.capitalize()`: uppercase the first character, lowercase the rest.
fn capitalize(value: &str) -> String {
    let mut characters = value.chars();
    match characters.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + &characters.as_str().to_lowercase(),
    }
}

/// Replace `{name}` placeholders in one pass, so a substituted value is never re-scanned.
fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let mut rendered = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        rendered.push_str(&rest[..open]);
        let Some(close) = rest[open..].find('}').map(|offset| open + offset) else {
            rendered.push_str(&rest[open..]);
            return rendered;
        };
        let key = &rest[open + 1..close];
        match values.iter().find(|(name, _)| *name == key) {
            Some((_, value)) => rendered.push_str(value),
            None => rendered.push_str(&rest[open..=close]),
        }
        rest = &rest[close + 1..];
    }
    rendered.push_str(rest);
    rendered
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn english_defaults_match_the_shipped_toml() {
        let messages = Messages::english();
        assert_eq!(
            messages.persistent_update_header("review", "https://github.com/o/r/commit/abc"),
            "#### (Review updated until commit https://github.com/o/r/commit/abc)\n"
        );
        assert_eq!(
            messages.persistent_update_notice("review", "https://github.com/o/r#c1", "abc"),
            "**[Persistent review](https://github.com/o/r#c1)** updated to latest commit abc"
        );
    }

    #[test]
    fn non_review_names_use_the_generic_sentence() {
        let messages = Messages::english();
        assert_eq!(
            messages.persistent_update_header("describe", "abc"),
            "#### (Describe updated until commit abc)\n"
        );
        assert_eq!(
            messages.persistent_update_notice("describe", "url", "abc"),
            "**[Persistent describe](url)** updated to latest commit abc"
        );
    }

    #[test]
    fn overrides_replace_the_english_text() {
        let messages = Messages::english()
            .with_override("review.persistent_link", "Revue persistante")
            .with_override("unknown.key", "ignored");
        assert_eq!(
            messages.persistent_update_notice("review", "u", "abc"),
            "**[Revue persistante](u)** updated to latest commit abc"
        );
    }

    #[test]
    fn placeholders_are_filled_once() {
        let messages = Messages::english().with_override("review.persistent_updated", "{link} {commit} {commit}");
        assert_eq!(
            messages.persistent_update_notice("review", "u", "abc"),
            "**[Persistent review](u)** abc abc"
        );
    }
}
