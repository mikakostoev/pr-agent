//! The repository-settings call site.
//!
//! Python's `apply_repo_settings` (`pr_agent/git_providers/utils.py:409-470`) asks the provider
//! for the `.pr_agent.toml` files it can see and merges them into the live settings object. The
//! merge rules, the layering order, the security filter and the per-directory walk are
//! `pragent-config`'s; this module is only the one place a provider hands its files over.
//!
//! [`RepoSettingsApplier`] is that seam. `pragent-config` implements it; until it does, a host
//! can pass [`NoRepoSettings`] and repository overrides are ignored, which is visible in the log
//! rather than silently mis-merged here.

use pragent_core::Result;
use pragent_core::ports::SettingsView;
use pragent_core::ports::git::{GitProvider, RepoFile};

/// Merge the provider's settings files into the request-scoped configuration.
pub trait RepoSettingsApplier: Send + Sync {
    /// Apply the files `provider` reported, in the order the provider returned them.
    ///
    /// The implementation owns the merge: list and dict values are replaced, other fields in the
    /// same section are preserved, and a repository may not supply a host-only key.
    fn apply(&self, files: &[RepoFile]) -> Result<()>;
}

/// An applier that ignores repository settings, and says so.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoRepoSettings;

impl RepoSettingsApplier for NoRepoSettings {
    fn apply(&self, files: &[RepoFile]) -> Result<()> {
        if !files.is_empty() {
            tracing::warn!(
                files = files.len(),
                "repository settings were read but no settings applier is installed; they are ignored"
            );
        }
        Ok(())
    }
}

/// Read the repository's settings files and hand them to `applier`.
///
/// Mirrors the outer shape of `apply_repo_settings`: `config.use_repo_settings_file` gates the
/// read, and a provider that reports nothing applies nothing.
pub async fn apply_repo_settings(
    provider: &dyn GitProvider,
    applier: &dyn RepoSettingsApplier,
    settings: &dyn SettingsView,
) -> Result<()> {
    if !settings.get_bool_or("config.use_repo_settings_file", true) {
        return Ok(());
    }
    let files = provider.get_repo_settings_files().await?;
    if files.is_empty() {
        return Ok(());
    }
    tracing::info!(
        provider = provider.provider_name(),
        files = files.len(),
        "applying repository settings files"
    );
    applier.apply(&files)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pragent_core::ports::git::RepoFile;

    use super::*;
    use crate::plain_diff::{NoDiffParser, PlainDiffProvider};
    use crate::settings::StaticSettings;
    use crate::sink::NullSink;

    struct Counting(Arc<AtomicUsize>);

    impl RepoSettingsApplier for Counting {
        fn apply(&self, files: &[RepoFile]) -> Result<()> {
            self.0.store(files.len(), Ordering::SeqCst);
            Ok(())
        }
    }

    fn provider(settings: StaticSettings) -> PlainDiffProvider {
        PlainDiffProvider::new(Arc::new(settings), Arc::new(NoDiffParser), Arc::new(NullSink))
    }

    #[tokio::test]
    async fn a_disabled_setting_skips_the_read() {
        let settings = StaticSettings::new()
            .with_str("plain_diff.content", "diff")
            .with_bool("config.use_repo_settings_file", false);
        let counter = Arc::new(AtomicUsize::new(0));
        apply_repo_settings(&provider(settings.clone()), &Counting(counter.clone()), &settings)
            .await
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_provider_with_no_files_applies_nothing() {
        let settings = StaticSettings::new().with_str("plain_diff.content", "diff");
        let counter = Arc::new(AtomicUsize::new(0));
        apply_repo_settings(&provider(settings.clone()), &Counting(counter.clone()), &settings)
            .await
            .unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn the_default_applier_ignores_files_without_failing() {
        let settings = StaticSettings::new().with_str("plain_diff.content", "diff");
        apply_repo_settings(&provider(settings.clone()), &NoRepoSettings, &settings)
            .await
            .unwrap();
    }
}
