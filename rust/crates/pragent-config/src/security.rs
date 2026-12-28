//! Containment for repository-provided settings, ported from `pr_agent/config_security.py`.
//!
//! A reviewed repository can commit a `.pr_agent.toml`, and a per-directory `.pr_agent.toml`
//! can be committed by any contributor. Both are untrusted input: they must not choose the
//! host's credentials, model routing, output sinks, or files the bot reads. Every boundary in
//! the Python module is reproduced here, including the section-wide allowlists, so a repository
//! override of a host-only key is *rejected with a diagnostic* instead of silently ignored.
//!
//! Names only ever appear in diagnostics. A value from a rejected key is never copied into a
//! diagnostic, a log line or an error message, because it may be a credential.

use serde_json::{Map, Value};

/// Sections where only a fixed set of keys may be set from a repository.
///
/// An empty slice means the whole section is host-only. `push_outputs` routes review data to
/// operator-controlled sinks, `prompt_fragments` carries host-rendered Jinja source, `bedrock`
/// carries guardrail settings, and `custom_labels` marks labels PR-Agent may remove — none of
/// them may be chosen by a reviewed repository.
pub const REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION: [(&str, &[&str]); 5] = [
    ("skills", &["enabled", "max_skills_tokens"]),
    ("push_outputs", &[]),
    ("prompt_fragments", &[]),
    ("bedrock", &[]),
    ("custom_labels", &[]),
];

/// Individual settings that stay host-only inside otherwise repository-configurable sections.
const REPO_HOST_ONLY_KEYS_BY_SECTION: [(&str, &[&str]); 23] = [
    ("aws", &["aws_access_key_id", "aws_region_name"]),
    ("azure_ad", &["api_base"]),
    ("azure_devops", &["pat"]),
    ("azure_devops_server", &["agent_identity"]),
    ("bitbucket", &["auth_type"]),
    ("databricks", &["api_base"]),
    (
        "gerrit",
        &["command_timeout_seconds", "webhook_password", "webhook_username"],
    ),
    ("gitea", &["skip_ssl_verification", "ssl_ca_cert"]),
    (
        "github",
        &[
            "agent_login",
            "deployment_type",
            "polling_repositories",
            "seconds_between_requests",
            "seconds_between_writes",
            "api_retries",
            "ratelimit_retries",
        ],
    ),
    ("github_app", &["override_deployment_type"]),
    ("gitlab", &["auth_type", "ssl_verify"]),
    ("huggingface", &["api_base"]),
    ("jira", &["cloud_id", "jira_api_email", "jira_site", "project_keys"]),
    ("asana", &["project_gids"]),
    ("linear", &["team_keys"]),
    ("litellm", &["extra_headers", "suppress_debug_info"]),
    ("moonshot", &["api_base"]),
    ("ollama", &["api_base"]),
    ("openai", &["api_base", "api_type", "api_version"]),
    ("openrouter", &["api_base"]),
    ("plain_diff", &["content", "json_output_path", "output_path"]),
    (
        "pr_reviewer",
        &[
            "extra_risky_shapes",
            "max_changed_lines",
            "publish_error_details",
            "require_artifact_findings",
            "sensitive_paths",
            "structural_reach_input_file",
        ],
    ),
    (
        "config",
        &[
            "bot_display_name",
            "custom_comment_footer",
            "extra_config_url",
            "description_issue_regex",
            "enable_auto_approval",
            "enable_custom_labels",
            "is_auto_command",
            "global_settings_repo",
            "use_group_settings_file",
            "http_request_timeout",
            "repo_context_max_sibling_files",
            "repo_context_sibling_namespaces",
            "repo_context_sibling_repos",
            "num_retries",
            "system_instructions",
        ],
    ),
];

/// Key suffixes that name a connection location or a credential in any section.
const CONNECTION_KEY_SUFFIXES: [&str; 7] = ["url", "base_url", "endpoint", "org", "key", "token", "secret"];

/// Suffix-keyed exceptions to [`CONNECTION_KEY_SUFFIXES`], per section.
const REPO_OVERRIDABLE_SUFFIX_KEYS_BY_SECTION: [(&str, &[&str]); 1] = [("gitea", &["web_url"])];

/// Sections whose keys may end in a connection suffix without becoming host-only.
///
/// `language_extension_map_org` is keyed by organisation name, so its suffix allowlist is the
/// whole section rather than an exception list.
const REPO_OVERRIDABLE_SUFFIX_SECTIONS: [&str; 1] = ["language_extension_map_org"];

/// Keys that repository defaults may still set but comment and CLI arguments must never override.
///
/// Ported for containment completeness; the comment-argument filter that consumes it lands with
/// the command crate.
pub const CLI_HOST_ONLY_KEYS_BY_SECTION: [(&str, &[&str]); 11] = [
    (
        "config",
        &[
            "add_user_to_requests",
            "branch_issue_regex",
            "ai_timeout",
            "enable_custom_labels",
            "fallback_models",
            "include_pr_labels",
            "num_retries",
            "output_relevant_configurations",
            "reasoning_effort",
            "repo_context_files",
            "repo_context_max_glob_matches",
            "repo_context_expand_imports",
            "skip_unchanged_diff",
            "system_instructions",
        ],
    ),
    ("github_action_config", &["fail_on_command_errors"]),
    ("ignore", &["regex"]),
    ("litellm", &["add_session_id_to_requests", "turn_off_message_logging"]),
    ("openrouter", &["reasoning_effort", "reasoning_max_tokens"]),
    ("plain_diff", &["content", "json_output_path", "output_path"]),
    ("pr_description", &["max_ai_calls"]),
    ("pr_questions", &["resolve_threads", "use_ticket_context"]),
    (
        "pr_reviewer",
        &[
            "enable_large_pr_chunking",
            "enable_risk_checks",
            "extra_risky_shapes",
            "max_changed_lines",
            "max_commits_per_review",
            "max_number_of_calls",
            "per_commit_review",
            "publish_merge_recommendation_status",
            "require_artifact_findings",
            "sensitive_paths",
            "structural_reach_input_file",
        ],
    ),
    ("pr_similar_issue", &["force_update_dataset", "max_issues_to_scan"]),
    ("pr_update_changelog", &["push_changelog_changes", "changelog_path"]),
];

/// Keys a per-directory `.pr_agent.toml` can never override, even in an open section.
///
/// A nested file lives in the working repository where any contributor can edit it, so keys
/// that write host-side state or consume unbounded resources stay root- or host-controlled.
const PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION: [(&str, &[&str]); 5] = [
    (
        "pr_reviewer",
        &[
            "enable_large_pr_chunking",
            "max_number_of_calls",
            "per_commit_review",
            "max_commits_per_review",
            "inline_key_issues",
            "enable_review_labels_security",
            "enable_review_labels_effort",
            "require_estimate_effort_to_review",
            "require_security_review",
            "require_ticket_analysis_review",
            "max_previous_findings_chars",
            "max_changed_lines",
            "sensitive_paths",
        ],
    ),
    (
        "pr_description",
        &[
            "publish_labels",
            "enable_large_pr_handling",
            "max_ai_calls",
            "async_ai_calls",
            "generate_ai_title",
            "publish_description_as_comment",
            "publish_description_as_comment_persistent",
        ],
    ),
    (
        "pr_questions",
        &["resolve_threads", "use_conversation_history", "use_ticket_context"],
    ),
    (
        "pr_code_suggestions",
        &["committable_code_suggestions", "commitable_code_suggestions"],
    ),
    (
        "pr_similar_issue",
        &[
            "force_update_dataset",
            "max_issues_to_scan",
            "vectordb",
            "skip_comments",
        ],
    ),
];

/// Sections a per-directory `.pr_agent.toml` may override at all, and the keys it may set.
///
/// A `None` allowlist opens the whole section; an empty slice would make it host-only. The
/// layer is deliberately narrower than root settings: command instructions, ignore lists and
/// model routing only, never secrets, identity or deployment-critical settings.
const REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS: [(&str, Option<&[&str]>); 11] = [
    (
        "config",
        Some(&[
            "model",
            "model_weak",
            "model_reasoning",
            "temperature",
            "response_language",
            "repo_context_from_default_branch",
        ]),
    ),
    ("ignore", Some(&["glob"])),
    ("pr_reviewer", None),
    ("pr_description", None),
    ("pr_questions", None),
    ("pr_code_suggestions", None),
    ("pr_add_docs", None),
    ("pr_update_changelog", Some(&["extra_instructions", "add_pr_link"])),
    ("pr_help", None),
    ("pr_help_docs", Some(&["exclude_root_readme", "enable_help_text"])),
    ("pr_similar_issue", None),
];

/// Directives a settings file may not contain, with the reason it is refused.
const FORBIDDEN_DIRECTIVES: [(&str, &str); 15] = [
    ("dynaconf_include", "allows including other config files dynamically"),
    ("dynaconf_includes", "allows including other config files dynamically"),
    ("includes", "allows including other config files dynamically"),
    ("preload", "allows preloading files with potential code execution"),
    (
        "preload_for_dynaconf",
        "allows preloading files with potential code execution",
    ),
    ("preloads", "allows preloading files with potential code execution"),
    ("dynaconf_merge", "allows manipulating merge behavior"),
    ("dynaconf_merge_enabled", "allows manipulating merge behavior"),
    ("merge_enabled", "allows manipulating merge behavior"),
    (
        "loaders_for_dynaconf",
        "allows overriding loaders to execute arbitrary code",
    ),
    ("loaders", "allows overriding loaders to execute arbitrary code"),
    ("core_loaders", "allows overriding core loaders"),
    ("core_loaders_for_dynaconf", "allows overriding core loaders"),
    ("settings_module", "allows loading Python modules with code execution"),
    ("envvar_prefix", "allows changing environment variable prefix"),
];

/// Maximum TOML nesting depth, matching the loader's `MAX_DEPTH`.
const MAX_DEPTH: usize = 50;

/// Settings files larger than this are skipped before they are parsed.
pub const MAX_TOML_SIZE_IN_BYTES: u64 = 100 * 1024 * 1024;

/// Which settings source is being filtered; the two scopes enforce different boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsScope {
    /// The repository's root/global `.pr_agent.toml`.
    Repository,
    /// A `.pr_agent.toml` found in a directory the pull request touches.
    PerDirectory,
}

/// Why a setting or an entire settings file was refused.
///
/// Every variant carries names only: a rejected value is never copied, because a rejected key
/// is exactly the kind of key that holds a credential.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rejection {
    /// A key that a repository may not set, in an otherwise open section.
    HostOnlyKey {
        /// Section name, canonicalised.
        section: String,
        /// Key name, canonicalised.
        key: String,
    },
    /// A key a per-directory file may not set.
    PerDirectoryHostOnlyKey {
        /// Section name, canonicalised.
        section: String,
        /// Key name, canonicalised.
        key: String,
    },
    /// A section a per-directory file may not set at all.
    PerDirectorySection {
        /// Section name, canonicalised.
        section: String,
    },
    /// A key outside a per-directory section's allowlist.
    PerDirectoryKey {
        /// Section name, canonicalised.
        section: String,
        /// Key name, canonicalised.
        key: String,
    },
    /// A key whose name contains the Dynaconf nesting separator and would re-target a section.
    DunderKey {
        /// Section name, canonicalised.
        section: String,
        /// Key name, canonicalised.
        key: String,
    },
    /// A section name that itself carries `__` or `.`, which is not a settings section.
    MalformedSectionName {
        /// Section name as written.
        section: String,
    },
    /// A value outside the range the per-directory layer accepts.
    InvalidValue {
        /// Section name, canonicalised.
        section: String,
        /// Key name, canonicalised.
        key: String,
        /// What the layer expected, for example `an integer between 0 and 1000`.
        expected: &'static str,
    },
    /// A directive that makes the loader execute or include something.
    ForbiddenDirective {
        /// Directive name.
        directive: String,
        /// Where the directive was found, dotted, names only.
        path: String,
        /// Why it is refused.
        reason: &'static str,
    },
    /// A file that is larger than [`MAX_TOML_SIZE_IN_BYTES`].
    FileTooLarge {
        /// Path as reported by the caller.
        path: String,
    },
    /// A file that does not exist. Missing settings files are a warning, never a failure.
    MissingFile {
        /// Path as reported by the caller.
        path: String,
    },
    /// A file that is not valid TOML. The message carries parser position only.
    MalformedToml {
        /// Parser message, without the offending line.
        message: String,
    },
    /// A file that exists but could not be read.
    Io {
        /// Path as reported by the caller.
        path: String,
        /// Operating-system message.
        message: String,
    },
}

impl Rejection {
    /// The section the rejection belongs to, when it belongs to one.
    #[must_use]
    pub fn section(&self) -> Option<&str> {
        match self {
            Rejection::HostOnlyKey { section, .. }
            | Rejection::PerDirectoryHostOnlyKey { section, .. }
            | Rejection::PerDirectoryKey { section, .. }
            | Rejection::DunderKey { section, .. }
            | Rejection::InvalidValue { section, .. }
            | Rejection::PerDirectorySection { section }
            | Rejection::MalformedSectionName { section } => Some(section),
            Rejection::ForbiddenDirective { .. }
            | Rejection::FileTooLarge { .. }
            | Rejection::MissingFile { .. }
            | Rejection::MalformedToml { .. }
            | Rejection::Io { .. } => None,
        }
    }

    /// Every setting name the rejection mentions, for tests and logs.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        match self {
            Rejection::HostOnlyKey { section, key }
            | Rejection::PerDirectoryHostOnlyKey { section, key }
            | Rejection::PerDirectoryKey { section, key }
            | Rejection::DunderKey { section, key }
            | Rejection::InvalidValue { section, key, .. } => {
                vec![section.clone(), key.clone()]
            }
            Rejection::PerDirectorySection { section } | Rejection::MalformedSectionName { section } => {
                vec![section.clone()]
            }
            Rejection::ForbiddenDirective { directive, path, .. } => {
                vec![directive.clone(), path.clone()]
            }
            Rejection::FileTooLarge { path } | Rejection::MissingFile { path } => vec![path.clone()],
            Rejection::Io { path, .. } => vec![path.clone()],
            Rejection::MalformedToml { .. } => Vec::new(),
        }
    }
}

impl std::fmt::Display for Rejection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Rejection::HostOnlyKey { section, key } => {
                write!(formatter, "ignoring host-only key '{key}' in section [{section}]")
            }
            Rejection::PerDirectoryHostOnlyKey { section, key } => write!(
                formatter,
                "ignoring host-only key '{key}' in section [{section}] from per-directory settings"
            ),
            Rejection::PerDirectorySection { section } => {
                write!(formatter, "ignoring section [{section}] from per-directory settings")
            }
            Rejection::PerDirectoryKey { section, key } => write!(
                formatter,
                "ignoring non-overridable key '{key}' in section [{section}] from per-directory settings"
            ),
            Rejection::DunderKey { section, key } => {
                write!(
                    formatter,
                    "ignoring key '{key}' in section [{section}]: '__' is not allowed here"
                )
            }
            Rejection::MalformedSectionName { section } => {
                write!(
                    formatter,
                    "ignoring section [{section}]: '__' and '.' are not allowed here"
                )
            }
            Rejection::InvalidValue { section, key, expected } => write!(
                formatter,
                "ignoring invalid value for '{key}' in section [{section}]: expected {expected}"
            ),
            Rejection::ForbiddenDirective {
                directive,
                path,
                reason,
            } => write!(formatter, "forbidden directive '{directive}' at {path}: {reason}"),
            Rejection::FileTooLarge { path } => {
                write!(formatter, "settings file too large, skipping: {path}")
            }
            Rejection::MissingFile { path } => write!(formatter, "settings file not found, skipping: {path}"),
            Rejection::MalformedToml { message } => {
                write!(formatter, "settings file is not valid TOML, skipping: {message}")
            }
            Rejection::Io { path, message } => {
                write!(
                    formatter,
                    "settings file could not be read, skipping: {path}: {message}"
                )
            }
        }
    }
}

/// Normalise a setting name the way Dynaconf resolves it on lookup.
///
/// Dynaconf's `canonical_setting_name` is `str(name).strip().upper().lower()`, which is a
/// trimmed lowercase name; the upper step only matters for the locale-sensitive corner case
/// that no settings file in this repository reaches.
#[must_use]
pub fn canonical_setting_name(name: &str) -> String {
    name.trim().to_lowercase()
}

fn lookup<'a>(table: &'a [(&'a str, &'a [&'a str])], section: &str) -> Option<&'a [&'a str]> {
    table.iter().find(|(name, _)| *name == section).map(|(_, keys)| *keys)
}

fn lookup_sections<'a, T>(table: &'a [(&str, T)], section: &str) -> Option<&'a T> {
    table.iter().find(|(name, _)| *name == section).map(|(_, value)| value)
}

/// Return whether a repository must not override a setting.
///
/// This is `is_repo_host_only_key`: the section-wide allowlist wins, then the per-section
/// host-only list, then the connection-suffix rule that keeps provider URLs and credentials
/// host-controlled in every section that has not opted out.
#[must_use]
pub fn is_repo_host_only_key(section: &str, key: &str) -> bool {
    let section = canonical_setting_name(section);
    let key = canonical_setting_name(key);
    if let Some(allowed) = lookup(&REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION, &section) {
        if !allowed.contains(&key.as_str()) {
            return true;
        }
    }
    if lookup(&REPO_HOST_ONLY_KEYS_BY_SECTION, &section).is_some_and(|keys| keys.contains(&key.as_str())) {
        return true;
    }
    let suffix_allowed = REPO_OVERRIDABLE_SUFFIX_SECTIONS.contains(&section.as_str())
        || lookup(&REPO_OVERRIDABLE_SUFFIX_KEYS_BY_SECTION, &section).is_some_and(|keys| keys.contains(&key.as_str()));
    !suffix_allowed && CONNECTION_KEY_SUFFIXES.iter().any(|suffix| key.ends_with(suffix))
}

/// Return whether a comment or CLI argument must not override a setting.
#[must_use]
pub fn is_cli_host_only_key(section: &str, key: &str) -> bool {
    let section = canonical_setting_name(section);
    let key = canonical_setting_name(key);
    lookup(&CLI_HOST_ONLY_KEYS_BY_SECTION, &section).is_some_and(|keys| keys.contains(&key.as_str()))
}

/// Return whether a setting must be omitted from published configuration output.
///
/// Anything whose name mentions a credential is skipped as well, so `/config` output cannot
/// echo a secret that a host-supplied value happens to sit in.
#[must_use]
pub fn should_skip_config_key(section: &str, key: &str, skip_keys: &[&str]) -> bool {
    let key_name = canonical_setting_name(key);
    if is_repo_host_only_key(section, &key_name) {
        return true;
    }
    if skip_keys
        .iter()
        .any(|skip_key| canonical_setting_name(skip_key) == key_name)
    {
        return true;
    }
    ["key", "secret", "token", "private"]
        .iter()
        .any(|part| key_name.contains(part))
}

/// Return whether a setting name alone marks the value as a credential.
///
/// Log lines use this so a settings dump can redact by key name without knowing the value.
#[must_use]
pub fn is_secret_key(key: &str) -> bool {
    let key_name = canonical_setting_name(key);
    ["key", "secret", "token", "private", "password"]
        .iter()
        .any(|part| key_name.contains(part))
}

/// Validate a parsed settings file against the loader's security rules.
///
/// Returns the first refusal: a forbidden directive is a hard skip for the whole file, because
/// `includes`/`preloads`/`loaders` change how the rest of the file is interpreted.
///
/// # Errors
///
/// Returns the `Rejection` describing the first forbidden directive.
pub fn validate_file_security(document: &toml::Value) -> std::result::Result<(), Rejection> {
    let Some(root) = document.as_table() else {
        return Ok(());
    };
    check_table(root, "", MAX_DEPTH)
}

fn check_table(table: &toml::Table, prefix: &str, depth: usize) -> std::result::Result<(), Rejection> {
    if depth == 0 {
        return Err(Rejection::ForbiddenDirective {
            directive: "depth".to_string(),
            path: prefix.to_string(),
            reason: "maximum nesting depth exceeded, possible attempt at a stack overflow",
        });
    }
    for (key, value) in table {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        let lowered = key.to_lowercase();
        if let Some((directive, reason)) = FORBIDDEN_DIRECTIVES.iter().find(|(directive, _)| *directive == lowered) {
            return Err(Rejection::ForbiddenDirective {
                directive: (*directive).to_string(),
                path,
                reason,
            });
        }
        if let Some(nested) = value.as_table() {
            check_table(nested, &path, depth - 1)?;
        }
    }
    Ok(())
}

/// A settings file whose untrusted keys have been filtered, ready to merge.
#[derive(Debug, Clone, Default)]
pub struct SanitizedFile {
    /// Sections in file order, each with its accepted keys in file order.
    pub sections: Vec<SanitizedSection>,
    /// Everything that was refused, with names only.
    pub rejections: Vec<Rejection>,
}

impl SanitizedFile {
    /// Whether any setting survived containment.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty()
    }
}

/// One section of a sanitized settings file.
#[derive(Debug, Clone)]
pub struct SanitizedSection {
    /// Canonical (lowercase) section name used for merging.
    pub name: String,
    /// Accepted keys, in the casing the file used, so a lookup is case-insensitive either way.
    pub keys: Map<String, Value>,
}

/// Filter an untrusted settings document down to what the given scope may set.
///
/// Mirrors `_apply_repo_settings_file`: section-by-section, with `__`-carrying section and key
/// names refused first, then the per-directory section and key allowlists, then the repository
/// host-only boundaries. Empty results are dropped the way Python drops them.
pub fn sanitize(document: &Value, scope: SettingsScope) -> SanitizedFile {
    let mut result = SanitizedFile::default();
    let Value::Object(root) = document else {
        result.rejections.push(Rejection::MalformedToml {
            message: "settings root is not a table".to_string(),
        });
        return result;
    };

    for (section_name, contents) in root {
        let Some(contents) = contents.as_object() else {
            result.rejections.push(Rejection::MalformedSectionName {
                section: section_name.clone(),
            });
            continue;
        };
        if contents.is_empty() {
            continue;
        }
        let section = canonical_setting_name(section_name);
        if section.contains("__") || section.contains('.') {
            result.rejections.push(Rejection::MalformedSectionName {
                section: section.clone(),
            });
            continue;
        }

        let mut keys = Map::new();
        for (key, value) in contents {
            if key.contains("__") {
                result.rejections.push(Rejection::DunderKey {
                    section: section.clone(),
                    key: canonical_setting_name(key),
                });
                continue;
            }
            keys.insert(key.clone(), value.clone());
        }
        if keys.is_empty() {
            continue;
        }

        if scope == SettingsScope::PerDirectory {
            let Some(policy) = lookup_sections(&REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS, &section) else {
                result.rejections.push(Rejection::PerDirectorySection {
                    section: section.clone(),
                });
                continue;
            };
            if let Some(allowed) = policy {
                keys = retain_keys(
                    keys,
                    &mut result.rejections,
                    Rejection::PerDirectoryKey {
                        section: section.clone(),
                        key: String::new(),
                    },
                    &mut |key| allowed.contains(&key),
                );
            }
            if section == "pr_description" {
                keys = drop_invalid(
                    keys,
                    &mut result.rejections,
                    &section,
                    "an integer between 0 and 1000",
                    &mut |key, value| {
                        key != "collapsible_file_list_threshold"
                            || value
                                .as_i64()
                                .is_some_and(|number| (0..=1000).contains(&number) && !value.is_boolean())
                    },
                );
            }
            if let Some(host_only) = lookup(&PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION, &section) {
                keys = retain_keys(
                    keys,
                    &mut result.rejections,
                    Rejection::PerDirectoryHostOnlyKey {
                        section: section.clone(),
                        key: String::new(),
                    },
                    &mut |key| !host_only.contains(&key),
                );
            }
            if section == "config" {
                keys = drop_invalid(
                    keys,
                    &mut result.rejections,
                    &section,
                    "a non-empty string",
                    &mut |key, value| {
                        !matches!(key, "model" | "model_weak" | "model_reasoning" | "response_language")
                            || value.as_str().is_some_and(|text| !text.trim().is_empty())
                    },
                );
                keys = drop_invalid(
                    keys,
                    &mut result.rejections,
                    &section,
                    "a finite number between 0 and 2",
                    &mut |key, value| {
                        key != "temperature"
                            || (value
                                .as_f64()
                                .is_some_and(|number| number.is_finite() && (0.0..=2.0).contains(&number))
                                && !value.is_boolean())
                    },
                );
            }
            if keys.is_empty() {
                continue;
            }
        }

        if let Some(allowed) = lookup(&REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION, &section) {
            keys = retain_keys(
                keys,
                &mut result.rejections,
                Rejection::HostOnlyKey {
                    section: section.clone(),
                    key: String::new(),
                },
                &mut |key| allowed.contains(&key),
            );
        } else {
            keys = retain_keys(
                keys,
                &mut result.rejections,
                Rejection::HostOnlyKey {
                    section: section.clone(),
                    key: String::new(),
                },
                &mut |key| !is_repo_host_only_key(&section, key),
            );
        }
        if keys.is_empty() {
            continue;
        }
        result.sections.push(SanitizedSection { name: section, keys });
    }
    result
}

/// Keep the keys `allowed` accepts, recording a rejection for every dropped key.
///
/// The rejection is cloned and filled with the key name, so the call sites stay declarative.
fn retain_keys(
    keys: Map<String, Value>,
    rejections: &mut Vec<Rejection>,
    template: Rejection,
    allowed: &mut dyn FnMut(&str) -> bool,
) -> Map<String, Value> {
    let mut kept = Map::new();
    for (key, value) in keys {
        let canonical = canonical_setting_name(&key);
        if allowed(&canonical) {
            kept.insert(key, value);
        } else {
            rejections.push(with_key(template.clone(), &canonical));
        }
    }
    kept
}

fn drop_invalid(
    keys: Map<String, Value>,
    rejections: &mut Vec<Rejection>,
    section: &str,
    expected: &'static str,
    valid: &mut dyn FnMut(&str, &Value) -> bool,
) -> Map<String, Value> {
    let mut kept = Map::new();
    for (name, value) in keys {
        let canonical = canonical_setting_name(&name);
        if valid(&canonical, &value) {
            kept.insert(name, value);
        } else {
            rejections.push(Rejection::InvalidValue {
                section: section.to_string(),
                key: canonical,
                expected,
            });
        }
    }
    kept
}

fn with_key(rejection: Rejection, key: &str) -> Rejection {
    match rejection {
        Rejection::HostOnlyKey { section, .. } => Rejection::HostOnlyKey {
            section,
            key: key.to_string(),
        },
        Rejection::PerDirectoryHostOnlyKey { section, .. } => Rejection::PerDirectoryHostOnlyKey {
            section,
            key: key.to_string(),
        },
        Rejection::PerDirectoryKey { section, .. } => Rejection::PerDirectoryKey {
            section,
            key: key.to_string(),
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_names_are_trimmed_lowercase() {
        assert_eq!(canonical_setting_name(" Config . Model "), "config . model");
        assert_eq!(canonical_setting_name("PR_REVIEWER"), "pr_reviewer");
    }

    #[test]
    fn host_only_keys_match_the_python_list() {
        assert!(is_repo_host_only_key("config", "bot_display_name"));
        assert!(is_repo_host_only_key("CONFIG", "SYSTEM_INSTRUCTIONS"));
        assert!(!is_repo_host_only_key("config", "model"));
        // `url`-style suffixes are host-only in every section that has not opted out.
        assert!(is_repo_host_only_key("config", "extra_config_url"));
        assert!(is_repo_host_only_key("gitlab", "web_url"));
        assert!(!is_repo_host_only_key("gitea", "web_url"));
        assert!(!is_repo_host_only_key("language_extension_map_org", "python_web_url"));
        assert!(is_repo_host_only_key("skills", "paths"));
        assert!(!is_repo_host_only_key("skills", "enabled"));
        assert!(is_repo_host_only_key("push_outputs", "webhook"));
    }

    #[test]
    fn cli_boundaries_are_separate_from_repository_ones() {
        assert!(is_cli_host_only_key("pr_description", "max_ai_calls"));
        assert!(!is_cli_host_only_key("pr_description", "use_bullet_point"));
        assert!(is_cli_host_only_key("ignore", "regex"));
        assert!(!is_repo_host_only_key("ignore", "regex"));
    }

    #[test]
    fn published_config_output_hides_credentials() {
        assert!(should_skip_config_key("openai", "key", &[]));
        assert!(should_skip_config_key("openai", "api_key", &[]));
        assert!(should_skip_config_key("config", "skip_keys", &[]));
        assert!(should_skip_config_key("config", "model", &["model"]));
        assert!(!should_skip_config_key("config", "model", &[]));
        assert!(is_secret_key("gitlab.personal_access_token"));
        assert!(!is_secret_key("model"));
    }

    #[test]
    fn forbidden_directives_are_refused_with_names_only() {
        let document =
            toml::from_str::<toml::Value>("[config]\nincludes = [\"x.toml\"]\nmodel = \"m\"\n").expect("valid toml");
        let rejection = validate_file_security(&document).expect_err("includes is forbidden");
        assert!(matches!(rejection, Rejection::ForbiddenDirective { .. }));
        assert!(!rejection.to_string().contains("m\""));
    }

    #[test]
    fn repository_sanitising_drops_host_only_keys_and_keeps_the_rest() {
        let document = serde_json::json!({
            "config": {"model": "a", "bot_display_name": "x", "num_retries": 4},
            "openai": {"key": "sk-secret", "model": "gpt"},
            "skills": {"enabled": true, "paths": "~/"},
            "malformed__section": {"a": "b"},
        });
        let sanitized = sanitize(&document, SettingsScope::Repository);
        let config = sanitized
            .sections
            .iter()
            .find(|section| section.name == "config")
            .unwrap();
        assert_eq!(config.keys.get("model"), Some(&Value::String("a".into())));
        assert!(!config.keys.contains_key("bot_display_name"));
        let openai = sanitized
            .sections
            .iter()
            .find(|section| section.name == "openai")
            .unwrap();
        assert!(!openai.keys.contains_key("key"));
        assert_eq!(openai.keys.get("model"), Some(&Value::String("gpt".into())));
        assert!(
            !sanitized
                .sections
                .iter()
                .any(|section| section.name == "malformed__section")
        );
        // No rejection may echo a value that was refused.
        for rejection in &sanitized.rejections {
            assert!(!rejection.to_string().contains("sk-secret"));
        }
    }

    #[test]
    fn per_directory_sanitising_is_narrower_than_the_root_file() {
        let document = serde_json::json!({
            "config": {"model": "a", "fallback_models": ["x"], "temperature": 0.2},
            "pr_reviewer": {
                "require_score_review": true,
                "max_number_of_calls": 3,
                "sensitive_paths": ["a"],
            },
            "pr_description": {"collapsible_file_list_threshold": 11, "publish_labels": true},
            "openai": {"model": "gpt"},
        });
        let sanitized = sanitize(&document, SettingsScope::PerDirectory);
        let names: Vec<&str> = sanitized.sections.iter().map(|section| section.name.as_str()).collect();
        assert!(!names.contains(&"openai"));
        let config = sanitized
            .sections
            .iter()
            .find(|section| section.name == "config")
            .unwrap();
        assert!(config.keys.contains_key("model"));
        assert!(config.keys.contains_key("temperature"));
        assert!(!config.keys.contains_key("fallback_models"));
        let reviewer = sanitized
            .sections
            .iter()
            .find(|section| section.name == "pr_reviewer")
            .unwrap();
        assert!(reviewer.keys.contains_key("require_score_review"));
        assert!(!reviewer.keys.contains_key("max_number_of_calls"));
        assert!(!reviewer.keys.contains_key("sensitive_paths"));
        let description = sanitized
            .sections
            .iter()
            .find(|section| section.name == "pr_description")
            .unwrap();
        assert_eq!(
            description.keys.get("collapsible_file_list_threshold"),
            Some(&Value::from(11))
        );
        assert!(!description.keys.contains_key("publish_labels"));
    }

    #[test]
    fn invalid_per_directory_values_are_rejected_by_name() {
        let document = serde_json::json!({
            "config": {"model": "", "temperature": 9},
            "pr_description": {"collapsible_file_list_threshold": true},
        });
        let sanitized = sanitize(&document, SettingsScope::PerDirectory);
        assert!(sanitized.is_empty());
        assert!(sanitized.rejections.iter().any(|rejection| matches!(
            rejection,
            Rejection::InvalidValue { key, .. } if key == "temperature"
        )));
        assert!(sanitized.rejections.iter().any(|rejection| matches!(
            rejection,
            Rejection::InvalidValue { key, .. } if key == "model"
        )));
    }

    #[test]
    fn empty_sections_are_dropped() {
        let document = serde_json::json!({"config": {}});
        assert!(sanitize(&document, SettingsScope::Repository).is_empty());
    }
}
