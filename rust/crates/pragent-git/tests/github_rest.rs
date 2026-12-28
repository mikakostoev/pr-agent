//! Recorded-response tests for every GitHub call the M1 subset makes.
//!
//! Each test mounts the payloads `tests/data/` holds and asserts what the provider does with
//! them. No test reaches the network, and no fixture carries a credential: the token below is a
//! placeholder that only ever travels in a request header the mock ignores.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::time::Duration;

use pragent_core::ports::SettingsView;
use pragent_core::ports::git::{
    CommentId, CommentOptions, GitProvider, InlineComment, PersistentCommentOptions, Reaction,
};
use pragent_core::{PragentError, ProviderErrorKind};
use pragent_git::github::provider::GitHubProvider;
use pragent_git::{GitHubConfig, HttpPolicy, Messages, StaticSettings, Token};
use wiremock::matchers::{body_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "placeholder-token-not-a-credential";

fn body(name: &str) -> String {
    std::fs::read_to_string(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn settings() -> Arc<dyn SettingsView> {
    Arc::new(StaticSettings::new().with_str("github.deployment_type", "user"))
}

fn provider(server: &MockServer, attempts: u32) -> GitHubProvider {
    GitHubProvider::new(
        GitHubConfig {
            repo: "org/repo".to_owned(),
            number: 7,
            api_base_url: server.uri(),
            html_base_url: "https://github.com".to_owned(),
            html_url: "https://github.com/org/repo/pull/7".to_owned(),
            token: Token::new(TOKEN),
            policy: HttpPolicy {
                attempts,
                timeout: Duration::from_secs(5),
                base_backoff: Duration::ZERO,
                max_backoff: Duration::ZERO,
                max_retry_after: Duration::ZERO,
            },
            messages: Messages::english(),
        },
        settings(),
    )
    .unwrap()
}

fn respond(status: u16, name: &str) -> ResponseTemplate {
    ResponseTemplate::new(status)
        .insert_header("content-type", "application/json")
        .set_body_string(body(name))
}

async fn mount_pull(server: &MockServer) {
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7"))
        .respond_with(respond(200, "pull_request.json"))
        .mount(server)
        .await;
}

async fn mount_files(server: &MockServer, fixture: &str) {
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7/files"))
        .respond_with(respond(200, fixture))
        .mount(server)
        .await;
}

async fn mount_content(server: &MockServer, file: &str, git_ref: &str, fixture: &str) {
    Mock::given(method("GET"))
        .and(path(format!("/repos/org/repo/contents/{file}")))
        .and(query_param("ref", git_ref))
        .respond_with(respond(200, fixture))
        .mount(server)
        .await;
}

/// Mount everything `get_diff_files` reads for the two-file fixture pull request.
async fn mount_diff(server: &MockServer, files_fixture: &str) {
    mount_pull(server).await;
    mount_files(server, files_fixture).await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/compare/basesha...headsha"))
        .respond_with(respond(200, "compare.json"))
        .mount(server)
        .await;
    mount_content(server, "src/main.rs", "headsha", "content_main_head.json").await;
    mount_content(server, "src/main.rs", "basesha", "content_main_base.json").await;
    mount_content(server, "src/added.rs", "headsha", "content_added_head.json").await;
}

#[tokio::test]
async fn diff_files_carry_content_patch_and_line_counts() {
    let server = MockServer::start().await;
    mount_diff(&server, "pull_files.json").await;

    let files = provider(&server, 1).get_diff_files().await.unwrap();
    assert_eq!(files.len(), 2);
    let modified = files.iter().find(|file| file.filename == "src/main.rs").unwrap();
    assert_eq!(modified.head_file, "new\n");
    assert_eq!(modified.base_file, "old\n");
    assert_eq!(modified.patch, "@@ -1 +1 @@\n-old\n+new\n");
    assert_eq!(modified.num_plus_lines, 1);
    assert_eq!(modified.num_minus_lines, 1);
    assert!(!modified.content_fetch_failed);

    let added = files.iter().find(|file| file.filename == "src/added.rs").unwrap();
    // An added file must not ask for its base side.
    assert_eq!(added.base_file, "");
    assert_eq!(added.head_file, "one\ntwo\n");
}

#[tokio::test]
async fn a_truncated_file_list_is_an_incomplete_files_notice() {
    let server = MockServer::start().await;
    mount_diff(&server, "pull_files_truncated.json").await;

    let error = provider(&server, 1).get_diff_files().await.unwrap_err();
    let PragentError::IncompleteFiles(error) = error else {
        panic!("expected the incomplete-files error, got {error}");
    };
    assert!(error.notice.contains("3,000 files"), "{}", error.notice);
    assert!(error.notice.contains("stopped"));
    assert_eq!(error.notice_marker, "<!-- pr-agent:github-incomplete-files -->");
}

#[tokio::test]
async fn a_missing_pull_request_is_reported_as_not_found() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7"))
        .respond_with(respond(404, "error_not_found.json"))
        .mount(&server)
        .await;

    let error = provider(&server, 1).get_diff_files().await.unwrap_err();
    let PragentError::Provider(error) = error else {
        panic!("expected a provider error");
    };
    assert_eq!(error.kind, ProviderErrorKind::NotFound);
    assert_eq!(error.status, Some(404));
    assert!(!error.message.contains(TOKEN));
}

#[tokio::test]
async fn a_rejected_credential_is_an_auth_error() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7"))
        .respond_with(respond(401, "error_unauthorized.json"))
        .mount(&server)
        .await;

    let error = provider(&server, 1).get_diff_files().await.unwrap_err();
    let PragentError::Provider(error) = error else {
        panic!("expected a provider error");
    };
    assert_eq!(error.kind, ProviderErrorKind::Auth);
    assert_eq!(error.status, Some(401));
}

#[tokio::test]
async fn a_rate_limited_response_is_retried_then_succeeds() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7"))
        .respond_with(respond(429, "error_rate_limited.json"))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    mount_pull(&server).await;

    let provider = provider(&server, 2);
    let pull = provider.get_pr_description_full().await.unwrap();
    assert!(pull.contains("Adds a feature"));
}

#[tokio::test]
async fn a_rate_limited_403_is_not_mistaken_for_a_permission_failure() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7"))
        .respond_with(
            respond(403, "error_rate_limited.json")
                .insert_header("x-ratelimit-remaining", "0")
                .insert_header("retry-after", "1"),
        )
        .mount(&server)
        .await;

    let error = provider(&server, 1).get_diff_files().await.unwrap_err();
    let PragentError::Provider(error) = error else {
        panic!("expected a provider error");
    };
    assert_eq!(error.kind, ProviderErrorKind::RateLimited);
    assert_eq!(error.status, Some(403));
}

#[tokio::test]
async fn publishing_a_comment_returns_its_identifier_and_the_author_login() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/issues/7/comments"))
        .and(body_json(serde_json::json!({"body": "## Review\n\nbody"})))
        .respond_with(respond(201, "issue_comment_created.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    let id = provider
        .publish_comment("## Review\n\nbody", CommentOptions::permanent())
        .await
        .unwrap();
    assert_eq!(id, Some(CommentId::new("1001")));
    // Publishing records the author login, exactly as `publish_comment` does in Python.
    assert_eq!(provider.get_user_id().await.unwrap(), "pr-agent");
}

#[tokio::test]
async fn a_temporary_comment_is_removed_after_publication() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/issues/7/comments"))
        .respond_with(respond(201, "issue_comment_created.json"))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/repos/org/repo/issues/comments/1001"))
        .respond_with(ResponseTemplate::new(204))
        .expect(1)
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    provider
        .publish_comment("Preparing review...", CommentOptions::temporary())
        .await
        .unwrap();
    provider.remove_initial_comment().await.unwrap();
}

#[tokio::test]
async fn a_refused_comment_edit_reports_false() {
    let server = MockServer::start().await;
    Mock::given(method("PATCH"))
        .and(path("/repos/org/repo/issues/comments/1001"))
        .respond_with(respond(403, "error_unauthorized.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    assert!(
        !provider
            .edit_comment(&CommentId::new("1001"), "new body")
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn an_already_deleted_comment_is_not_an_error() {
    let server = MockServer::start().await;
    Mock::given(method("DELETE"))
        .and(path("/repos/org/repo/issues/comments/1001"))
        .respond_with(respond(404, "error_not_found.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    provider.remove_comment(&CommentId::new("1001")).await.unwrap();
}

#[tokio::test]
async fn a_persistent_comment_is_updated_and_announced() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/issues/7/comments"))
        .respond_with(respond(200, "issue_comments_persistent.json"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7/commits"))
        .respond_with(respond(200, "commits.json"))
        .mount(&server)
        .await;
    Mock::given(method("PATCH"))
        .and(path("/repos/org/repo/issues/comments/2002"))
        .and(body_json(serde_json::json!({
            "body": "## PR Reviewer Guide\n\n<!-- pr-agent:review:full -->\n\n#### (Review updated until commit https://github.com/org/repo/commit/headsha)\n\n\nold body"
        })))
        .respond_with(respond(200, "issue_comment_created.json"))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/issues/7/comments"))
        .respond_with(respond(201, "issue_comment_created.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    let options = PersistentCommentOptions {
        identity_marker: Some("<!-- pr-agent:review:full -->".to_owned()),
        ..PersistentCommentOptions::new("## PR Reviewer Guide", "review")
    };
    let id = provider
        .publish_persistent_comment("## PR Reviewer Guide\n\nold body", options)
        .await
        .unwrap();
    // The update notice is the comment the caller keeps track of.
    assert_eq!(id, Some(CommentId::new("1001")));
}

#[tokio::test]
async fn labels_are_listed_and_replaced() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/issues/7/labels"))
        .respond_with(respond(200, "labels.json"))
        .mount(&server)
        .await;
    Mock::given(method("PUT"))
        .and(path("/repos/org/repo/issues/7/labels"))
        .and(body_json(serde_json::json!(["docs"])))
        .respond_with(respond(200, "labels.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    assert_eq!(
        provider.get_pr_labels(false).await.unwrap(),
        vec!["enhancement".to_owned(), "needs-review".to_owned()]
    );
    assert_eq!(provider.publish_labels(&["docs".to_owned()]).await.unwrap(), Some(true));
}

#[tokio::test]
async fn a_failed_label_read_is_an_error_not_an_empty_list() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/issues/7/labels"))
        .respond_with(respond(500, "error_not_found.json"))
        .mount(&server)
        .await;

    let error = provider(&server, 1).get_pr_labels(false).await.unwrap_err();
    assert!(matches!(error, PragentError::Provider(_)));
}

#[tokio::test]
async fn languages_and_commit_messages_are_reported() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/languages"))
        .respond_with(respond(200, "languages.json"))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7/commits"))
        .respond_with(respond(200, "commits.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    let languages = provider.get_languages().await.unwrap();
    assert_eq!(languages.get("Rust"), Some(&1200.0));
    assert_eq!(provider.get_commit_messages().await.unwrap(), "1. add a feature");
}

#[tokio::test]
async fn the_repository_settings_file_is_read_at_the_base_commit() {
    let server = MockServer::start().await;
    mount_pull(&server).await;
    mount_content(&server, ".pr_agent.toml", "basesha", "repo_settings.json").await;

    let provider = provider(&server, 1);
    let files = provider.get_repo_settings_files().await.unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path, ".pr_agent.toml");
    assert_eq!(
        String::from_utf8_lossy(&files[0].content),
        "[pr_reviewer]\nrequire_score_review = true\n"
    );
}

#[tokio::test]
async fn a_missing_settings_file_is_not_an_error() {
    let server = MockServer::start().await;
    mount_pull(&server).await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/contents/.pr_agent.toml"))
        .respond_with(respond(404, "error_not_found.json"))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    assert!(provider.get_repo_settings_files().await.unwrap().is_empty());
    assert!(provider.get_repo_file(".pr_agent.toml", false).await.unwrap().is_none());
}

#[tokio::test]
async fn reactions_are_added_and_removed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/issues/comments/1001/reactions"))
        .and(body_json(serde_json::json!({"content": "eyes"})))
        .respond_with(respond(201, "reaction.json"))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/repos/org/repo/issues/comments/1001/reactions/55"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    let reaction = provider
        .add_reaction(&CommentId::new("1001"), Reaction::Eyes)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(reaction.as_str(), "55");
    assert!(
        provider
            .remove_reaction(&CommentId::new("1001"), &reaction)
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn a_review_batch_is_published_as_one_review() {
    let server = MockServer::start().await;
    mount_pull(&server).await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/pulls/7/reviews"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 9})))
        .expect(1)
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    provider
        .publish_inline_comments(&[InlineComment {
            file: "src/main.rs".into(),
            line_in_file: "1".into(),
            body: "consider this".into(),
            original_suggestion: None,
        }])
        .await
        .unwrap();
}

#[tokio::test]
async fn a_rejected_review_batch_falls_back_to_single_comments() {
    let server = MockServer::start().await;
    mount_pull(&server).await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/pulls/7/reviews"))
        .respond_with(respond(422, "error_unprocessable.json"))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/org/repo/pulls/7/comments"))
        .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({"id": 11})))
        .expect(1)
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    provider
        .publish_inline_comments(&[InlineComment {
            file: "src/main.rs".into(),
            line_in_file: "1".into(),
            body: "consider this".into(),
            original_suggestion: None,
        }])
        .await
        .unwrap();
}

#[tokio::test]
async fn description_edits_send_the_neutralized_body() {
    let server = MockServer::start().await;
    Mock::given(method("PATCH"))
        .and(path("/repos/org/repo/pulls/7"))
        .and(body_json(serde_json::json!({
            "title": "new title",
            "body": "thanks @\u{200b}octocat"
        })))
        .respond_with(respond(200, "pull_request.json"))
        .expect(1)
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    provider
        .publish_description("new title", "thanks @octocat")
        .await
        .unwrap();
}

#[tokio::test]
async fn a_graphql_rate_limit_error_is_retryable() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .respond_with(respond(200, "graphql_rate_limited.json"))
        .mount(&server)
        .await;

    let api = pragent_git::github::GitHubApi::new(
        pragent_git::ApiClient::new(
            "github",
            server.uri(),
            Token::new(TOKEN),
            HttpPolicy::no_retry(Duration::from_secs(5)),
        )
        .unwrap(),
    );
    let error = api.graphql("query { viewer { login } }", None).await.unwrap_err();
    let PragentError::Provider(error) = error else {
        panic!("expected a provider error");
    };
    assert_eq!(error.kind, ProviderErrorKind::RateLimited);
}

#[tokio::test]
async fn every_request_carries_the_credential_header() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/org/repo/pulls/7"))
        .and(header("authorization", format!("Bearer {TOKEN}")))
        .respond_with(respond(200, "pull_request.json"))
        .expect(1)
        .mount(&server)
        .await;

    let provider = provider(&server, 1);
    assert_eq!(provider.get_pr_branch().await.unwrap(), "feature");
}
