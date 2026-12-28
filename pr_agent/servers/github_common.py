"""Side-effect-free helpers shared by the GitHub app server and the Action runner.

This module must stay import-safe for any entry point: no setup_logger() call,
no settings mutation at import time. The Action runner imports from here so it
no longer pulls in pr_agent.servers.github_app, whose import switches logs to
JSON and overrides GITHUB.DEPLOYMENT_TYPE to "app".
"""

from typing import Any

from starlette_context import context

from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.config_loader import get_bot_display_name, get_settings
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.utils import apply_host_settings
from pr_agent.log import get_logger
from pr_agent.servers.utils import is_ask_command_comment


def _normalise_setting_list(value):
    return normalize_setting_list(value)


def revoke_auto_approval_on_push(payload: dict) -> None:
    """Dismiss PR-Agent's approval when a pull_request event changes the code it approved.

    That is a push, or a retarget onto another base branch. Call this before any filter that
    may skip the event: an approval must not outlive what it was given for just because the
    push came from a bot or the PR is ignored.
    """
    action = payload.get("action")
    if action == "synchronize":
        why = "new commits were pushed"
    elif action == "edited" and "base" in (payload.get("changes") or {}):
        why = "the base branch changed"
    elif action == "reopened":
        why = "the pull request was reopened"
    else:
        return
    pr_url = (payload.get("pull_request") or {}).get("url")
    # The gates are host-only, so read them after the trusted host layer and before any repository override.
    try:
        apply_host_settings()
    except Exception as e:
        get_logger().warning(f"Could not apply host settings before approval revocation: {type(e).__name__}")
    config = get_settings().config
    if not pr_url or not _as_bool_setting(
            config.get("enable_auto_approval", False), setting_name="config.enable_auto_approval"):
        return
    # A dry run writes nothing, dismissals included.
    if not _as_bool_setting(config.get("publish_output", True), default=True):
        return
    try:
        if not get_git_provider_with_context(pr_url).revoke_auto_approval(
            f"{get_bot_display_name()} withdrew its approval: {why}."
        ):
            get_logger().error(f"Could not confirm that PR-Agent's approvals were dismissed after: {why}")
    except Exception as e:
        get_logger().exception(f"Failed to dismiss PR-Agent approvals after a push, error: {e}")


def matches_review_state(review_state: Any, configured_states: Any) -> bool:
    """Return whether a review state matches one of the configured states."""
    if not isinstance(review_state, str) or not review_state.strip():
        return False
    configured_states = _normalise_setting_list(configured_states)
    if not configured_states:
        return False
    normalized_state = review_state.strip().lower()
    return any(
        isinstance(state, str) and state.strip().lower() == normalized_state
        for state in configured_states
    )


def pushed_base_branch_merge(git_provider: Any, before_sha: Any, after_sha: Any) -> bool:
    """Whether a synchronize event's push only merged the base branch into the PR, as "Update branch" does.

    The pushed head (`after`) must be a merge commit whose first parent is the previous head (`before`) and
    whose second parent is on the base branch, so the push brought no other commit. The event does not say
    this: its `pull_request.merge_commit_sha` is GitHub's test merge of the head into the base, never the head
    itself. Without both commits, or when the provider cannot tell, the push is handled as an ordinary one.
    """
    is_base_branch_merge = getattr(git_provider, "is_base_branch_merge", None)
    if not callable(is_base_branch_merge) or not all(isinstance(sha, str) and sha for sha in (before_sha, after_sha)):
        return False
    try:
        return bool(is_base_branch_merge(after_sha, before_sha))
    except Exception as e:
        get_logger().warning(f"Could not tell whether {after_sha} only merges the base branch; handling the push: {e}")
        return False


# Upper bound for one configured push-trigger marker. Markers are plain substrings,
# never patterns, and an over-long configured value is ignored rather than searched.
_MAX_IGNORED_COMMIT_MESSAGE_MARKER_CHARS = 200


def _payload_commit_messages(payload: dict) -> list[str] | None:
    """Commit messages carried by a webhook payload, when it carries any.

    Push events list their commits; pull_request synchronize events usually do not, so the
    caller falls back to the provider's commit list. An empty list proves nothing.
    """
    commits = payload.get("commits") if isinstance(payload, dict) else None
    if not isinstance(commits, list) or not commits:
        return None
    messages = []
    for commit in commits:
        message = None
        if isinstance(commit, dict):
            nested = commit.get("commit")
            message = nested.get("message") if isinstance(nested, dict) else commit.get("message")
        if not isinstance(message, str):
            return None
        messages.append(message)
    return messages


def _provider_pushed_commit_messages(git_provider: Any, before_sha: Any, after_sha: Any) -> list[str] | None:
    """Messages of the commits a synchronize push added, read from the provider's PR commits.

    The pushed range is the PR commits after `before_sha` up to and including `after_sha`.
    Unknown endpoints (a force push whose previous head is no longer in the PR, or a head the
    provider did not load) return None so the push is reviewed as an ordinary one.
    """
    get_pr_commits = getattr(git_provider, "get_pr_commits", None)
    if not callable(get_pr_commits) or not (isinstance(after_sha, str) and after_sha):
        return None
    try:
        commits = get_pr_commits()
    except Exception as e:
        get_logger().warning(f"Could not read pushed commit messages; handling the push: {e}")
        return None
    if not isinstance(commits, list) or not commits:
        return None
    shas = [commit.get("sha") if isinstance(commit, dict) else getattr(commit, "sha", None) for commit in commits]
    if after_sha not in shas:
        return None
    after_index = shas.index(after_sha)
    if isinstance(before_sha, str) and before_sha:
        if before_sha not in shas[: after_index + 1]:
            return None
        pushed = commits[shas.index(before_sha) + 1 : after_index + 1]
    else:
        pushed = commits[after_index : after_index + 1]
    if not pushed:
        return None
    messages = [
        commit.get("message") if isinstance(commit, dict) else getattr(commit, "message", None)
        for commit in pushed
    ]
    if not all(isinstance(message, str) for message in messages):
        return None
    return messages


def push_only_ignored_commit_messages(
    payload: dict, git_provider: Any, before_sha: Any, after_sha: Any, configured_markers: Any
) -> bool:
    """Whether every commit in a push carries a configured marker in its message.

    This is the loop breaker for one-shot automation: an external agent applies one round of
    review fixes in commits whose messages carry the operator's marker, and the push that lands
    them must not start another automatic review (which would mint the next round of fixes).
    A push with any unmarked commit is handled as an ordinary push. Manual commands still run.
    """
    markers = [
        marker.strip().lower()
        for marker in _normalise_setting_list(configured_markers)
        if (
            isinstance(marker, str)
            and marker.strip()
            and len(marker.strip()) <= _MAX_IGNORED_COMMIT_MESSAGE_MARKER_CHARS
        )
    ][:50]  # bound the per-push scan; more markers than this is a misconfiguration
    if not markers:
        return False
    messages = _payload_commit_messages(payload)
    if messages is None:
        messages = _provider_pushed_commit_messages(git_provider, before_sha, after_sha)
    if not messages:
        return False
    lowered = [message.lower() for message in messages]
    return all(any(marker in message for marker in markers) for message in lowered)


def _reformat_quote_ask_command(comment_body: str) -> str | None:
    """Move a /ask command buried in a quoted Golf/mobile reply to the front so it
    is dispatched, preserving the whole question text. Returns None when the
    comment is not an image-quote reply carrying a /ask."""
    if '/ask' not in comment_body or not comment_body.strip().startswith('> ![image]'):
        return None
    before, _, after = comment_body.partition('/ask')
    return '/ask' + after + ' \n' + before.strip().lstrip('>')


def handle_line_comments(body: dict, comment_body: str):
    if not comment_body:
        return ""
    comment = body["comment"]
    start_line = comment["start_line"] or comment.get("original_start_line")
    end_line = comment["line"] or comment.get("original_line")
    side = comment["side"]
    start_side = comment.get("start_side") if start_line else None
    start_line = end_line if not start_line else start_line
    # Strip only the command token, preserving /ask mentions within the question.
    parts = comment_body.strip().split(maxsplit=1)
    question = parts[1] if len(parts) > 1 else ""
    diff_hunk = comment["diff_hunk"]
    get_settings().set("ask_diff_hunk", diff_hunk)
    path = comment["path"]
    comment_id = comment["id"]
    if is_ask_command_comment(comment_body):
        # Build an argv list rather than concatenating into a shell-style
        # command string. PRAgent._handle_request() tokenises string requests
        # with single quotes treated literally, which neutralises any
        # shlex.quote() output and re-introduces the CLI-argument injection
        # vector (a quoted value containing whitespace splits into multiple
        # argv tokens). Passing a list bypasses the shlex path entirely.
        cmd = [
            "/ask_line",
            f"--line_start={start_line}",
            f"--line_end={end_line}",
            f"--side={side}",
            f"--file_name={path}",
            f"--comment_id={comment_id}",
        ]
        if start_side and start_side != side:
            cmd.insert(4, f"--start_side={start_side}")
        if question:
            cmd.append(question)
        return cmd
    return comment_body


def handle_file_question_comment(body: dict, comment_body: str) -> list[str] | None:
    """Turn /ask or /ask_question on a whole file into a question about that file's diff.

    The file and the comment's thread go into the request context, where PRQuestions reads them to
    answer in that thread. Returns None for any other comment.
    """
    comment = body["comment"]
    if (comment.get("subject_type") == "file"
            and comment_body.split(maxsplit=1)[0].lower() in ("/ask", "/ask_question")):
        parts = comment_body.strip().split(maxsplit=1)
        question = parts[1] if len(parts) > 1 else ""
        if not isinstance(comment.get("path"), str) or not comment["path"].strip():
            raise ValueError("Invalid file-level review comment metadata")
        context["file_question_path"] = comment["path"]
        context["file_question_comment_id"] = comment.get("in_reply_to_id") or comment["id"]
        context["file_question_origin_comment_id"] = comment["id"]
        context["file_question_comment_url"] = comment["html_url"]
        return ["/ask", encode_user_text_arg(question)]
    return None
