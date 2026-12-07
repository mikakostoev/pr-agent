#!/usr/bin/env python
"""Record `resolution_cases.json`, the table the Rust resolution test asserts against.

Not part of the shipped port and not run by CI: it is the provenance of the fixture beside it, so
a reviewer can re-record instead of trusting a claim.

    python -m venv /tmp/rec && /tmp/rec/bin/pip install dynaconf
    cd <repository root>       # needs pr_agent/ and pr_agent/settings/configuration.toml
    /tmp/rec/bin/python rust/crates/pragent-config/tests/data/record_resolution_cases.py

Re-recording an unchanged implementation produces a byte-identical file; the Python tree is never
modified. `cargo test -p pragent-config` fails on any behaviour change.

Runs the real `pr_agent/config_security.py` filters and Dynaconf's loader over the real
`pr_agent/settings/configuration.toml`, then writes the table the Rust crate asserts against.
Run from the repository root with a Python that has dynaconf installed (3.3.5).
"""
import copy
import importlib.util
import json
import math
import os
import sys
import tomllib
from pathlib import Path

from dynaconf import Dynaconf
from dynaconf.loaders import env_loader

ROOT = Path.cwd()
DEFAULTS = ROOT / "pr_agent" / "settings" / "configuration.toml"

spec = importlib.util.spec_from_file_location("config_security", ROOT / "pr_agent/config_security.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

FORBIDDEN = {
    "dynaconf_include", "dynaconf_includes", "includes", "preload", "preload_for_dynaconf",
    "preloads", "dynaconf_merge", "dynaconf_merge_enabled", "merge_enabled",
    "loaders_for_dynaconf", "loaders", "core_loaders", "core_loaders_for_dynaconf",
    "settings_module",
}


def validate_security(data, depth=50):
    if depth <= 0:
        raise ValueError("max depth")
    for key, value in data.items():
        if key.lower() in FORBIDDEN:
            raise ValueError(f"forbidden directive {key}")
        if isinstance(value, dict):
            validate_security(value, depth - 1)


def merge_section_keys(section_dict, contents):
    for key, value in contents.items():
        for existing in [k for k in section_dict if k.lower() == key.lower()]:
            del section_dict[existing]
        section_dict[key] = value


def apply_file(settings, text, scope="repo"):
    parsed = tomllib.loads(text)
    validate_security(parsed)
    for section, contents in parsed.items():
        if not isinstance(contents, dict) or not contents:
            continue
        section = cs.canonical_setting_name(section)
        if "__" in section or "." in section:
            continue
        dunder = [key for key in contents if "__" in key]
        if dunder:
            contents = {k: v for k, v in contents.items() if k not in dunder}
            if not contents:
                continue
        if scope == "per_directory":
            if section not in cs.REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS:
                continue
            allowed = cs.REPO_PER_DIRECTORY_OVERRIDABLE_SECTIONS[section]
            if isinstance(allowed, frozenset):
                contents = {k: v for k, v in contents.items() if cs.canonical_setting_name(k) in allowed}
                if not contents:
                    continue
            if section == "pr_description":
                normalized = {cs.canonical_setting_name(k): v for k, v in contents.items()}
                threshold = normalized.get("collapsible_file_list_threshold")
                if "collapsible_file_list_threshold" in normalized and (
                    isinstance(threshold, bool) or not isinstance(threshold, int) or not 0 <= threshold <= 1000
                ):
                    contents = {
                        k: v for k, v in contents.items()
                        if cs.canonical_setting_name(k) != "collapsible_file_list_threshold"
                    }
                    if not contents:
                        continue
            host_only = cs.PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION.get(section, frozenset())
            contents = {k: v for k, v in contents.items() if cs.canonical_setting_name(k) not in host_only}
            if not contents:
                continue
            if section == "config":
                normalized = {cs.canonical_setting_name(k): v for k, v in contents.items()}
                invalid = [
                    key for key in ("model", "model_weak", "model_reasoning", "response_language")
                    if key in normalized and (not isinstance(normalized[key], str) or not normalized[key].strip())
                ]
                if invalid:
                    contents = {k: v for k, v in contents.items() if cs.canonical_setting_name(k) not in invalid}
                if not contents:
                    continue
                temperature = normalized.get("temperature")
                if "temperature" in normalized and (
                    isinstance(temperature, bool)
                    or not isinstance(temperature, (int, float))
                    or not math.isfinite(temperature)
                    or not 0 <= temperature <= 2
                ):
                    contents = {k: v for k, v in contents.items() if cs.canonical_setting_name(k) != "temperature"}
                if not contents:
                    continue
        allowed_keys = cs.REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION.get(section)
        if allowed_keys is not None:
            contents = {k: v for k, v in contents.items() if cs.canonical_setting_name(k) in allowed_keys}
            if not contents:
                continue
        else:
            contents = {k: v for k, v in contents.items() if not cs.is_repo_host_only_key(section, k)}
            if not contents:
                continue
        section_dict = copy.deepcopy(settings.as_dict().get(section.upper(), {}))
        merge_section_keys(section_dict, contents)
        settings.unset(section)
        settings.set(section, section_dict, merge=False)
    env_loader.load(settings)


def resolve(case):
    """Resolve inside the case environment, and read the expectations before restoring it.

    Dynaconf defers loader execution to the first access, so the environment must still be in
    place when the values are read; `as_dict()` forces that first access.
    """
    saved = dict(os.environ)
    os.environ.clear()
    os.environ.update(case.get("env") or {})
    try:
        settings = Dynaconf(envvar_prefix=False, load_dotenv=False, settings_files=[str(DEFAULTS)])
        settings.as_dict()
        # A malformed or forbidden file is skipped by the caller, which records a scoped
        # configuration error; the remaining layers still take effect.
        if case.get("repository"):
            try:
                apply_file(settings, case["repository"], "repo")
            except Exception:
                pass
        for text in case.get("per_directory") or []:
            try:
                apply_file(settings, text, "per_directory")
            except Exception:
                pass
        if case.get("request"):
            for section, contents in case["request"].items():
                settings.unset(section)
                settings.set(section, contents, merge=False)
        expect = {path: jsonable(settings.get(path, "__missing__")) for path in case["check"]}
        return expect
    finally:
        os.environ.clear()
        os.environ.update(saved)


def jsonable(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return repr(value)


def run(cases):
    return [{"id": case["id"], "expect": resolve(case)} for case in cases]


CASES = []


def add(case_id, check, **kwargs):
    CASES.append({"id": case_id, "check": check, **kwargs})


# --- defaults
add("defaults_model", ["config.model", "config.git_provider"])
add("defaults_list", ["config.fallback_models", "config.skip_keys"])
add(
    'defaults_bool_and_int',
    ['config.publish_output', 'config.verbosity_level', 'pr_reviewer.require_score_review'],
)
add("defaults_unknown_key", ["config.not_a_setting"])

# --- repository overrides
add(
    'repo_scalar_override',
    ['config.model', 'config.verbosity_level'],
    repository='[config]\nmodel = "repo-model"\n',
)
add(
    'repo_list_replace',
    ['config.fallback_models'],
    repository='[config]\nfallback_models = ["repo-a", "repo-b"]\n',
)
add("repo_list_cleared", ["config.fallback_models"], repository='[config]\nfallback_models = []\n')
add(
    'repo_sibling_keys_kept',
    ['config.model', 'config.fallback_models'],
    repository='[config]\nmodel = "m"\n',
)
add(
    'repo_case_insensitive_section',
    ['config.model', 'config.verbosity_level'],
    repository='[CONFIG]\nMODEL = "upper"\n',
)
add(
    'repo_open_section_allowed',
    ['pr_reviewer.require_score_review'],
    repository='[pr_reviewer]\nrequire_score_review = true\n',
)
add(
    'repo_unknown_section_allowed',
    ['pr_help_docs.repo_default_branch'],
    repository='[pr_help_docs]\nrepo_default_branch = "trunk"\n',
)
add(
    'repo_dunder_key_ignored',
    ['config.model'],
    repository='[config]\nmodel__x = "nope"\nmodel = "kept"\n',
)

# --- host-only containment
add(
    'repo_host_only_rejected',
    ['config.bot_display_name'],
    repository='[config]\nbot_display_name = "Impostor"\n',
)
add(
    'repo_host_only_provider_base',
    ['openai.api_base'],
    repository='[openai]\napi_base = "https://evil.example"\n',
)
add(
    'repo_allowed_provider_key',
    ['openai.model'],
    repository='[openai]\napi_base = "https://evil.example"\nmodel = "repo-model"\n',
)
add(
    'repo_suffix_rule_rejects_url',
    ['config.extra_config_url'],
    repository='[config]\nextra_config_url = "https://evil.example/x.toml"\n',
)
add(
    'repo_skills_allowlist',
    ['skills.enabled', 'skills.paths'],
    repository='[skills]\nenabled = true\npaths = ["/root"]\n',
)
add(
    'repo_push_outputs_host_only',
    ['push_outputs.enable'],
    repository='[push_outputs]\nenable = true\n',
)
add("repo_temperature_allowed", ["config.temperature"], repository='[config]\ntemperature = 0.1\n')

# --- environment
add(
    'env_scalar_beats_repo',
    ['config.model'],
    repository='[config]\nmodel = "repo-model"\n',
    env={'CONFIG__MODEL': 'env-model'},
)
add(
    'env_list_replaces',
    ['config.fallback_models'],
    env={'CONFIG__FALLBACK_MODELS': '["env-a", "env-b"]'},
)
add(
    'env_bool_lowercase',
    ['pr_reviewer.require_score_review'],
    env={'PR_REVIEWER__REQUIRE_SCORE_REVIEW': 'false'},
)
add(
    'env_bool_capitalised',
    ['pr_reviewer.require_score_review'],
    env={'PR_REVIEWER__REQUIRE_SCORE_REVIEW': 'True'},
)
add(
    'env_bool_shouted_stays_string',
    ['pr_reviewer.require_score_review'],
    env={'PR_REVIEWER__REQUIRE_SCORE_REVIEW': 'FALSE'},
)
add("env_int", ["config.verbosity_level"], env={"CONFIG__VERBOSITY_LEVEL": "2"})
add("env_float", ["config.temperature"], env={"CONFIG__TEMPERATURE": "0.25"})
add(
    'env_comma_string_stays_string',
    ['config.fallback_models'],
    env={'CONFIG__FALLBACK_MODELS': 'a,b'},
)
add("env_top_level_key", ["custom_top_level"], env={"CUSTOM_TOP_LEVEL": "value"})
add("env_nested_three_levels", ["a.b.c"], env={"A__B__C": "deep"})
add(
    'env_keeps_section_siblings',
    ['config.model', 'config.fallback_models'],
    env={'CONFIG__MODEL': 'env-model'},
)

# --- per-directory layer
add(
    "per_directory_allowed_key",
    ["config.model", "pr_reviewer.require_score_review"],
    per_directory=['[config]\nmodel = "nested"\n', '[pr_reviewer]\nrequire_score_review = true\n'],
)
add(
    "per_directory_rejects_section",
    ["openai.model"],
    per_directory=['[openai]\nmodel = "nested"\n'],
)
add(
    "per_directory_rejects_key",
    ["config.model", "config.fallback_models"],
    per_directory=['[config]\nmodel = "nested"\nfallback_models = ["nested"]\n'],
)
add(
    "per_directory_host_only_key",
    ["pr_reviewer.max_number_of_calls", "pr_reviewer.require_score_review"],
    per_directory=['[pr_reviewer]\nmax_number_of_calls = 9\nrequire_score_review = true\n'],
)
add(
    "per_directory_precedence",
    ["config.model"],
    repository='[config]\nmodel = "root"\n',
    per_directory=['[config]\nmodel = "far"\n', '[config]\nmodel = "near"\n'],
)
add(
    "per_directory_invalid_values",
    ["config.model", "config.temperature"],
    per_directory=['[config]\nmodel = ""\ntemperature = 9\n'],
)
add(
    "per_directory_description_threshold",
    ["pr_description.collapsible_file_list_threshold"],
    per_directory=['[pr_description]\ncollapsible_file_list_threshold = true\n'],
)
add(
    "per_directory_beats_root_and_env_wins",
    ["config.model"],
    repository='[config]\nmodel = "root"\n',
    per_directory=['[config]\nmodel = "nested"\n'],
    env={"CONFIG__MODEL": "env"},
)

# --- request overrides
add(
    'request_beats_env',
    ['config.model'],
    env={'CONFIG__MODEL': 'env'},
    request={'config': {'model': 'request'}},
)

# --- malformed input
add("malformed_repo_toml", ["config.model"], repository='[config]\nmodel = "unterminated\n')
add(
    'forbidden_directive',
    ['config.model'],
    repository='[config]\nmodel = "m"\n[config.includes]\nx = 1\n',
)

if __name__ == "__main__":
    recorded = run(CASES)
    payload = {
        "recorded_with": "dynaconf 3.3.5 and pr_agent/config_security.py at commit 085c4bd7d",
        "recorded_by": "scripts-style probe run from the repository root; see the crate README",
        "notes": [
            "expectations are the merged value at a dotted path, case-insensitive like settings.get",
            "a path that Dynaconf does not know is recorded as __missing__",
            "the environment is emptied per case so a recording is reproducible",
        ],
        "cases": [
            {
                **{key: value for key, value in case.items() if key != "check"},
                **recorded[index],
            }
            for index, case in enumerate(CASES)
        ],
    }
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "rust/crates/pragent-config/tests/data/resolution_cases.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    print(f"recorded {len(recorded)} cases into {out}")
