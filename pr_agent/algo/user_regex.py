import re
import time

import regex

from pr_agent.log import get_logger

# Settings patterns can come from a repository's settings file and run on pull request text, so bound them.
USER_REGEX_TIMEOUT_SECONDS = 0.05
USER_REGEX_BUDGET_SECONDS = 1.0
# The timeout does not cover compilation, so bound what compiling can cost first. The length cap matches
# the ignore globs'. `regex` also unrolls counted repeats when it compiles, so the 17 characters
# (?:a{9999}){9999} would take gigabytes; the minimum counts of all `{m}`, `{m,}` and `{m,n}` repeats
# together (a conservative bound for nested ones) may not exceed USER_REGEX_MAX_REPEAT_PRODUCT.
USER_REGEX_MAX_LENGTH = 1024
USER_REGEX_MAX_REPEAT_PRODUCT = 10_000
_COUNTED_REPEAT_RE = re.compile(r"\{(\d+)(?:,(\d*))?\}")


def _outside_char_classes(pattern: str) -> str:
    """The pattern with character-class contents and escaped characters blanked out.

    Counted-repeat braces inside a class (`[{2}]`) or escaped (`\\{2}`) are literals,
    not repeats, so they must not feed the compile-cost product.
    """
    cleaned = []
    in_class = False
    escaped = False
    for char in pattern:
        if escaped:
            escaped = False
            cleaned.append(" ")
        elif char == "\\":
            escaped = True
            cleaned.append(" ")
        elif char == "[" and not in_class:
            in_class = True
            cleaned.append(" ")
        elif char == "]" and in_class:
            in_class = False
            cleaned.append(" ")
        else:
            cleaned.append(" " if in_class else char)
    return "".join(cleaned)


def compile_user_regex(pattern):
    """Compile a settings pattern for timed matching, raising re.error like re.compile does.

    A pattern over the length or repeat cap raises re.error too, so each site handles it like an invalid one.
    """
    if isinstance(pattern, str):
        if len(pattern) > USER_REGEX_MAX_LENGTH:
            raise re.error(f"pattern is {len(pattern)} characters long; the limit is {USER_REGEX_MAX_LENGTH}")
        min_repeats = 1
        max_repeats = 1
        counted_repeats = 0
        for counted in _COUNTED_REPEAT_RE.finditer(_outside_char_classes(pattern)):
            counted_repeats += 1
            minimum = int(counted.group(1))
            upper = counted.group(2)
            # A single optional repeat ({0,N}) compiles to one repeat node and stays
            # cheap, but with several repeats the upper bounds multiply into the
            # nested-unrolling cost ((?:a{0,9999}){0,9999}), so bound those by the
            # upper bound while a lone repeat keeps the historical minimum bound.
            maximum = int(upper) if upper else minimum
            min_repeats *= max(minimum, 1)
            max_repeats *= max(maximum, 1)
            if min_repeats > USER_REGEX_MAX_REPEAT_PRODUCT or (
                counted_repeats > 1 and max_repeats > USER_REGEX_MAX_REPEAT_PRODUCT
            ):
                raise re.error(f"pattern repeats more than {USER_REGEX_MAX_REPEAT_PRODUCT} times in total")
    re.compile(pattern)
    try:
        return regex.compile(pattern)
    except regex.error as e:
        raise re.error(str(e), pattern) from e


class UserRegexBudget:
    """One time budget shared by the settings-pattern matches of a single decision."""

    def __init__(self, seconds=USER_REGEX_BUDGET_SECONDS):
        self.deadline = time.monotonic() + seconds
        self._timed_out = set()

    @property
    def timed_out(self):
        return bool(self._timed_out)

    def run(self, pattern, method, string, setting):
        """Run ``pattern.<method>(string)`` with a timeout; ``finditer`` matches are returned as a list.

        A match that runs out of time counts as no match: it returns None, logs a warning, and the
        pattern is skipped for the rest of the decision so it cannot use up the budget of the others.
        """
        key = (setting, pattern.pattern)
        if key in self._timed_out:
            return None
        timeout = min(USER_REGEX_TIMEOUT_SECONDS, self.deadline - time.monotonic())
        try:
            if timeout <= 0:
                raise TimeoutError
            if method == "finditer":
                return list(pattern.finditer(string, timeout=timeout))
            return getattr(pattern, method)(string, timeout=timeout)
        except TimeoutError:
            self._timed_out.add(key)
            get_logger().warning(
                f"Pattern in '{setting}' ran out of time and was treated as not matching",
                artifact={"setting": setting, "pattern": pattern.pattern})
            return None
