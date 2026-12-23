"""The `record.topics` rules: which topics a recording holds, by topic name and message type."""

from __future__ import annotations

import dataclasses
import re
from typing import Final

ALL: Final[str] = "all"
METRICS: Final[str] = "metrics"
_PRESETS: Final[tuple[str, ...]] = (ALL, METRICS)
_TOPIC_CHARACTERS: Final[re.Pattern[str]] = re.compile(r"[\w/*{},]*", re.ASCII)
_TYPE_CHARACTERS: Final[re.Pattern[str]] = re.compile(r"[\w/*{},]+", re.ASCII)
_USAGE: Final[str] = "a rule is ['^'] [topic] ['[' type ']'], rules are separated by commas and quoted as a whole, for example '^[*Image],**/jackal*/{scan,odom}'"


class TopicRuleError(ValueError):
    """A `record.topics` value that does not parse, naming the position."""

    def __init__(self, text: str, position: int, problem: str) -> None:
        super().__init__(f"{problem} at position {position + 1} of {text!r}: {_USAGE}")


@dataclasses.dataclass(frozen=True, slots=True)
class TopicRule:
    """One rule: the topics and types it matches, and whether it includes or excludes them."""

    text: str
    includes: bool
    topic: re.Pattern[str] | None
    type: re.Pattern[str] | None

    def matches(self, topic: str, type_name: str) -> bool:
        """Whether the rule matches a namespaced topic and its `pkg/Name` or `pkg/msg/Name` type."""
        if self.topic is not None and not self.topic.fullmatch(topic.strip("/")):
            return False
        return self.type is None or self.type.fullmatch(type_name.replace("/msg/", "/")) is not None


@dataclasses.dataclass(frozen=True, slots=True)
class TopicRules:
    """A parsed `record.topics` value: a preset, or rules of which the last match decides."""

    text: str
    preset: str | None
    rules: tuple[TopicRule, ...] = ()

    @classmethod
    def parse(cls, text: str) -> TopicRules:
        """Parse a rule list, an empty one meaning the `all` preset."""
        stripped = text.strip()
        if not stripped or stripped in _PRESETS:
            return cls(text=stripped, preset=stripped or ALL)
        rules = tuple(_parse_rule(text, start, end) for start, end in _split(text))
        return cls(text=stripped, preset=None, rules=rules)

    @property
    def starts_empty(self) -> bool:
        """Whether a topic no rule matches is left out."""
        return self.preset is None and self.rules[0].includes

    def deciding(self, topic: str, type_name: str) -> TopicRule | None:
        """The last rule that matches, None when none does."""
        return next((rule for rule in reversed(self.rules) if rule.matches(topic, type_name)), None)

    def matching(self, topic: str, type_name: str) -> list[TopicRule]:
        return [rule for rule in self.rules if rule.matches(topic, type_name)]

    def records(self, topic: str, type_name: str, *, default: bool) -> bool:
        """Whether a topic is recorded, default being the choice without any rules."""
        if self.preset == METRICS:
            from arena_evaluation.processing.mcap_reader import extraction_reads

            return default and extraction_reads(topic, type_name)
        rule = self.deciding(topic, type_name)
        if rule is not None:
            return rule.includes
        return default and not self.starts_empty


def _split(text: str) -> list[tuple[int, int]]:
    """The span of every rule of the list, commas inside braces not separating."""
    spans: list[tuple[int, int]] = []
    opened: list[int] = []
    start = 0
    for position, character in enumerate(text):
        if character == "{":
            opened.append(position)
        elif character == "}":
            if not opened:
                raise TopicRuleError(text, position, "'}' without its '{'")
            opened.pop()
        elif character == "," and not opened:
            spans.append((start, position))
            start = position + 1
    if opened:
        raise TopicRuleError(text, opened[-1], "'{' without its '}'")
    return [*spans, (start, len(text))]


def _parse_rule(text: str, start: int, end: int) -> TopicRule:
    raw = text[start:end]
    start += len(raw) - len(raw.lstrip())
    rule = raw.strip()
    if not rule:
        raise TopicRuleError(text, start, "an empty rule")
    if rule in _PRESETS:
        raise TopicRuleError(text, start, f"the preset {rule!r} stands alone and cannot join a rule list")
    includes = not rule.startswith("^")
    body = rule if includes else rule[1:]
    offset = start + len(rule) - len(body)
    topic, bracket, rest = body.partition("[")
    type_offset = offset + len(topic) + 1
    if not topic and not bracket:
        raise TopicRuleError(text, offset, "neither a topic nor a type")
    if bracket and not rest.endswith("]"):
        raise TopicRuleError(text, type_offset - 1, "'[' without a ']' at the end of the rule")
    type_glob = rest[:-1] if bracket else None
    _check_characters(text, offset, topic, _TOPIC_CHARACTERS, "topic")
    if type_glob is not None:
        _check_characters(text, type_offset, type_glob, _TYPE_CHARACTERS, "type")
    return TopicRule(
        text=rule,
        includes=includes,
        topic=_compile(_alternatives(topic), "**/") if topic else None,
        type=_compile([glob.replace("/msg/", "/") for glob in _alternatives(type_glob)], "*/") if type_glob is not None else None,
    )


def _check_characters(text: str, offset: int, glob: str, allowed: re.Pattern[str], what: str) -> None:
    match = allowed.match(glob)
    length = match.end() if match is not None else 0
    if length < len(glob) or (not glob and allowed is _TYPE_CHARACTERS):
        found = repr(glob[length]) if length < len(glob) else "nothing"
        raise TopicRuleError(text, offset + length, f"{found} where a {what} pattern was expected")


def _alternatives(glob: str) -> list[str]:
    """The brace-free globs a glob stands for."""
    start = glob.find("{")
    if start < 0:
        return [glob]
    depth = 0
    cuts = [start]
    for position in range(start, len(glob)):
        if glob[position] == "{":
            depth += 1
        elif glob[position] == "}":
            depth -= 1
            if depth == 0:
                cuts.append(position)
                break
        elif glob[position] == "," and depth == 1:
            cuts.append(position)
    head, tail = glob[:start], glob[cuts[-1] + 1 :]
    options = [glob[left + 1 : right] for left, right in zip(cuts, cuts[1:], strict=False)]
    return [expanded for option in options for expanded in _alternatives(f"{head}{option}{tail}")]


def _compile(globs: list[str], any_depth: str) -> re.Pattern[str]:
    """One pattern over brace-free globs, any_depth put before those without a slash."""
    return re.compile("|".join(_regex(glob.removeprefix("/") if "/" in glob else f"{any_depth}{glob}") for glob in globs))


def _regex(glob: str) -> str:
    parts = re.split(r"(\*\*/|\*\*|\*)", glob)
    wildcards = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*"}
    return "".join(wildcards.get(part, re.escape(part)) for part in parts)
