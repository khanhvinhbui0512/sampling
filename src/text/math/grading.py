"""Grade the last complete LaTeX box in a generated answer."""

from fractions import Fraction
from functools import lru_cache
from importlib.metadata import version
import re

try:
    from math_verify import LatexExtractionConfig, parse, verify
except ImportError:
    LatexExtractionConfig = parse = verify = None


GRADER = "math_verify+hendrycks" if parse is not None else "hendrycks"
MATH_VERIFY_VERSION = version("math-verify") if parse is not None else None
_STOP = re.compile(r"Problem:|<\|eot_id\|>|<\|endoftext\|>")
_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_ATOM = r"(\{[^{}]+\}|[A-Za-z0-9])"


def answer_text(text):
    return _STOP.split(text, maxsplit=1)[0]


def answer_fields(text):
    body = answer_text(text)
    return dict(answer=last_boxed(body), stopped=body != text)


def escaped(text, index):
    start = index
    while index and text[index - 1] == "\\":
        index -= 1
    return (start - index) % 2 == 1


def boxed_span(text):
    """Return the command start, contents and exclusive end, or None."""
    for match in reversed(list(_BOX.finditer(text))):
        if escaped(text, match.start()):
            continue
        depth = 1
        for end in range(match.end(), len(text)):
            char = text[end]
            if char in "{}" and not escaped(text, end):
                depth += 1 if char == "{" else -1
                if depth == 0:
                    return match.start(), text[match.end():end], end + 1
    return None


def last_boxed(text):
    span = boxed_span(text)
    return span[1].strip() if span else None


def braced(match):
    return "".join(part if part.startswith("{") else "{" + part + "}" for part in match.groups())


def normalize(value):
    value = value.strip().strip("$").strip()
    value = (value.replace("−", "-").replace(r"\left", "").replace(r"\right", "")
             .replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac")
             .replace(r"\!", "").replace(r"\,", "").replace(r"\;", "")
             .replace(r"\:", "").replace(r"\ ", "").replace(r"\\", "\\"))
    value = re.sub(r"^(?:\\text\s*\{\s*\(\s*([A-Z])\s*\)\s*\}|\(\s*([A-Z])\s*\))$",
                   lambda match: match[1] or match[2], value)
    value = re.sub(r"\\text\s*\{\s*\\?\s*(?:units?|degrees?|(?:mm|cm|km|m|kg|g|ft|in|mi|s)(?:\^?\{?[23]\}?)?)\s*\}(?:\s*\^\s*(?:[23]|\{[23]\}))?\s*$",
                   "", value, flags=re.IGNORECASE)
    value = re.sub(r"(?:\^\{\\circ\}|\^\\circ|°)$", "", value.strip())
    value = value.replace(r"\$", "").replace(r"\%", "%")
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"\\sqrt([A-Za-z0-9])", r"\\sqrt{\1}", value)
    value = re.sub(r"\\frac" + _ATOM + _ATOM, lambda match: r"\frac" + braced(match), value)
    # A short variable assignment is a conventional wrapper for a numeric answer.
    value = re.sub(r"^[A-Za-z]=(?=[+\-0-9.]|\\(?:frac|sqrt))([^=]+)$", r"\1", value)
    value = re.sub(r"(?<=\d),(?=\d{3}(?:,|\.\d*$|$))", "", value)
    value = re.sub(r"(?<![\w.])\.(?=\d)", "0.", value)
    return value


def rational(value):
    try:
        if value.endswith("%"):
            number = rational(value[:-1])
            return number / 100 if number is not None else None
        if re.fullmatch(_NUMBER, value):
            return Fraction(value)
        match = re.fullmatch(r"(" + _NUMBER + r")/(" + _NUMBER + r")", value)
        if match:
            return Fraction(match[1]) / Fraction(match[2])
        match = re.fullmatch(r"([+-]?)\\frac\{(" + _NUMBER + r")\}\{(" + _NUMBER + r")\}", value)
        if match:
            return (-1 if match[1] == "-" else 1) * Fraction(match[2]) / Fraction(match[3])
    except (ValueError, ZeroDivisionError):
        pass
    return None


@lru_cache(maxsize=16384)
def equivalent(reference, answer):
    if not reference or not answer:
        return False
    gold, pred = normalize(reference), normalize(answer)
    if not gold or not pred:
        return False
    g, p = rational(gold), rational(pred)
    if g is not None and p is not None:
        return g == p
    if gold == pred:
        return True
    if parse is not None:
        try:
            settings = dict(extraction_config=(LatexExtractionConfig(),),
                            fallback_mode="no_fallback", extraction_mode="first_match")
            gold_expression, pred_expression = (
                parse(r"$\boxed{" + value + "}$", **settings) for value in (reference, answer)
            )
            return bool(gold_expression and pred_expression and verify(gold_expression, pred_expression))
        except Exception:
            # Optional symbolic parsing can fail for valid but unsupported LaTeX.
            return False
    return False


def correct(text, reference):
    return equivalent(reference, answer_fields(text)["answer"])


def reasoning_key(text):
    text = answer_text(text)
    span = boxed_span(text)
    body = text[:span[0]] if span else text
    return " ".join(body.casefold().split())
