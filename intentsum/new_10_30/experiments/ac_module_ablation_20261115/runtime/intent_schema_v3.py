"""Factored training targets and safe inference parsing for evidence_v3.

The schema is derived only from the gold label while training.  At inference
the model emits the same fields, but downstream evaluation receives only the
``INTENT`` value.  Keeping the factorization in the target gives operation and
scope words more supervision without changing the FLAN-T5 architecture.
"""

import re


SCHEMA_VERSION = "factored_intent_v1"
_FIELD_NAMES = ("OPERATION", "SCOPE", "DETAILS", "INTENT")
_LEADING_OPERATION = re.compile(
    r"^\s*(turn\s+on|turn\s+off|look\s+up|sign\s+in|log\s+in|"
    r"check\s+out|add\s+to|[a-z]+)\b",
    re.IGNORECASE,
)
_MULTI_SCOPE = re.compile(
    r"\b(?:all|both|multiple|different|each|every|first\s+and\s+second|"
    r"first\b.*\bsecond|two|three|four|five)\b|\band\b|[,;]",
    re.IGNORECASE,
)


def _single_line(value: str) -> str:
    return " ".join(str(value).replace("\r", " ").replace("\n", " ").split())


def factor_intent(intent: str) -> dict[str, str]:
    """Create deterministic operation/scope/details fields from a label."""
    cleaned = _single_line(intent).strip()
    if not cleaned:
        raise ValueError("Intent must be non-empty")
    match = _LEADING_OPERATION.match(cleaned)
    if match:
        operation = _single_line(match.group(1)).casefold()
        details = cleaned[match.end():].strip(" :-")
    else:
        operation = "unknown"
        details = cleaned
    scope = "multiple" if _MULTI_SCOPE.search(details) else "single"
    return {
        "operation": operation,
        "scope": scope,
        "details": details or "none",
        "intent": cleaned,
    }


def format_structured_target(intent: str) -> str:
    """Render the v3 target consumed by the unchanged seq2seq loss."""
    fields = factor_intent(intent)
    return "\n".join((
        f"OPERATION={fields['operation']}",
        f"SCOPE={fields['scope']}",
        f"DETAILS={fields['details']}",
        f"INTENT={fields['intent']}",
    ))


def parse_structured_prediction(text: str) -> tuple[str, dict[str, str]]:
    """Return the natural-language intent and any generated fact fields.

    Generation occasionally places all fields on one line or omits ``INTENT``
    early in training.  The parser accepts either form and falls back to a
    reconstruction from OPERATION/DETAILS, then finally to the raw generation.
    """
    raw = _single_line(text).strip()
    if not raw:
        return "", {}
    marker = re.compile(
        r"\b(" + "|".join(_FIELD_NAMES) + r")\s*[:=]\s*",
        re.IGNORECASE,
    )
    matches = list(marker.finditer(raw))
    fields: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        value = raw[match.end():end].strip(" ;,|\t")
        if value:
            fields[match.group(1).casefold()] = value
    intent = fields.get("intent", "").strip()
    if not intent:
        operation = fields.get("operation", "").strip()
        details = fields.get("details", "").strip()
        if operation and operation != "unknown":
            intent = f"{operation} {details}".strip() if details != "none" else operation
        else:
            intent = raw
    return intent.strip(), fields
