"""Benchmark-wide, immutable caches for the original two-stage BiFact protocol."""
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
from datetime import datetime, timezone

import bifact_evaluator as backend

VERSION = "two_stage_benchmark_cache_v1"
PARSER_VERSION = "frozen_gold_multiset_quote_normalization_v1"
ROOT = Path(__file__).resolve().parents[1]


class AccountUnavailableError(RuntimeError):
    """The configured API account needs intervention; do not keep submitting."""


class CacheMiss(LookupError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name, suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def benchmark_name(value=None):
    value = value or os.environ.get("BIFACT_BENCHMARK")
    aliases = {"ac": "android_control", "androidcontrol": "android_control",
               "memgui-3k": "memgui3k", "android_in_the_zoo": "aitz"}
    if not value:
        raise ValueError("BiFact requires benchmark=... or BIFACT_BENCHMARK; uncached evaluation is disabled")
    value = aliases.get(value.lower(), value.lower())
    if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise ValueError("Invalid BiFact benchmark name")
    return value


def infer_benchmark(path):
    path = str(path).lower().replace("-", "_")
    for name in ("android_control", "memgui3k", "aitz", "androidworld"):
        if name in path or (name == "android_control" and "androidcontrol" in path):
            return name
    raise ValueError("Cannot infer benchmark; pass --benchmark or set BIFACT_BENCHMARK")


def cache_root(benchmark):
    return Path(os.environ.get("BIFACT_CACHE_DIR", ROOT / "cache" / "bifact")).expanduser().resolve() / benchmark_name(benchmark)


def profile(benchmark):
    return {"version": VERSION, "benchmark": benchmark_name(benchmark),
            "decomposition": backend.gold_fact_cache_metadata()["decomposition"],
            "request_parameters": {**backend.request_parameters(),
                "response_format": {"type": "json_object"}, "max_completion_tokens": 8192},
            "system_prompt_sha256": sha(backend.SYSTEM_PROMPT),
            "assessment_prompt_sha256": sha(backend.PROMPT_PART_2),
            "parser_version": PARSER_VERSION,
            "aggregation": "full_precision_per_trajectory_macro_mean"}


def call_judge(prompt, expect_json):
    parameters = dict(backend.request_parameters())
    if expect_json:
        parameters.update(response_format={"type": "json_object"}, max_completion_tokens=8192)
    response = backend.get_client().with_options(timeout=180, max_retries=0).chat.completions.create(
        **parameters, messages=[{"role": "system", "content": backend.SYSTEM_PROMPT},
                                {"role": "user", "content": prompt}])
    return response.model_dump(mode="json")


def response_content(response):
    choices = response.get("choices") or []
    if not choices or choices[0].get("finish_reason") not in ("stop", "content_filter"):
        raise ValueError("incomplete_response")
    message = choices[0].get("message") or {}
    if message.get("refusal"):
        raise ValueError("refused_response")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty_response")
    return content


def normalized_fact(value):
    value = re.sub(r'\\+"', '"', value)
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold().rstrip('." ')


def parse_assessment(response, facts):
    content = response_content(response).strip("`").removeprefix("json").strip()
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("not_object")
    for field in ("expert_fact_coverage", "predicted_fact_accuracy"):
        items = result.get(field)
        if not isinstance(items, list) or (field == "expert_fact_coverage" and not items):
            raise ValueError("missing_or_empty_" + field)
        for item in items:
            if (not isinstance(item, dict) or item.get("label") not in ("C", "M")
                    or not isinstance(item.get("fact"), str) or not item["fact"].strip()):
                raise ValueError("invalid_fact_or_label_" + field)
    coverage, accuracy = result["expert_fact_coverage"], result["predicted_fact_accuracy"]
    if collections.Counter(normalized_fact(x["fact"]) for x in coverage) != collections.Counter(
            normalized_fact(x) for x in facts):
        raise ValueError("gold_fact_multiset_mismatch")
    rc, pc = sum(x["label"] == "C" for x in coverage), sum(x["label"] == "C" for x in accuracy)
    # Retain the legacy evaluator's explicit zero-denominator convention. A
    # well-formed empty prediction-fact list is distinct from a missing field.
    recall, precision = rc / len(facts), pc / len(accuracy) if accuracy else 0.0
    return {"gold_facts": facts, "metrics": {"precision": precision, "recall": recall,
            "f1_score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0},
            "counts": {"precision_correct": pc, "precision_total": len(accuracy),
                       "recall_correct": rc, "recall_total": len(facts)}, "evaluation_details": result}


def safe_error(exc):
    message = str(exc)
    for value in (backend.API_KEY, backend.BASE_URL):
        if value:
            message = message.replace(value, "[REDACTED]")
    return type(exc).__name__ + ": " + message[:1500]


def strip_gold_format_lines(facts):
    """Remove only explicit list headers/preambles, without changing any fact."""
    return [line for line in facts if not (
        line.strip().lower() in {"facts:", "atomic facts:", "```", "```text"}
        or re.search(r"^(?:The (?:task|sentence).* )?Here(?:'s| is| are) (?:the )?"
                     r"(?:breakdown(?: into atomic facts)?|atomic facts|facts):\s*$", line, re.I))]


def parsed_gold_record(facts, record, source, benchmark, key, decomposition):
    cleaned = strip_gold_format_lines(facts)
    if cleaned == facts:
        return facts, source
    if not cleaned:
        raise ValueError("Gold decomposition contains only formatting")
    # Preserve the raw and legacy records. The content-based assessment key changes
    # only for these corrected lists; unaffected judgments keep the same identity.
    path = cache_root(benchmark) / "gold_format_v2" / sha(decomposition) / (key + ".json")
    parsed = {"gold_intent": record["gold_intent"], "gold_facts": cleaned,
              "decomposition": decomposition, "format_parser": "explicit_headers_v2",
              "original_cache": str(source), "original_cache_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "excluded_format_lines": [line for line in facts if line not in cleaned]}
    if path.exists():
        if json.loads(read(path)) != parsed:
            raise ValueError("Gold format correction changed unexpectedly")
    else:
        atomic_json(path, parsed)
    return cleaned, path


def gold_facts(gold, benchmark, cache_only=False):
    metadata = backend.gold_fact_cache_metadata()
    decomposition = metadata["decomposition"]
    key = hashlib.sha256(gold.encode()).hexdigest()
    path = cache_root(benchmark) / "gold" / sha(decomposition) / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        legacy = Path(metadata["directory"]) / (key + ".json")
        source = path if path.exists() else legacy if legacy.exists() else None
        if source is not None:
            record = json.loads(read(source))
            facts = record.get("gold_facts")
            if (record.get("gold_intent") != gold or record.get("decomposition") != decomposition
                    or not isinstance(facts, list) or not facts
                    or not all(isinstance(x, str) and x.strip() for x in facts)):
                raise ValueError("Invalid frozen gold cache: " + str(source))
            if source != path:
                record = {**record, "migrated_from": str(source),
                          "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
                atomic_json(path, record)
            return parsed_gold_record(facts, record, path, benchmark, key, decomposition)
        if cache_only:
            raise CacheMiss("Gold facts are not cached")
        response = call_judge(backend.PROMPT_PART_1.format(gold_intent=gold), False)
        facts = [x.strip() for x in response_content(response).splitlines() if x.strip()]
        if not facts:
            raise ValueError("Empty gold facts")
        record = {"gold_intent": gold, "gold_facts": facts, "decomposition": decomposition,
                  "response": response, "created_at_utc": now()}
        atomic_json(path, record)
        return parsed_gold_record(facts, record, path, benchmark, key, decomposition)


def evaluate(gold, pred, benchmark=None, attempts=3, cache_only=False):
    benchmark = benchmark_name(benchmark)
    if not isinstance(gold, str) or not gold.strip() or not isinstance(pred, str):
        raise ValueError("BiFact needs a nonempty gold string and a prediction string")
    facts, gold_path = gold_facts(gold, benchmark, cache_only=cache_only)
    settings = profile(benchmark)
    item = {"gold": gold, "pred": pred, "gold_facts": facts}
    key = sha(item)
    path = cache_root(benchmark) / "assessments" / sha(settings) / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = json.loads(read(path)) if path.exists() else {
            "profile": settings, "item": item, "key": key, "gold_cache": str(gold_path),
            "status": "pending", "attempts": [], "created_at_utc": now()}
        if record["profile"] != settings or record["item"] != item or record["key"] != key:
            raise ValueError("Cache identity mismatch: " + str(path))
        if record["status"] == "complete":
            accepted = record["attempts"][record["accepted_attempt"] - 1]
            result = parse_assessment(accepted["response"], facts)
            if result != record["result"]:
                raise ValueError("Cached metrics do not match response: " + str(path))
            return {**result, "cache": {"hit": True, "key": key, "path": str(path)}}
        # Recover the first saved response rejected solely by the initial overly
        # strict empty-list check. Successful records and raw responses stay
        # unchanged; this restores the original metric without another API call.
        for index, attempt in enumerate(record["attempts"]):
            if not attempt.get("error", "").endswith("missing_or_empty_predicted_fact_accuracy"):
                continue
            try:
                result = parse_assessment(attempt["response"], facts)
            except (ValueError, KeyError, TypeError):
                continue
            if result["counts"]["precision_total"] != 0:
                continue
            attempt["previous_validation_error"] = attempt.pop("error")
            attempt.update(valid=True, revalidated_at_utc=now(),
                           compatibility_fix="legacy_empty_prediction_fact_precision_zero")
            record.update(status="complete", result=result, accepted_attempt=index + 1)
            atomic_json(path, record)
            return {**result, "cache": {"hit": True, "key": key, "path": str(path)}}
        if cache_only:
            raise CacheMiss("Assessment is not complete")
        prompt = backend.PROMPT_PART_2.format(gold_intent=gold, predicted_intent=pred,
                                               expert_facts_list=json.dumps(facts, ensure_ascii=False))
        for retry in range(attempts):
            if retry:
                time.sleep(min(2 ** retry, 8))
            attempt = {"started_at_utc": now()}
            started = time.monotonic()
            try:
                response = call_judge(prompt, True)
                attempt["response"] = response
                result = parse_assessment(response, facts)
                attempt["valid"] = True
                record.update(status="complete", result=result,
                              accepted_attempt=len(record["attempts"]) + 1)
            except Exception as exc:
                attempt.update(valid=False, error=safe_error(exc))
                error_text = str(exc).lower()
                if any(code in error_text for code in (
                        "insufficient_user_quota", "insufficient_quota", "invalid_api_key")):
                    attempt["account_unavailable"] = True
            attempt["elapsed_seconds"] = time.monotonic() - started
            record["attempts"].append(attempt)
            atomic_json(path, record)
            if attempt.get("account_unavailable"):
                raise AccountUnavailableError(attempt["error"])
            if record["status"] == "complete":
                return {**result, "cache": {"hit": False, "key": key, "path": str(path)}}
        raise RuntimeError("BiFact incomplete: " + record["attempts"][-1]["error"])
