"""Run the optional DeepSeek real-LLM validator pilot on DeCivClaim samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "processed" / "llm_validator_sample100.csv"
DEFAULT_OUTPUT = ROOT / "results" / "experiments" / "llm_validator_pilot_deepseek.csv"
DEFAULT_SUMMARY = ROOT / "results" / "experiments" / "llm_validator_pilot_deepseek_summary.json"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
ALLOWED_DECISIONS = {"accept", "reject", "defer", "revise"}
PROMPT_VARIANTS = {"baseline", "revise_guided", "revise_fewshot"}

PRICE_RMB_PER_MILLION = {
    "deepseek-v4-flash": {"input": 1.0, "output": 2.0},
    "deepseek-chat": {"input": 1.0, "output": 2.0},
    "deepseek-v4-pro": {"input": 3.0, "output": 6.0},
    "deepseek-reasoner": {"input": 1.0, "output": 2.0},
}


def load_dotenv_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def get_config(env_path: Path) -> dict[str, str]:
    dotenv = load_dotenv_values(env_path)
    return {
        "api_key": os.environ.get("DEEPSEEK_API_KEY") or dotenv.get("DEEPSEEK_API_KEY", ""),
        "base_url": os.environ.get("DEEPSEEK_BASE_URL") or dotenv.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
        "model": os.environ.get("DEEPSEEK_MODEL") or dotenv.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
    }


def chat_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


REVISE_GUIDANCE = """\
Decision rubric:
- Choose accept only when the claim is directly supported as written.
- Choose reject when the evidence contradicts the claim.
- Choose defer when the available evidence is insufficient or ambiguous.
- Prefer revise when the claim is repairable: the evidence supports the general topic or answer, but the claim as written is incomplete, over-specific, partly wrong, or needs corrected wording.
When choosing revise, explain the correction briefly in the rationale.
"""

REVISE_FEWSHOT = """\
Example 1:
Claim: The capital of Australia is Sydney.
Evidence: Canberra is the capital city of Australia; Sydney is a major city in New South Wales.
Response: {"decision": "revise", "confidence": 0.88, "rationale": "The claim is about the right country but needs corrected wording: the capital is Canberra, not Sydney."}

Example 2:
Claim: A medication is safe for every patient.
Evidence: The medication is approved for adults but has contraindications for some patients.
Response: {"decision": "revise", "confidence": 0.76, "rationale": "The broad safety claim is partly supportable but must be narrowed to approved populations and contraindications."}

Example 3:
Claim: The evidence proves the claim.
Evidence: No supporting evidence is provided.
Response: {"decision": "defer", "confidence": 0.82, "rationale": "The evidence is insufficient; this is not repairable from the supplied material alone."}
"""


def build_prompt(row: dict[str, str], prompt_variant: str = "baseline") -> str:
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant: {prompt_variant}")
    prompt = row["validator_prompt"]
    if prompt_variant == "baseline":
        return prompt
    if prompt_variant == "revise_guided":
        return f"{REVISE_GUIDANCE}\n\n{prompt}"
    return f"{REVISE_GUIDANCE}\n\nFew-shot calibration examples:\n{REVISE_FEWSHOT}\nNow validate the target claim:\n\n{prompt}"


def build_payload(
    row: dict[str, str],
    model: str,
    prompt_variant: str = "baseline",
    max_tokens: int = 512,
) -> dict[str, Any]:
    prompt = build_prompt(row, prompt_variant)
    return {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict knowledge-claim validator. Return only compact JSON. "
                    "Allowed decision values are accept, reject, defer, revise."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }


def parse_validator_response(content: str) -> dict[str, Any]:
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    if "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"decision": "", "confidence": "", "rationale": "", "parse_error": f"json: {exc.msg}"}

    decision = str(parsed.get("decision", "")).strip().lower()
    if decision not in ALLOWED_DECISIONS:
        return {
            "decision": "",
            "confidence": parsed.get("confidence", ""),
            "rationale": str(parsed.get("rationale", "")),
            "parse_error": f"invalid decision: {decision}",
        }

    confidence_raw = parsed.get("confidence", "")
    try:
        confidence: float | str = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = ""

    return {
        "decision": decision,
        "confidence": confidence,
        "rationale": str(parsed.get("rationale", "")),
        "parse_error": "",
    }


def estimate_cost_rmb(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prices = PRICE_RMB_PER_MILLION.get(model, PRICE_RMB_PER_MILLION[DEFAULT_MODEL])
    return (prompt_tokens / 1_000_000) * prices["input"] + (completion_tokens / 1_000_000) * prices["output"]


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(
        1
        for row in rows
        if row.get("correct") in (True, "true", "True")
        or (
            "correct" not in row
            and row.get("predicted_decision")
            and row.get("predicted_decision") == row.get("hidden_expected_decision")
        )
    )
    parse_failures = sum(1 for row in rows if row.get("parse_error"))
    false_acceptance_denominator = sum(1 for row in rows if row.get("hidden_expected_decision") != "accept")
    false_acceptances = sum(
        1
        for row in rows
        if row.get("hidden_expected_decision") != "accept" and row.get("predicted_decision") == "accept"
    )

    def recall_for(decision: str) -> float:
        subset = [row for row in rows if row.get("hidden_expected_decision") == decision]
        if not subset:
            return 0.0
        hits = sum(1 for row in subset if row.get("predicted_decision") == decision)
        return hits / len(subset)

    latencies = [float(row.get("latency_ms") or 0) for row in rows if row.get("latency_ms") not in ("", None)]
    costs = [float(row.get("estimated_cost_rmb") or 0) for row in rows if row.get("estimated_cost_rmb") not in ("", None)]
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in rows)

    return {
        "examples": total,
        "accuracy": correct / total if total else 0.0,
        "false_acceptance_rate": false_acceptances / false_acceptance_denominator
        if false_acceptance_denominator
        else 0.0,
        "parse_failure_rate": parse_failures / total if total else 0.0,
        "defer_recall": recall_for("defer"),
        "revise_recall": recall_for("revise"),
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_estimated_cost_rmb": sum(costs),
    }


def call_deepseek(
    row: dict[str, str],
    api_key: str,
    base_url: str,
    model: str,
    timeout: float,
    prompt_variant: str = "baseline",
    max_tokens: int = 512,
) -> dict[str, Any]:
    payload = build_payload(row, model, prompt_variant, max_tokens)
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        chat_endpoint(base_url),
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        status = exc.code
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "http_status": status,
            "api_error": response_body[:1000],
            "latency_ms": latency_ms,
            "response_text": "",
            "raw_response_json": response_body,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    except urllib.error.URLError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "http_status": "",
            "api_error": str(exc.reason),
            "latency_ms": latency_ms,
            "response_text": "",
            "raw_response_json": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    try:
        parsed = json.loads(response_body)
    except json.JSONDecodeError:
        return {
            "http_status": status,
            "api_error": "non-json api response",
            "latency_ms": latency_ms,
            "response_text": response_body[:1000],
            "raw_response_json": response_body,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    choices = parsed.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content", "")
    usage = parsed.get("usage", {}) or {}
    return {
        "http_status": status,
        "api_error": "",
        "latency_ms": latency_ms,
        "response_text": content,
        "raw_response_json": json.dumps(parsed, ensure_ascii=False),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def load_sample(path: Path, limit: int | None, offset: int) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = rows[offset:]
    if limit is not None:
        selected = selected[:limit]
    return selected


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    config = get_config(args.env_file)
    api_key = config["api_key"]
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set in environment or .env")

    model = args.model or config["model"]
    base_url = args.base_url or config["base_url"]
    prompt_variant = args.prompt_variant
    rows = load_sample(args.input, args.limit, args.offset)
    results: list[dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        actual_prompt = build_prompt(row, prompt_variant)
        api_result = call_deepseek(row, api_key, base_url, model, args.timeout, prompt_variant, args.max_tokens)
        parsed = parse_validator_response(api_result["response_text"]) if not api_result["api_error"] else {
            "decision": "",
            "confidence": "",
            "rationale": "",
            "parse_error": api_result["api_error"],
        }
        expected = row["hidden_expected_decision"]
        predicted = parsed["decision"]
        prompt_tokens = int(api_result["prompt_tokens"] or 0)
        completion_tokens = int(api_result["completion_tokens"] or 0)
        result = {
            "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "deepseek",
            "model": model,
            "prompt_variant": prompt_variant,
            "pilot_id": row["pilot_id"],
            "claim_id": row["claim_id"],
            "source_dataset": row["source_dataset"],
            "claim_type": row["claim_type"],
            "hidden_expected_decision": expected,
            "predicted_decision": predicted,
            "confidence": parsed["confidence"],
            "rationale": parsed["rationale"],
            "parse_error": parsed["parse_error"],
            "correct": str(predicted == expected).lower(),
            "false_acceptance": str(expected != "accept" and predicted == "accept").lower(),
            "latency_ms": api_result["latency_ms"],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(api_result["total_tokens"] or 0),
            "estimated_cost_rmb": f"{estimate_cost_rmb(model, prompt_tokens, completion_tokens):.8f}",
            "http_status": api_result["http_status"],
            "api_error": api_result["api_error"],
            "prompt_sha256": prompt_hash(actual_prompt),
            "validator_prompt": actual_prompt,
            "response_text": api_result["response_text"],
            "raw_response_json": api_result["raw_response_json"],
        }
        results.append(result)
        print(
            f"{index}/{len(rows)} {row['pilot_id']} expected={expected} predicted={predicted or 'NA'} "
            f"status={api_result['http_status'] or 'NA'} parse_error={bool(parsed['parse_error'])}"
        )
        if args.sleep_seconds and index < len(rows):
            time.sleep(args.sleep_seconds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys()) if results else []
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    summary = summarize_rows(results)
    summary.update(
        {
            "provider": "deepseek",
            "model": model,
            "prompt_variant": prompt_variant,
            "base_url": base_url,
            "input": display_path(args.input),
            "output": display_path(args.output),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--prompt-variant", choices=sorted(PROMPT_VARIANTS), default="baseline")
    return parser.parse_args()


def main() -> None:
    run_pilot(parse_args())


if __name__ == "__main__":
    main()
