"""Run a multi-provider real-LLM validator pilot on Human Validation v2."""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_deepseek_validator_pilot import (
    PROMPT_VARIANTS,
    build_prompt,
    estimate_cost_rmb,
    parse_validator_response,
    prompt_hash,
    summarize_rows,
)


DEFAULT_INPUT = ROOT / "data" / "processed" / "human_validation_v2" / "human_validation_v2_llm_sample.csv"
DEFAULT_OUTPUT = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_pilot.csv"
DEFAULT_SUMMARY = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_pilot_summary.json"
DEFAULT_HUMAN_SUMMARY = ROOT / "results" / "experiments" / "human_validation_v2_10x100_case_summary.csv"

DEFAULT_BASE_URLS = {
    "deepseek": "https://api.deepseek.com",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "responses": "https://api.openai.com/v1",
}
DEFAULT_MODELS_BY_PROVIDER = {
    "deepseek": ["deepseek-chat"],
    "openai": ["gpt-5-mini"],
    "anthropic": ["claude-sonnet-4-20250514"],
    "gemini": ["gemini-3.5-flash"],
    "responses": ["gpt-5-mini"],
}
PROVIDER_ORDER = {"deepseek": 0, "openai": 1, "anthropic": 2, "gemini": 3, "responses": 4}
PROVIDER_KEY_NAMES = {
    "deepseek": ["DEEPSEEK_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY"],
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "responses": ["RESPONSES_API_KEY", "OPENAI_API_KEY"],
}
MODEL_LIST_KEYS = {
    "deepseek": "DEEPSEEK_MODELS",
    "openai": "OPENAI_MODELS",
    "anthropic": "ANTHROPIC_MODELS",
    "gemini": "GEMINI_MODELS",
    "responses": "RESPONSES_MODELS",
}
BASE_URL_KEYS = {
    "deepseek": "DEEPSEEK_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "anthropic": "ANTHROPIC_BASE_URL",
    "gemini": "GEMINI_BASE_URL",
    "responses": "RESPONSES_BASE_URL",
}
ANTHROPIC_VERSION = "2023-06-01"
SYSTEM_PROMPT = (
    "You are a strict knowledge-claim validator. Return only compact JSON. "
    "Allowed decision values are accept, reject, defer, revise."
)


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str

    def __post_init__(self) -> None:
        provider = self.provider.strip().lower()
        model = self.model.strip()
        if provider not in PROVIDER_ORDER:
            raise ValueError(f"Unsupported provider: {self.provider}")
        if not model:
            raise ValueError("Model name cannot be empty")
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model", model)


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
    config = dict(dotenv)
    for key, value in os.environ.items():
        if (
            key in config
            or key == "ANTHROPIC_VERSION"
            or key.endswith("_API_KEY")
            or key.endswith("_BASE_URL")
            or key.endswith("_MODELS")
        ):
            config[key] = value
    return config


def parse_model_specs(values: list[str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    for value in values:
        for item in value.split(","):
            stripped = item.strip()
            if not stripped:
                continue
            if ":" not in stripped:
                raise ValueError(f"Model spec must use provider:model format: {stripped}")
            provider, model = stripped.split(":", 1)
            specs.append(ModelSpec(provider, model))
    return specs


def _first_present(config: dict[str, str], keys: list[str]) -> str:
    for key in keys:
        if config.get(key):
            return config[key]
    return ""


def _split_models(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def model_specs_from_config(config: dict[str, str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    for provider in sorted(PROVIDER_ORDER, key=PROVIDER_ORDER.get):
        if provider == "responses" and not (config.get("RESPONSES_API_KEY") or config.get("RESPONSES_MODELS")):
            continue
        if not _first_present(config, PROVIDER_KEY_NAMES[provider]):
            continue
        configured = _split_models(config.get(MODEL_LIST_KEYS[provider], ""))
        models = configured or DEFAULT_MODELS_BY_PROVIDER[provider]
        specs.extend(ModelSpec(provider, model) for model in models)
    return specs


def provider_base_url(provider: str, config: dict[str, str]) -> str:
    return config.get(BASE_URL_KEYS[provider]) or DEFAULT_BASE_URLS[provider]


def provider_api_key(provider: str, config: dict[str, str]) -> str:
    return _first_present(config, PROVIDER_KEY_NAMES[provider])


def _chat_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def _anthropic_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1/messages"):
        return clean
    return f"{clean}/v1/messages"


def _gemini_endpoint(base_url: str, model: str) -> str:
    clean = base_url.rstrip("/")
    if ":generateContent" in clean:
        return clean
    return f"{clean}/models/{model}:generateContent"


def _responses_endpoint(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/responses"):
        return clean
    return f"{clean}/responses"


def build_provider_payload(
    spec: ModelSpec,
    row: dict[str, str],
    prompt_variant: str = "baseline",
    max_tokens: int = 512,
) -> dict[str, Any]:
    prompt = build_prompt(row, prompt_variant)
    if spec.provider in {"deepseek", "openai"}:
        payload = {
            "model": spec.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "top_p": 1,
            "response_format": {"type": "json_object"},
        }
        if spec.provider == "openai":
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
        return payload
    if spec.provider == "anthropic":
        return {
            "model": spec.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }
    if spec.provider == "gemini":
        return {
            "contents": [{"role": "user", "parts": [{"text": f"{SYSTEM_PROMPT}\n\n{prompt}"}]}],
            "generationConfig": {
                "temperature": 0,
                "topP": 1,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
    if spec.provider == "responses":
        return {
            "model": spec.model,
            "instructions": SYSTEM_PROMPT,
            "input": prompt,
            "temperature": 0,
            "top_p": 1,
            "max_output_tokens": max_tokens,
            "text": {"format": {"type": "json_object"}},
        }
    raise ValueError(f"Unsupported provider: {spec.provider}")


def extract_provider_response(provider: str, parsed: dict[str, Any]) -> dict[str, Any]:
    provider = provider.strip().lower()
    if provider in {"deepseek", "openai"}:
        choices = parsed.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        usage = parsed.get("usage", {}) or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        return {
            "text": str(message.get("content") or ""),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
        }
    if provider == "anthropic":
        parts = []
        for item in parsed.get("content", []) or []:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        usage = parsed.get("usage", {}) or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        return {
            "text": "\n".join(parts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    if provider == "gemini":
        parts = []
        candidates = parsed.get("candidates") or []
        if candidates:
            content = candidates[0].get("content", {}) or {}
            for item in content.get("parts", []) or []:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item.get("text") or ""))
        usage = parsed.get("usageMetadata", {}) or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        return {
            "text": "\n".join(parts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("totalTokenCount") or prompt_tokens + completion_tokens),
        }
    if provider == "responses":
        text = str(parsed.get("output_text") or "")
        if not text:
            parts = []
            for output in parsed.get("output", []) or []:
                if not isinstance(output, dict):
                    continue
                for item in output.get("content", []) or []:
                    if isinstance(item, dict) and item.get("type") in {"output_text", "text"}:
                        parts.append(str(item.get("text") or ""))
            text = "\n".join(parts)
        usage = parsed.get("usage", {}) or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
        }
    raise ValueError(f"Unsupported provider: {provider}")


def call_provider(
    spec: ModelSpec,
    payload: dict[str, Any],
    config: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    api_key = provider_api_key(spec.provider, config)
    if not api_key:
        return {
            "http_status": "",
            "api_error": f"{PROVIDER_KEY_NAMES[spec.provider][0]} is not set",
            "latency_ms": 0.0,
            "response_text": "",
            "raw_response_json": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    base_url = provider_base_url(spec.provider, config)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if spec.provider in {"deepseek", "openai"}:
        endpoint = _chat_endpoint(base_url)
        headers["Authorization"] = f"Bearer {api_key}"
    elif spec.provider == "responses":
        endpoint = _responses_endpoint(base_url)
        headers["Authorization"] = f"Bearer {api_key}"
    elif spec.provider == "anthropic":
        endpoint = _anthropic_endpoint(base_url)
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = config.get("ANTHROPIC_VERSION") or ANTHROPIC_VERSION
    else:
        endpoint = _gemini_endpoint(base_url, spec.model)
        headers["x-goog-api-key"] = api_key

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return {
            "http_status": exc.code,
            "api_error": response_body[:1000],
            "latency_ms": latency_ms,
            "response_text": "",
            "raw_response_json": response_body,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    except (urllib.error.URLError, http.client.RemoteDisconnected, TimeoutError, OSError) as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        reason = getattr(exc, "reason", exc)
        return {
            "http_status": "",
            "api_error": str(reason),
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

    normalized = extract_provider_response(spec.provider, parsed)
    return {
        "http_status": status,
        "api_error": "",
        "latency_ms": latency_ms,
        "response_text": normalized["text"],
        "raw_response_json": json.dumps(parsed, ensure_ascii=False),
        "prompt_tokens": normalized["prompt_tokens"],
        "completion_tokens": normalized["completion_tokens"],
        "total_tokens": normalized["total_tokens"],
    }


def load_sample(path: Path, limit: int | None, offset: int) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = rows[offset:]
    if limit is not None:
        selected = selected[:limit]
    return selected


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_human_majority(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle)
        return {
            row["case_id"]: row["majority_decision"]
            for row in rows
            if row.get("case_id") and row.get("majority_decision") and row.get("tie") not in {"true", "True", "1"}
        }


def summarize_by_model(rows: list[dict[str, Any]], human_majority: dict[str, str] | None = None) -> dict[str, Any]:
    human_majority = human_majority or {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row.get("provider", "")), str(row.get("model", ""))), []).append(row)

    models = []
    for provider, model in sorted(groups, key=lambda key: (PROVIDER_ORDER.get(key[0], 99), key[1])):
        model_rows = groups[(provider, model)]
        item = summarize_rows(model_rows)
        comparable = [
            row
            for row in model_rows
            if row.get("case_id") in human_majority and not row.get("parse_error") and row.get("predicted_decision")
        ]
        agreements = sum(
            1 for row in comparable if row.get("predicted_decision") == human_majority.get(str(row.get("case_id")))
        )
        item.update(
            {
                "provider": provider,
                "model": model,
                "human_majority_cases": len(comparable),
                "human_majority_agreement": agreements / len(comparable) if comparable else 0.0,
            }
        )
        models.append(item)

    return {
        "models": models,
        "total_model_runs": len(models),
        "total_examples": len(rows),
    }


def run_multi_model_pilot(args: argparse.Namespace) -> dict[str, Any]:
    config = get_config(args.env_file)
    specs = parse_model_specs(args.model_spec) if args.model_spec else model_specs_from_config(config)
    if not specs:
        raise SystemExit("No model API keys or --model-spec values are configured.")

    rows = load_sample(args.input, args.limit, args.offset)
    human_majority = load_human_majority(args.human_summary)
    results: list[dict[str, Any]] = []
    total_calls = len(specs) * len(rows)
    call_index = 0

    for spec in specs:
        for row in rows:
            call_index += 1
            actual_prompt = build_prompt(row, args.prompt_variant)
            payload = build_provider_payload(spec, row, args.prompt_variant, args.max_tokens)
            api_result = call_provider(spec, payload, config, args.timeout)
            if api_result["api_error"]:
                parsed = {
                    "decision": "",
                    "confidence": "",
                    "rationale": "",
                    "parse_error": api_result["api_error"],
                }
            else:
                parsed = parse_validator_response(api_result["response_text"])

            expected = row.get("hidden_expected_decision", "")
            predicted = parsed["decision"]
            case_id = row.get("case_id") or row.get("pilot_id", "")
            human_decision = human_majority.get(case_id, "")
            prompt_tokens = int(api_result["prompt_tokens"] or 0)
            completion_tokens = int(api_result["completion_tokens"] or 0)
            estimated_cost = estimate_cost_rmb(spec.model, prompt_tokens, completion_tokens) if spec.provider == "deepseek" else 0.0
            result = {
                "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "provider": spec.provider,
                "model": spec.model,
                "prompt_variant": args.prompt_variant,
                "pilot_id": row.get("pilot_id", ""),
                "case_id": case_id,
                "claim_id": row.get("claim_id", ""),
                "source_dataset": row.get("source_dataset", ""),
                "claim_type": row.get("claim_type", ""),
                "hidden_expected_decision": expected,
                "human_majority_decision": human_decision,
                "predicted_decision": predicted,
                "confidence": parsed["confidence"],
                "rationale": parsed["rationale"],
                "parse_error": parsed["parse_error"],
                "correct": str(bool(predicted) and predicted == expected).lower(),
                "agrees_with_human_majority": str(bool(human_decision) and predicted == human_decision).lower(),
                "false_acceptance": str(expected != "accept" and predicted == "accept").lower(),
                "latency_ms": api_result["latency_ms"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": int(api_result["total_tokens"] or 0),
                "estimated_cost_rmb": f"{estimated_cost:.8f}",
                "http_status": api_result["http_status"],
                "api_error": api_result["api_error"],
                "prompt_sha256": prompt_hash(actual_prompt),
                "validator_prompt": actual_prompt,
                "response_text": api_result["response_text"],
                "raw_response_json": api_result["raw_response_json"],
            }
            results.append(result)
            print(
                f"{call_index}/{total_calls} {spec.provider}:{spec.model} {case_id} "
                f"expected={expected or 'NA'} human={human_decision or 'NA'} "
                f"predicted={predicted or 'NA'} status={api_result['http_status'] or 'NA'} "
                f"parse_error={bool(parsed['parse_error'])}"
            )
            if args.sleep_seconds and call_index < total_calls:
                time.sleep(args.sleep_seconds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys()) if results else []
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    summary = summarize_by_model(results, human_majority)
    summary.update(
        {
            "prompt_variant": args.prompt_variant,
            "input": display_path(args.input),
            "output": display_path(args.output),
            "human_summary": display_path(args.human_summary),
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
    parser.add_argument("--human-summary", type=Path, default=DEFAULT_HUMAN_SUMMARY)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--model-spec", action="append", default=[], help="Provider/model pair, e.g. openai:gpt-5-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--prompt-variant", choices=sorted(PROMPT_VARIANTS), default="revise_guided")
    return parser.parse_args()


def main() -> None:
    run_multi_model_pilot(parse_args())


if __name__ == "__main__":
    main()
