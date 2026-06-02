import json
import os
import re
import sys
import time
from http.client import IncompleteRead
from pathlib import Path
from typing import Dict, Iterable, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "raw"
CHUNK_SIZE = 1024 * 1024
PROGRESS_INTERVAL = 25 * 1024 * 1024
MAX_RETRIES = 8
WIKI_MAX_REVISIONS_PER_PAGE = 500
WIKI_BATCH_LIMIT = 50
WIKI_REQUEST_DELAY_SECONDS = 1.5
WIKI_BACKOFF_BASE_SECONDS = 8
USER_AGENT = "CodexDatasetDownloader/1.0"


DATASETS = {
    "truthfulqa": [
        {
            "url": "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv",
            "target": DATA_ROOT / "truthfulqa" / "TruthfulQA.csv",
            "description": "TruthfulQA main CSV",
        }
    ],
    "fever": [
        {
            "url": "https://fever.ai/download/fever/train.jsonl",
            "target": DATA_ROOT / "fever" / "train.jsonl",
            "description": "FEVER train split",
        },
        {
            "url": "https://fever.ai/download/fever/paper_dev.jsonl",
            "target": DATA_ROOT / "fever" / "paper_dev.jsonl",
            "description": "FEVER paper dev split",
        },
        {
            "url": "https://fever.ai/download/fever/paper_test.jsonl",
            "target": DATA_ROOT / "fever" / "paper_test.jsonl",
            "description": "FEVER paper test split",
        },
        {
            "url": "https://fever.ai/download/fever/shared_task_dev.jsonl",
            "target": DATA_ROOT / "fever" / "shared_task_dev.jsonl",
            "description": "FEVER shared task dev split",
        },
        {
            "url": "https://fever.ai/download/fever/shared_task_test.jsonl",
            "target": DATA_ROOT / "fever" / "shared_task_test.jsonl",
            "description": "FEVER shared task test split",
        },
    ],
    "hotpotqa": [
        {
            "url": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json",
            "target": DATA_ROOT / "hotpotqa" / "hotpot_train_v1.1.json",
            "description": "HotpotQA train split",
        },
        {
            "url": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
            "target": DATA_ROOT / "hotpotqa" / "hotpot_dev_distractor_v1.json",
            "description": "HotpotQA dev distractor split",
        },
        {
            "url": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_fullwiki_v1.json",
            "target": DATA_ROOT / "hotpotqa" / "hotpot_dev_fullwiki_v1.json",
            "description": "HotpotQA dev fullwiki split",
        },
        {
            "url": "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_test_fullwiki_v1.json",
            "target": DATA_ROOT / "hotpotqa" / "hotpot_test_fullwiki_v1.json",
            "description": "HotpotQA test fullwiki split",
        },
    ],
}


WIKI_PAGES = [
    "Russian_invasion_of_Ukraine",
    "COVID-19_pandemic",
    "Climate_change",
    "Taiwan",
    "Tiananmen_Square_protests_and_massacre",
    "Armenian_genocide",
    "Nanjing_Massacre",
    "Kashmir_conflict",
    "South_China_Sea",
    "Kosovo_War",
]


def log(message: str) -> None:
    print(message, flush=True)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def format_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def http_get(url: str, extra_headers: Optional[Dict[str, str]] = None):
    headers = {"User-Agent": USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    request = Request(url, headers=headers)
    return urlopen(request, timeout=60)


def download_file(url: str, target: Path, description: str) -> Dict[str, object]:
    ensure_parent(target)
    if target.exists():
        size = target.stat().st_size
        log(f"[skip] {description}: {target} ({format_bytes(size)})")
        return {
            "url": url,
            "path": str(target.relative_to(ROOT)),
            "bytes": size,
            "description": description,
        }
    tmp = target.with_suffix(target.suffix + ".part")

    log(f"[download] {description}")
    log(f"  url: {url}")
    log(f"  out: {target}")

    start_time = time.time()
    total = tmp.stat().st_size if tmp.exists() else 0
    attempts = 0
    while True:
        resume_from = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={resume_from}-"} if resume_from else None
        try:
            with http_get(url, headers) as response:
                status = getattr(response, "status", response.getcode())
                if resume_from and status != 206:
                    log("  server ignored resume request; restarting from 0")
                    if tmp.exists():
                        tmp.unlink()
                    resume_from = 0
                    total = 0
                    continue

                expected = response.headers.get("Content-Length")
                expected_remaining = int(expected) if expected and expected.isdigit() else None
                expected_size = (
                    resume_from + expected_remaining if expected_remaining is not None else None
                )
                next_progress = (
                    ((max(resume_from, 0) // PROGRESS_INTERVAL) + 1) * PROGRESS_INTERVAL
                    if expected_size
                    else resume_from + PROGRESS_INTERVAL
                )

                with open(tmp, "ab" if resume_from else "wb") as fh:
                    total = resume_from
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        total += len(chunk)
                        if total >= next_progress or (expected_size and total >= expected_size):
                            if expected_size:
                                pct = (total / expected_size) * 100
                                log(
                                    f"  progress: {format_bytes(total)} / "
                                    f"{format_bytes(expected_size)} ({pct:.1f}%)"
                                )
                            else:
                                log(f"  progress: {format_bytes(total)}")
                            next_progress += PROGRESS_INTERVAL
            break
        except (ConnectionResetError, IncompleteRead, TimeoutError, URLError, OSError) as exc:
            attempts += 1
            if attempts >= MAX_RETRIES:
                raise
            current = tmp.stat().st_size if tmp.exists() else 0
            log(
                f"  retry {attempts}/{MAX_RETRIES}: {exc.__class__.__name__} at "
                f"{format_bytes(current)}"
            )
            time.sleep(min(5 * attempts, 20))

    os.replace(tmp, target)
    duration = max(time.time() - start_time, 0.001)
    log(f"  done: {format_bytes(total)} in {duration:.1f}s")
    return {
        "url": url,
        "path": str(target.relative_to(ROOT)),
        "bytes": total,
        "description": description,
    }


def slugify(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_")


def fetch_wikipedia_revisions(title: str, target: Path) -> Dict[str, object]:
    ensure_parent(target)
    if target.exists():
        size = target.stat().st_size
        if size == 0:
            target.unlink()
        else:
            count = 0
            with open(target, "r", encoding="utf-8") as fh:
                for count, _ in enumerate(fh, start=1):
                    pass
            log(f"[skip] {title}: {target} ({count} revisions, {format_bytes(size)})")
            return {
                "title": title,
                "path": str(target.relative_to(ROOT)),
                "revisions": count,
                "bytes": size,
            }
    tmp = target.with_suffix(target.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    log(f"[wiki] {title}")
    count = 0
    total_bytes = 0
    cont: Optional[str] = None
    attempts = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        while True:
            remaining = WIKI_MAX_REVISIONS_PER_PAGE - count
            if remaining <= 0:
                break
            params = {
                "action": "query",
                "format": "json",
                "prop": "revisions",
                "titles": title,
                "redirects": "1",
                "rvlimit": str(min(WIKI_BATCH_LIMIT, remaining)),
                "rvdir": "newer",
                "rvprop": "ids|timestamp|flags|comment|size|sha1|user|tags",
                "formatversion": "2",
                "maxlag": "5",
            }
            if cont:
                params["rvcontinue"] = cont
            url = "https://en.wikipedia.org/w/api.php?" + urlencode(params)
            try:
                with http_get(url) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                attempts = 0
            except HTTPError as exc:
                attempts += 1
                if exc.code not in (429, 500, 502, 503, 504) or attempts >= MAX_RETRIES:
                    raise
                wait_seconds = WIKI_BACKOFF_BASE_SECONDS * attempts
                log(f"  rate limited, waiting {wait_seconds}s before retry")
                time.sleep(wait_seconds)
                continue
            except (ConnectionResetError, TimeoutError, URLError, OSError, json.JSONDecodeError) as exc:
                attempts += 1
                if attempts >= MAX_RETRIES:
                    raise
                wait_seconds = WIKI_BACKOFF_BASE_SECONDS * attempts
                log(f"  retry after {exc.__class__.__name__}, waiting {wait_seconds}s")
                time.sleep(wait_seconds)
                continue

            pages = payload.get("query", {}).get("pages", [])
            revisions: Iterable[Dict[str, object]] = pages[0].get("revisions", []) if pages else []
            batch = 0
            for revision in revisions:
                line = json.dumps({"title": title, **revision}, ensure_ascii=False)
                fh.write(line + "\n")
                batch += 1
                total_bytes += len((line + "\n").encode("utf-8"))
            count += batch
            log(f"  revisions: +{batch}, total {count}")

            cont = payload.get("continue", {}).get("rvcontinue")
            if not cont:
                break
            time.sleep(WIKI_REQUEST_DELAY_SECONDS)

    os.replace(tmp, target)
    log(f"  done: {count} revisions, {format_bytes(total_bytes)}")
    return {
        "title": title,
        "path": str(target.relative_to(ROOT)),
        "revisions": count,
        "bytes": total_bytes,
    }


def build_manifest(entries: Dict[str, object]) -> None:
    manifest_path = DATA_ROOT / "manifest.json"
    ensure_parent(manifest_path)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(entries, fh, ensure_ascii=False, indent=2)
    log(f"[manifest] wrote {manifest_path}")


def main() -> int:
    results: Dict[str, object] = {"downloads": {}, "wikipedia_revisions": []}
    total_bytes = 0
    for dataset_name, files in DATASETS.items():
        results["downloads"][dataset_name] = []
        for item in files:
            try:
                result = download_file(item["url"], item["target"], item["description"])
            except (HTTPError, URLError, TimeoutError) as exc:
                log(f"[error] failed to download {item['url']}: {exc}")
                return 1
            results["downloads"][dataset_name].append(result)
            total_bytes += int(result["bytes"])

    wiki_results = []
    for title in WIKI_PAGES:
        target = DATA_ROOT / "wikipedia_revisions" / f"{slugify(title)}.jsonl"
        try:
            result = fetch_wikipedia_revisions(title, target)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            log(f"[error] failed to fetch revisions for {title}: {exc}")
            return 1
        wiki_results.append(result)
        total_bytes += int(result["bytes"])
    results["wikipedia_revisions"] = wiki_results
    results["total_bytes"] = total_bytes
    results["total_human"] = format_bytes(total_bytes)
    build_manifest(results)
    log(f"[summary] total downloaded: {format_bytes(total_bytes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
