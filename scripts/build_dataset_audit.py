import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "configs" / "dataset_lock.json"
OUTPUT_DIR = ROOT / "results" / "audit"


def format_bytes(num_bytes):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_rows(path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def count_jsonl_rows(path):
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def count_json_array_rows(path):
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return len(payload)


def count_rows(path, file_format):
    if file_format == "csv":
        return count_csv_rows(path)
    if file_format == "jsonl":
        return count_jsonl_rows(path)
    if file_format == "json_array":
        return count_json_array_rows(path)
    raise ValueError(f"Unsupported format: {file_format}")


def load_lock():
    with open(LOCK_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_audit():
    lock = load_lock()
    data_root = ROOT / lock["data_root"]
    audit = {
        "data_root": str(data_root.relative_to(ROOT)),
        "lock_file": str(LOCK_PATH.relative_to(ROOT)),
        "generated_files": {},
        "datasets": [],
    }

    dataset_summary_rows = []
    file_inventory_rows = []

    for dataset in lock["datasets"]:
        dataset_total_rows = 0
        dataset_total_size = 0
        audited_files = []

        for file_meta in dataset["files"]:
            file_path = data_root / file_meta["path"]
            if not file_path.exists():
                raise FileNotFoundError(str(file_path))

            row_count = count_rows(file_path, file_meta["format"])
            size_bytes = file_path.stat().st_size
            sha256 = sha256_file(file_path)

            dataset_total_rows += row_count
            dataset_total_size += size_bytes

            audited = {
                "path": str(file_path.relative_to(ROOT)),
                "format": file_meta["format"],
                "split": file_meta["split"],
                "planned_use": file_meta["planned_use"],
                "rows": row_count,
                "size_bytes": size_bytes,
                "size_human": format_bytes(size_bytes),
                "sha256": sha256,
            }
            audited_files.append(audited)
            file_inventory_rows.append(
                {
                    "dataset": dataset["name"],
                    "path": audited["path"],
                    "split": audited["split"],
                    "format": audited["format"],
                    "rows": audited["rows"],
                    "size_bytes": audited["size_bytes"],
                    "size_human": audited["size_human"],
                    "sha256": audited["sha256"],
                    "planned_use": audited["planned_use"],
                }
            )

        dataset_entry = {
            "name": dataset["name"],
            "summary_split": dataset["summary_split"],
            "purpose": dataset["purpose"],
            "notes": dataset["notes"],
            "local_rows": dataset_total_rows,
            "raw_size_bytes": dataset_total_size,
            "raw_size_human": format_bytes(dataset_total_size),
            "files": audited_files,
        }
        audit["datasets"].append(dataset_entry)
        dataset_summary_rows.append(
            {
                "dataset": dataset["name"],
                "local_rows": dataset_total_rows,
                "raw_size_bytes": dataset_total_size,
                "raw_size_human": format_bytes(dataset_total_size),
                "used_split": dataset["summary_split"],
                "purpose_in_paper": dataset["purpose"],
                "notes": dataset["notes"],
            }
        )

    return audit, dataset_summary_rows, file_inventory_rows


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["Dataset", "Local rows", "Raw size", "Used split", "Purpose in paper"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Table 1 Dataset Summary\n\n")
        fh.write("| " + " | ".join(headers) + " |\n")
        fh.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in rows:
            fh.write(
                "| {dataset} | {local_rows} | {raw_size_human} | {used_split} | {purpose_in_paper} |\n".format(
                    **row
                )
            )
        fh.write("\n")
        fh.write("## Notes\n\n")
        for row in rows:
            fh.write(f"- {row['dataset']}: {row['notes']}\n")


def main():
    audit, dataset_summary_rows, file_inventory_rows = build_audit()

    audit_path = OUTPUT_DIR / "dataset_audit.json"
    summary_csv_path = OUTPUT_DIR / "table1_dataset_summary.csv"
    summary_md_path = OUTPUT_DIR / "table1_dataset_summary.md"
    inventory_csv_path = OUTPUT_DIR / "file_inventory.csv"

    audit["generated_files"] = {
        "dataset_audit_json": str(audit_path.relative_to(ROOT)),
        "table1_dataset_summary_csv": str(summary_csv_path.relative_to(ROOT)),
        "table1_dataset_summary_md": str(summary_md_path.relative_to(ROOT)),
        "file_inventory_csv": str(inventory_csv_path.relative_to(ROOT)),
    }

    write_json(audit_path, audit)
    write_csv(summary_csv_path, dataset_summary_rows)
    write_markdown_table(summary_md_path, dataset_summary_rows)
    write_csv(inventory_csv_path, file_inventory_rows)

    print("wrote", audit_path.relative_to(ROOT))
    print("wrote", summary_csv_path.relative_to(ROOT))
    print("wrote", summary_md_path.relative_to(ROOT))
    print("wrote", inventory_csv_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
