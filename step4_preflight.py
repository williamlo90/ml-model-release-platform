"""Resolve reviewed inputs and build the score-blind CPU replay plan."""

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "step4_config.json"
OUTPUT = ROOT / "data-local" / "step-4"
PROJECTS = {
    "Product Search & Learning to Rank",
    "Transaction Fraud Scoring",
}
RUNTIME_PACKAGES = ("torch", "transformers", "safetensors", "tokenizers", "lightgbm",
                    "numpy", "pandas", "pyarrow")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def verify_sources():
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    paths = {}
    for name, pin in config["sources"].items():
        relative = Path(pin["path"])
        require(not relative.is_absolute() and relative.parts and relative.parts[0] in PROJECTS
                and ".." not in relative.parts, f"Invalid sibling path for {name}.")
        expected = ROOT.parent / relative
        path = expected.resolve(strict=True)
        require(path == expected and path.is_file() and file_sha(path) == pin["sha256"],
                f"Source checksum or path mismatch: {name}.")
        paths[name] = path
    verify_provenance(config, paths)
    return config, paths, sha(raw)


def verify_provenance(config, paths):
    pins = {name: entry["sha256"] for name, entry in config["sources"].items()}
    esci = read_json(paths["esci_manifest"])
    bm25, bert = (read_json(paths[key]) for key in ("bm25_report", "bert_report"))
    esci_pins = {"manifest.json": pins["esci_manifest"], "candidates.parquet": pins["esci_candidates"],
                 "query_splits.parquet": pins["esci_queries"]}
    require(esci["bundle_id"] == bm25["input"]["bundle_id"] == bert["dataset"]["bundle_id"]
            and esci["bundle_id"] == paths["esci_manifest"].parent.name
            and bm25["input"]["sha256"] == esci_pins
            and esci["files"]["candidates.parquet"]["sha256"] == bert["dataset"]["sha256"] == pins["esci_candidates"]
            and esci["files"]["query_splits.parquet"]["sha256"] == pins["esci_queries"]
            and bm25["output_sha256"]["predictions.parquet"] == pins["bm25_predictions"],
            "ESCI and BM25 provenance does not match the pinned data.")
    rank = config["workloads"]["reranker"]
    require(bert["validation"]["selected_epoch"] == 1
            and bert["validation"]["selected_top_k"] == rank["top_k"]
            and bert["config"]["max_length"] == rank["max_length"]
            and bert["config"]["model"] == "google/bert_uncased_L-2_H-128_A-2",
            "Unexpected BERT checkpoint run configuration.")
    require(bert["sha256"] == {**{k: v for k, v in pins.items() if k.startswith("checkpoint/")},
                               "test_predictions.parquet": pins["bert_reference"]},
            "Checkpoint or reference predictions differ from the run report.")
    checkpoint = paths["checkpoint/model.safetensors"].parent
    require({p.name for p in checkpoint.iterdir()} == {
        Path(k).name for k in pins if k.startswith("checkpoint/")}, "Unpinned checkpoint contents.")
    bert_config = read_json(paths["checkpoint/config.json"])
    require(bert_config["model_type"] == "bert"
            and bert_config["id2label"] == dict(zip(map(str, range(4)), rank["labels"])),
            "BERT score labels do not match the checkpoint.")

    fraud, lr, lgbm = (read_json(paths[key]) for key in ("fraud_manifest", "lr_report", "lgbm_report"))
    fraud_cfg = config["workloads"]["fraud"]
    require(lgbm["input"] == lr["input"]
            and fraud["feature_columns"] == lr["input"]["feature_columns"] == fraud_cfg["feature_columns"]
            and fraud["source"]["upstream_commit"] == lr["input"]["source_commit"]
            and fraud["source"]["raw_sha256"] == lr["input"]["source_raw_sha256"]
            and fraud["features_csv"]["sha256"] == lr["input"]["features_sha256"] == pins["fraud_features"]
            and lr["input"]["manifest_sha256"] == paths["fraud_manifest"].parent.name == pins["fraud_manifest"]
            and lgbm["baseline_sha256"] == paths["lr_report"].parent.name == pins["lr_report"]
            and paths["lgbm_report"].parent.name == pins["lgbm_report"]
            and lr["scores"]["sha256"] == pins["lr_reference"]
            and lgbm["sha256"] == {"heldout_scores.csv": pins["lgbm_reference"], "lightgbm.txt": pins["lgbm_model"]}
            and lgbm["review_policy"] == lr["review_policy"]
            and lr["review_policy"]["daily_budget"] == fraud_cfg["daily_budget"],
            "Fraud model, feature, or baseline provenance does not match.")
    require(lgbm["selection"]["selected"]["rounds"] > 0 and
            lgbm["parameters"]["objective"] == "binary", "Unexpected LightGBM training configuration.")


def rank_roster(paths, cfg):
    from pyarrow.parquet import read_table

    manifest = read_json(paths["esci_manifest"])
    rows = read_table(paths["esci_queries"], columns=["query_id", "candidate_count"],
                      filters=[("split", "=", "test")]).to_pylist()
    counts = {int(row["query_id"]): int(row["candidate_count"]) for row in rows}
    require(len(counts) == len(rows) == manifest["final_splits"]["test"]["queries"]
            and all(count > 0 for count in counts.values()), "Invalid ESCI test-query roster.")
    require(0 < cfg["queries"] <= len(counts), "Invalid ESCI replay size.")
    salt = cfg["selection_salt"]
    ordered = sorted(counts, key=lambda key: (sha(f"{salt}\n{key}".encode()), key))
    ids = ordered[:cfg["queries"]]
    timing_id = next(key for key in ordered if counts[key] >= cfg["top_k"])
    smoke_id = next(key for key in ids if counts[key] >= 2)
    return {"query_ids": ids, "candidate_counts": [counts[k] for k in ids], "eligible_queries": len(counts),
            "latency_query_id": timing_id, "latency_candidate_count": counts[timing_id], "smoke_query_id": smoke_id}


def fraud_test_inputs(paths, cfg):
    manifest = read_json(paths["fraud_manifest"])
    columns = cfg["feature_columns"]
    with paths["fraud_features"].open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == manifest["columns"], "Fraud feature schema differs from the training export.")
        rows = [
            (int(row["transaction_id"]), row["event_at"], int(row["target"]),
             tuple(int(row[name]) for name in columns))
            for row in reader if row["split"] == "test"
        ]
    rows.sort(key=lambda row: (row[1], row[0]))
    require(len(rows) == len({row[0] for row in rows}) == manifest["splits"]["test"]["exported"]
            and all(row[2] in (0, 1) and min(row[3]) >= 0 for row in rows), "Invalid label-mature test inputs.")
    return rows


def make_plan():
    config, paths, config_sha = verify_sources()
    workloads = config["workloads"]
    fraud = fraud_test_inputs(paths, workloads["fraud"])
    return {
        "version": config["version"], "config_sha256": config_sha, "sources": config["sources"],
        "implementation_sha256": {name: file_sha(ROOT / name) for name in ("step4_preflight.py", "step4_cpu.py")},
        "reranker": rank_roster(paths, workloads["reranker"]),
        "fraud": {"rows": len(fraud), "days": len({row[1][:10] for row in fraud}),
                  "ordered_test_ids_sha256": sha(canonical([row[0] for row in fraud])),
                  "latency_transaction_id": fraud[0][0],
                  "smoke_transaction_ids": [row[0] for row in fraud[:2]]},
    }


def package_versions():
    versions = {}
    for name in RUNTIME_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def save_record(kind, record):
    raw = canonical(record)
    digest = sha(raw)
    output = OUTPUT / f"{kind}-{digest}"
    require(output.resolve() == output, "Results must stay in the project-local output directory.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        with TemporaryDirectory(prefix=".pending-", dir=OUTPUT) as temp:
            staged = Path(temp)
            (staged / "report.json").write_bytes(raw)
            try:
                staged.rename(output)
            except OSError:
                if not output.exists():
                    raise
    require((output / "report.json").read_bytes() == raw, "Existing run bytes differ from its content hash.")
    return digest


def read_latest(kind, digest=""):
    candidates = list(OUTPUT.glob(f"{kind}-*/report.json"))
    if digest:
        candidates = [path for path in candidates if path.parent.name == f"{kind}-{digest}"]
    if not candidates:
        return None
    if len(candidates) > 1:
        raise ValueError(f"Select a {kind} SHA-256 explicitly; multiple saved reports exist.")
    raw = candidates[0].read_bytes()
    require(candidates[0].parent.name == f"{kind}-{sha(raw)}", "Saved report content hash does not match.")
    return {"sha256": sha(raw), "report": json.loads(raw)}
