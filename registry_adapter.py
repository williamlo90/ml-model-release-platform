"""Load a verified registry package using explicit local CPU model APIs."""

import hashlib
import json
import math
import os
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_package(folder, expected_manifest_sha256):
    folder = Path(folder).resolve(strict=True)
    raw = (folder / "package.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected_manifest_sha256, "Package manifest hash differs.")
    manifest = json.loads(raw)
    expected = manifest["files_sha256"]
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    require(actual == set(expected) | {"package.json"}, "Registry package file inventory differs.")
    for name, digest in expected.items():
        path = folder / name
        require(not path.is_symlink() and path.resolve() == path and path.is_file(),
                f"Unsafe package file: {name}.")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Artifact checksum differs: {name}.")
    return manifest


def predict(folder, expected_manifest_sha256, request):
    folder = Path(folder).resolve(strict=True)
    manifest = verify_package(folder, expected_manifest_sha256)
    config = json.loads((folder / "adapter_config.json").read_bytes())
    role = manifest["role"]
    if role == "reranker":
        require(type(request) is dict and request.keys() == {"query", "titles"}, "Expected query and titles.")
        query, titles = request["query"], request["titles"]
        require(isinstance(query, str) and bool(query.strip()) and type(titles) is list and bool(titles)
                and all(isinstance(title, str) and title.strip() for title in titles), "Invalid query/title request.")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import BertForSequenceClassification, BertTokenizerFast
        import torch

        torch.set_num_threads(config["threads"])
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        tokenizer = BertTokenizerFast.from_pretrained(folder / "checkpoint", local_files_only=True)
        model, info = BertForSequenceClassification.from_pretrained(
            folder / "checkpoint", local_files_only=True, use_safetensors=True, output_loading_info=True,
        )
        require(not any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
                "Checkpoint keys differ from BertForSequenceClassification.")
        require([model.config.id2label[i] for i in range(4)] == config["labels"], "Checkpoint labels differ.")
        model = model.to(device="cpu", dtype=torch.float32).eval()
        encoded = tokenizer([query] * len(titles), titles, truncation=True, padding="max_length",
                            max_length=config["max_length"], return_tensors="pt")
        with torch.inference_mode():
            scores = (model(**encoded).logits.float().softmax(dim=-1)
                      @ torch.tensor(config["gains"], dtype=torch.float32)).tolist()
    elif role == "fraud":
        require(type(request) is dict and request.keys() == {"features"}, "Expected named precomputed features.")
        rows = request["features"]
        require(type(rows) is list and bool(rows) and all(type(row) is dict
                and row.keys() == set(config["feature_columns"]) for row in rows), "Feature names differ.")
        matrix = [[row[key] for key in config["feature_columns"]] for row in rows]
        require(all(type(value) is int and value >= 0 for row in matrix for value in row),
                "Expected nonnegative integer features.")
        import numpy as np
        from lightgbm import Booster

        model = Booster(model_str=(folder / "lightgbm.txt").read_text(encoding="utf-8"))
        require(model.feature_name() == config["feature_columns"] and model.num_trees() == config["rounds"],
                "LightGBM feature order or tree count differs.")
        scores = model.predict(np.asarray(matrix, dtype=np.int64), num_iteration=config["rounds"],
                               num_threads=config["threads"]).tolist()
    else:
        raise ValueError("Unsupported package role.")
    require(all(math.isfinite(score) and 0 <= score <= 1 for score in scores), "Invalid predicted score.")
    return {"scores": scores}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package")
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    smoke = json.loads((Path(args.package) / "smoke.json").read_bytes())
    actual = predict(args.package, args.manifest_sha256, smoke["input"])["scores"]
    require(len(actual) == len(smoke["step4_cpu_scores"]) == len(smoke["training_reference_scores"]),
            "Smoke output length differs.")
    cpu_error = max(abs(left - right) for left, right in zip(actual, smoke["step4_cpu_scores"]))
    source_error = max(abs(left - right) for left, right in zip(actual, smoke["training_reference_scores"]))
    require(cpu_error <= smoke["cpu_atol"], "Registry-loaded predictions differ from Step 4 CPU smoke.")
    require(source_error <= smoke["source_atol"], "Registry-loaded predictions differ from source reference.")
    print(json.dumps({"scores": actual, "rows": len(actual), "cpu_max_abs": cpu_error,
                      "source_max_abs": source_error, "status": "PASS"}))


if __name__ == "__main__":
    main()
