"""Read and check the local dummy model and its example."""
import hashlib
import json
from pathlib import Path


def main():
    package = Path(__file__).resolve().parent
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    artifact = manifest["artifact"]
    if artifact["file"] != "model.json" or artifact["format"] != "json":
        raise SystemExit("FAIL: expected the local JSON dummy model")

    model_bytes = (package / "model.json").read_bytes()
    actual_sha256 = hashlib.sha256(model_bytes).hexdigest()
    if actual_sha256 != artifact["sha256"]:
        raise SystemExit("FAIL: model SHA-256 mismatch")

    model = json.loads(model_bytes.decode("utf-8"))
    example = json.loads((package / "example.json").read_text(encoding="utf-8"))
    scores = model["scores"]
    document_ids = example["input"]["document_ids"]
    ranking = sorted(document_ids, key=lambda doc_id: (-scores[doc_id], doc_id))
    actual_output = {
        "ranking": [{"document_id": doc_id, "score": scores[doc_id]} for doc_id in ranking]
    }
    if actual_output != example["expected_output"]:
        raise SystemExit("FAIL: dummy output differs from the expected result")

    print(f"PASS: {manifest['model_id']} {manifest['model_version']}")
    print(f"PASS: model.json readable, SHA-256 {actual_sha256}")
    print(f"PASS: dummy example output {json.dumps(actual_output)}")


if __name__ == "__main__":
    main()
