"""Validate local JSON reranker fixtures (Step 1)."""

import hashlib
import json
import re
from pathlib import Path

MAX_BYTES = 256 * 1024
PACKAGE_FILES = ("manifest.json", "model.json", "example.json")


class InputError(ValueError):
    """The package does not match the fixture contract."""


def require(condition, location, message):
    if not condition:
        raise InputError(f"{location} — {message}")


def short(value, limit=88):
    label = repr(value)
    return label if len(label) <= limit else label[:limit - 3] + "..."


def require_local(path):
    require(not str(path).startswith(("//", "\\\\")), "PACKAGE_DIR",
            "network and Windows device paths are unsupported")


def package_root(config):
    require(isinstance(config, str) and config.strip() and "://" not in config,
            "PACKAGE_DIR", "specify a local directory")
    try:
        path = Path(config).expanduser()
        require_local(path)
        root = path.resolve(strict=True)
        require_local(root)
        require(root.is_dir(), "PACKAGE_DIR", "path is not a directory")
        return root
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(f"PACKAGE_DIR — {exc}") from exc


def read_bytes(root, filename):
    path = root / filename
    try:
        resolved = path.resolve(strict=True)
        require(not path.is_symlink() and resolved == path and resolved.is_file(),
                filename, "must be a regular file in the package directory")
        with resolved.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except FileNotFoundError as exc:
        raise InputError(f"{filename} — required file is missing") from exc
    except (OSError, RuntimeError) as exc:
        raise InputError(f"{filename} — could not read the file: {exc}") from exc
    require(len(raw) <= MAX_BYTES, filename, "exceeds the 256 KiB limit")
    return raw


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"key {short(key)}", "duplicate JSON key")
        result[key] = value
    return result


def reject_constant(token):
    raise InputError(f"invalid JSON constant {token}")


def parse_json(raw, filename):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                          parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise InputError(f"{filename}:{exc.lineno}:{exc.colno} — invalid JSON: {exc.msg}") from exc
    except (ValueError, RecursionError) as exc:
        raise InputError(f"{filename} — invalid UTF-8 JSON: {exc}") from exc

INPUT_SCHEMA = {
    "type": "object", "required": ["document_ids"], "additionalProperties": False,
    "properties": {"document_ids": {"type": "array", "items": {"type": "string"}}},
}
RANKING_ROW_SCHEMA = {
    "type": "object", "required": ["document_id", "score"], "additionalProperties": False,
    "properties": {"document_id": {"type": "string"}, "score": {"type": "integer"}},
}
OUTPUT_SCHEMA = {
    "type": "object", "required": ["ranking"], "additionalProperties": False,
    "properties": {"ranking": {"type": "array", "items": RANKING_ROW_SCHEMA}},
}


def fields(value, required, location, *, exact=True):
    require(isinstance(value, dict), location, "must be a JSON object")
    for key in required:
        require(key in value, f"{location}.{key}", "required key is missing")
    if exact:
        extra = next((key for key in value if key not in required), None)
        require(extra is None, location, f"unexpected key {short(extra)}")


def nonempty_string(value, location):
    require(isinstance(value, str) and bool(value.strip()), location, "must be a nonempty string")


def check_manifest(manifest):
    location = "manifest.json"
    fields(manifest, ("contract_version", "model_id", "model_version", "service",
                      "source", "artifact", "input_schema", "output_schema", "evaluation"),
           location, exact=False)
    require(manifest["contract_version"] == "0.1.0", f"{location}.contract_version",
            "only contract version 0.1.0 is supported")
    nonempty_string(manifest["model_id"], f"{location}.model_id")
    version = manifest["model_version"]
    require(isinstance(version, str) and bool(re.fullmatch(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", version)),
            f"{location}.model_version", "use numeric version x.y.z")
    require(manifest["service"] == "reranker", f"{location}.service", "only the dummy reranker is supported")
    source = manifest["source"]
    fields(source, ("kind", "origin"), f"{location}.source", exact=False)
    require(source["kind"] == "synthetic", f"{location}.source.kind", "must be synthetic")
    nonempty_string(source["origin"], f"{location}.source.origin")
    artifact = manifest["artifact"]
    fields(artifact, ("file", "format", "sha256"), f"{location}.artifact", exact=False)
    require(artifact["file"] == "model.json", f"{location}.artifact.file",
            "must name model.json in the package directory")
    require(artifact["format"] == "json", f"{location}.artifact.format", "must be json")
    digest = artifact["sha256"]
    require(isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", digest)),
            f"{location}.artifact.sha256", "must be 64 hexadecimal characters")
    for key, supported in (("input_schema", INPUT_SCHEMA), ("output_schema", OUTPUT_SCHEMA)):
        require(manifest[key] == supported, f"{location}.{key}",
                "schema does not match the supported fixture format")
    require(manifest["evaluation"] is None, f"{location}.evaluation", "must be null for a fixture")

def check_checksum(root, manifest):
    model_bytes = read_bytes(root, "model.json")
    expected = manifest["artifact"]["sha256"].lower()
    actual = hashlib.sha256(model_bytes).hexdigest()
    require(actual == expected, "model.json / manifest.json.artifact.sha256",
            f"checksum mismatch (expected {expected}, got {actual})")
    return model_bytes


def check_model(model):
    fields(model, ("scores",), "model.json")
    scores = model["scores"]
    require(isinstance(scores, dict) and bool(scores), "model.json.scores",
            "must be a nonempty score map")
    for document_id, score in scores.items():
        location = f"model.json.scores[{short(document_id)}]"
        nonempty_string(document_id, location)
        require(type(score) is int, location, "score must be a JSON integer")
    return scores

def check_example(example):
    location = "example.json"
    fields(example, ("kind", "input", "expected_output"), location)
    require(example["kind"] == "dummy", f"{location}.kind", "must be dummy")
    fields(example["input"], ("document_ids",), f"{location}.input")
    document_ids = example["input"]["document_ids"]
    input_key = f"{location}.input.document_ids"
    require(isinstance(document_ids, list) and bool(document_ids), input_key, "must be a nonempty array")
    seen = set()
    for index, document_id in enumerate(document_ids):
        row = f"{input_key}[{index}]"
        nonempty_string(document_id, row)
        require(document_id not in seen, row, f"duplicate ID {short(document_id)}")
        seen.add(document_id)

    fields(example["expected_output"], ("ranking",), f"{location}.expected_output")
    ranking = example["expected_output"]["ranking"]
    output_key = f"{location}.expected_output.ranking"
    require(isinstance(ranking, list), output_key, "must be an array")
    for index, item in enumerate(ranking):
        row = f"{output_key}[{index}]"
        fields(item, ("document_id", "score"), row)
        nonempty_string(item["document_id"], f"{row}.document_id")
        require(type(item["score"]) is int, f"{row}.score", "score must be a JSON integer")
    return document_ids, ranking


def rank_example(document_ids, scores):
    for index, document_id in enumerate(document_ids):
        require(document_id in scores, f"example.json.input.document_ids[{index}]",
                f"ID {short(document_id)} is missing from model.json.scores")
    ordered = sorted(document_ids, key=lambda document_id: (-scores[document_id], document_id))
    return [{"document_id": document_id, "score": scores[document_id]} for document_id in ordered]


def compare_ranking(actual, expected):
    location = "example.json.expected_output.ranking"
    for index, (actual_row, expected_row) in enumerate(zip(actual, expected)):
        require(actual_row == expected_row, f"{location}[{index}]",
                f"ranking mismatch (expected {short(expected_row)}, got {short(actual_row)})")
    require(len(actual) == len(expected), f"{location}[{min(len(actual), len(expected))}]",
            f"row count mismatch (expected {len(expected)}, got {len(actual)})")

def read_manifest(folder):
    manifest = parse_json(read_bytes(folder, "manifest.json"), "manifest.json")
    check_manifest(manifest)
    return manifest


def read_model(model_bytes):
    return check_model(parse_json(model_bytes, "model.json"))


def read_example(folder):
    return check_example(parse_json(read_bytes(folder, "example.json"), "example.json"))


class PackageInspection:
    """Track checks and skip dependent checks after a failure."""

    labels = {
        "folder": "Package directory",
        "manifest": "Manifest",
        "checksum": "Model checksum",
        "model": "Model scores",
        "example": "Example schema",
        "ranking": "Ranking comparison",
    }

    def __init__(self):
        self.status = {}

    def check(self, stage, inspect):
        label = self.labels[stage]
        stages = list(self.labels)
        index = stages.index(stage)
        for name in stages[index:]:
            self.status.pop(name, None)
        if any(self.status.get(name) != "passed" for name in stages[:index]):
            print(f"Skipped: {label}")
            return None
        try:
            result = inspect()
        except (InputError, OSError) as exc:
            self.status[stage] = "failed"
            print(f"Failed: {label} — {str(exc)[:560]}")
            return None
        self.status[stage] = "passed"
        return result

    def verdict(self):
        for stage, status in self.status.items():
            if status == "failed":
                return f"Invalid fixture ({self.labels[stage]})."
        if len(self.status) != len(self.labels):
            return "Fixture checks incomplete."
        return "Fixture checks passed."
