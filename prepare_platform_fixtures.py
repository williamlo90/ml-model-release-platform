"""Build, verify, and export local synthetic fixture packages (Step 2)."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_dummy_package import INPUT_SCHEMA as RERANKER_INPUT
from inspect_dummy_package import OUTPUT_SCHEMA as RERANKER_OUTPUT
from inspect_dummy_package import (
    check_example,
    check_manifest,
    compare_ranking,
    parse_json,
    rank_example,
    read_bytes,
    read_model,
)

CONTRACT_VERSION = "0.2.0"
FRAUD_RECIPE_VERSION = "1.0.0"
PREVIEW_ROWS = 1


class PreparationError(ValueError):
    """A Step 2 input or output failed validation."""


class FixtureError(PreparationError):
    def __init__(self, code, location):
        super().__init__(f"{code} — {location}")
        self.code = code


def require(condition, location, message):
    if not condition:
        raise PreparationError(f"{location} — {message}")


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            + "\n").encode("utf-8")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def local_path(config, label):
    require(isinstance(config, str) and config.strip() and "://" not in config,
            label, "specify a local path")
    try:
        path = Path(config).expanduser().absolute()
        require(not str(path).startswith(("//", "\\\\")), label, "network paths are unsupported")
        resolved = path.resolve()
        require(not str(resolved).startswith(("//", "\\\\")), label, "network paths are unsupported")
        return resolved
    except (OSError, RuntimeError) as exc:
        raise PreparationError(f"{label} — {exc}") from exc


def under(first, second):
    return first == second or second in first.parents

def obj(**properties):
    return {"type": "object", "required": list(properties), "properties": properties,
            "additionalProperties": False}


def array(item):
    return {"type": "array", "items": item}


STRING = {"type": "string"}
INTEGER = {"type": "integer"}
FRAUD_INPUT = obj(transactions=array(obj(
    transaction_id=STRING, amount_cents=INTEGER, account_age_days=INTEGER, channel=STRING)))
FRAUD_OUTPUT = obj(scores=array(obj(transaction_id=STRING, risk_score_bps=INTEGER)))


def validate_shape(value, schema, location):
    # Schema keywords used by this contract: type, required, properties, additionalProperties, items.
    kind = schema["type"]
    types = {"object": dict, "array": list, "string": str, "integer": int}
    require(type(value) is types[kind], location, f"expected type {kind}")
    if kind == "object":
        for key in schema["required"]:
            require(key in value, f"{location}.{key}", "required key is missing")
            validate_shape(value[key], schema["properties"][key], f"{location}.{key}")
        require(value.keys() == schema["properties"].keys(), location, "unexpected keys")
    elif kind == "array":
        for index, item in enumerate(value):
            validate_shape(item, schema["items"], f"{location}[{index}]")

def read_reference(root):
    manifest_raw = read_bytes(root, "manifest.json")
    manifest = parse_json(manifest_raw, "manifest.json")
    check_manifest(manifest)

    model_raw = read_bytes(root, "model.json")
    model_hash = sha256(model_raw)
    require(model_hash == manifest["artifact"]["sha256"].lower(), "manifest.json.artifact.sha256",
            f"source model.json checksum mismatch (got {model_hash})")
    scores = read_model(model_raw)

    example_raw = read_bytes(root, "example.json")
    example = parse_json(example_raw, "example.json")
    document_ids, expected = check_example(example)
    compare_ranking(rank_example(document_ids, scores), expected)
    provenance = {"kind": "synthetic", "origin": manifest["source"]["origin"], "source_version": "0.1.0",
                  "inputs_sha256": {"manifest.json": sha256(manifest_raw), "model.json": model_hash,
                                    "example.json": sha256(example_raw)}, "training_commit": None,
                  "training_run_id": None}
    return manifest, model_raw, example, provenance


def open_source(input_config, output_config):
    input_root = local_path(input_config, "SOURCE_DIR")
    output_root = local_path(output_config, "OUTPUT_DIR")
    require(not under(input_root, output_root) and not under(output_root, input_root),
            "Configuration", "use separate source and output directories")
    require(input_root.is_dir(), "SOURCE_DIR", "Step 1 package directory is missing")
    return input_root, output_root, read_reference(input_root)

RUNTIME = {"framework": "python-stdlib", "format": "json", "loader": "json.loads", "encoding": "utf-8"}
PROFILES = {
    "reranker": {
        "intended_upstream": "Project 1",
        "input_schema": RERANKER_INPUT,
        "output_schema": RERANKER_OUTPUT,
        "asset": {"key": "scores", "id": "document_id", "value": "integer"},
        "metric_plan": {"ndcg_at_10": "ratio", "p95_latency_ms": "ms"},
    },
    "fraud_scorer": {
        "intended_upstream": "Project 2",
        "input_schema": FRAUD_INPUT,
        "output_schema": FRAUD_OUTPUT,
        "asset": {"key": "risk_scores_bps", "id": "transaction_id", "value": "integer 0..10000"},
        "metric_plan": {"recall_at_review_capacity": "ratio", "p95_latency_ms": "ms"},
    },
}
MANIFEST_FIELDS = {
    "contract_version": "Versi kontrak paket",
    "scope": "fixture_only",
    "model_id": "ID model dummy terisi",
    "model_version": "Versi model dummy x.y.z",
    "role": "reranker atau fraud_scorer",
    "runtime": "Format dan loader deklaratif",
    "artifact": "file dan sha256 dari byte model",
    "example": "file dan sha256 dari byte contoh",
    "input_schema": "Skema JSON input per peran",
    "output_schema": "Skema JSON output per peran",
    "provenance": "Asal, versi sumber, hash input, dan placeholder training",
    "evaluation": "Status, identitas data dan run, serta metadata metrik",
}
FILES = {"manifest.json", "model.json", "example.json"}


def pending_evaluation(role):
    return {
        "status": "pending_baseline",
        "dataset_id": None,
        "dataset_version": None,
        "evaluator_version": None,
        "run_id": None,
        "evidence_sha256": None,
        "review_capacity": None,
        "metrics": {metric: {"unit": unit, "value": None}
                    for metric, unit in PROFILES[role]["metric_plan"].items()},
    }


CONTRACT = {
    "contract_version": CONTRACT_VERSION,
    "scope": "fixture_only",
    "files": sorted(FILES),
    "manifest_required_fields": MANIFEST_FIELDS,
    "runtime": RUNTIME,
    "roles": PROFILES,
    "provenance_fields": ["kind", "origin", "source_version", "inputs_sha256",
                          "training_commit", "training_run_id"],
    "evaluation_evidence": {role: pending_evaluation(role) for role in PROFILES},
    "digest_algorithm": "SHA-256",
}


# ID, amount in cents, account age in days, channel, and fixture risk score in basis points.
FRAUD_ROWS = (
    ("txn-001", 2599, 730, "web", 100),
    ("txn-002", 92500, 2, "web", 9200),
    ("txn-003", 400, 180, "in_store", 0),
    ("txn-004", 299900, 1, "mobile", 10000),
    ("txn-005", 10900, 365, "mobile", 1100),
    ("txn-006", 89000, 5, "web", 7600),
    ("txn-007", 89000, 1500, "in_store", 900),
    ("txn-008", 125000, 18, "mobile", 4500),
    ("txn-009", 1799, 0, "web", 4500),
    ("txn-010", 550, 910, "in_store", 50),
    ("txn-011", 75900, 39, "mobile", 5100),
    ("txn-012", 22500, 4, "web", 6900),
)


def fraud_fixture():
    scores = {txn_id: risk for txn_id, _, _, _, risk in FRAUD_ROWS}
    example = {
        "kind": "dummy",
        "input": {"transactions": [
            {"transaction_id": txn_id, "amount_cents": amount, "account_age_days": age, "channel": channel}
            for txn_id, amount, age, channel, _ in FRAUD_ROWS
        ]},
        "expected_output": {"scores": [
            {"transaction_id": txn_id, "risk_score_bps": risk} for txn_id, _, _, _, risk in FRAUD_ROWS
        ]},
    }
    provenance = {"kind": "synthetic", "origin": "Skenario transaksi buatan di notebook Step 2",
                  "source_version": FRAUD_RECIPE_VERSION,
                  "inputs_sha256": {"FRAUD_ROWS": sha256(json_bytes(FRAUD_ROWS))},
                  "training_commit": None, "training_run_id": None}
    return json_bytes({"risk_scores_bps": scores}), example, provenance


def pack(role, model_id, model_version, model_raw, example, provenance):
    profile = PROFILES[role]
    example_raw = json_bytes(example)
    manifest = {
        "contract_version": CONTRACT_VERSION, "scope": "fixture_only", "role": role,
        "model_id": model_id, "model_version": model_version, "runtime": RUNTIME,
        "artifact": {"file": "model.json", "sha256": sha256(model_raw)},
        "example": {"file": "example.json", "sha256": sha256(example_raw)},
        "input_schema": profile["input_schema"], "output_schema": profile["output_schema"],
        "provenance": provenance, "evaluation": pending_evaluation(role),
    }
    return {"manifest.json": json_bytes(manifest), "model.json": model_raw, "example.json": example_raw}


CASES = [
    {"package": "valid-reranker", "role": "reranker", "expected": "OK"},
    {"package": "valid-fraud-scorer", "role": "fraud_scorer", "expected": "OK"},
    {"package": "invalid-missing-artifact", "role": "reranker", "expected": "ARTIFACT_MISSING"},
    {"package": "invalid-checksum", "role": "fraud_scorer", "expected": "ARTIFACT_CHECKSUM_MISMATCH"},
]


def prepare_files(reference):
    old_manifest, raw, example, provenance = reference
    reranker = pack("reranker", old_manifest["model_id"], old_manifest["model_version"], raw, example, provenance)
    fraud = pack("fraud_scorer", "dummy-fraud-scorer", FRAUD_RECIPE_VERSION, *fraud_fixture())
    missing = {name: payload for name, payload in reranker.items() if name != "model.json"}
    # Add whitespace to change the checksum while keeping the JSON valid.
    bad_checksum = {**fraud, "model.json": fraud["model.json"] + b"\n"}
    files = {"contract.json": json_bytes(CONTRACT), "cases.json": json_bytes(CASES)}
    for case, package in zip(CASES, (reranker, fraud, missing, bad_checksum)):
        files.update({f"{case['package']}/{name}": content for name, content in package.items()})
    return files

def verify_fraud(request, asset):
    require(isinstance(asset, dict) and asset.keys() == {"risk_scores_bps"},
            "model.json", "expected a risk_scores_bps object")
    scores = asset["risk_scores_bps"]
    require(isinstance(scores, dict) and bool(scores), "model.json.risk_scores_bps", "expected a nonempty score map")
    for key, score in scores.items():
        require(bool(key.strip()) and type(score) is int and 0 <= score <= 10000,
                f"model.json.risk_scores_bps[{key!r}]", "expected a nonempty ID and a score from 0 to 10000")
    transactions = request["transactions"]
    ids = [row["transaction_id"] for row in transactions]
    require(bool(ids) and len(ids) == len(set(ids)), "example.json.input.transactions", "expected nonempty input with unique IDs")
    for index, row in enumerate(transactions):
        require(row["transaction_id"] in scores and row["amount_cents"] >= 0
                and row["account_age_days"] >= 0 and row["channel"] in {"web", "mobile", "in_store"},
                f"example.json.input.transactions[{index}]", "invalid ID, amount, account age, or channel")
    return {"scores": [{"transaction_id": key, "risk_score_bps": scores[key]} for key in ids]}


def verify_manifest(manifest, role):
    require(isinstance(manifest, dict) and manifest.keys() == MANIFEST_FIELDS.keys(),
            "manifest.json", "fields do not match the contract")
    profile = PROFILES[role]
    fixed_fields = {"contract_version": CONTRACT_VERSION, "scope": "fixture_only", "role": role,
                    "runtime": RUNTIME, "input_schema": profile["input_schema"],
                    "output_schema": profile["output_schema"], "evaluation": pending_evaluation(role)}
    for key, expected in fixed_fields.items():
        require(manifest[key] == expected, f"manifest.json.{key}", "metadata does not match the contract")
    model_id, version = manifest["model_id"], manifest["model_version"]
    require(isinstance(model_id, str) and bool(model_id.strip()), "manifest.json.model_id", "model ID must be nonempty")
    require(isinstance(version, str) and bool(re.fullmatch(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", version)),
            "manifest.json.model_version", "expected numeric version x.y.z")
    for label, filename in (("artifact", "model.json"), ("example", "example.json")):
        entry = manifest[label]
        validate_shape(entry, obj(file=STRING, sha256=STRING), f"manifest.json.{label}")
        require(entry["file"] == filename and bool(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])),
                f"manifest.json.{label}", "expected a fixed local filename and a hexadecimal SHA-256 digest")
    provenance = manifest["provenance"]
    require(isinstance(provenance, dict) and provenance.keys() == set(CONTRACT["provenance_fields"]),
            "manifest.json.provenance", "provenance fields do not match the contract")
    require(provenance["kind"] == "synthetic" and provenance["training_commit"] is None
            and provenance["training_run_id"] is None, "manifest.json.provenance",
            "synthetic fixtures require null training fields")
    for key in ("origin", "source_version"):
        require(isinstance(provenance[key], str) and bool(provenance[key].strip()),
                f"manifest.json.provenance.{key}", "expected a nonempty string")
    inputs = provenance["inputs_sha256"]
    expected_keys = FILES if role == "reranker" else {"FRAUD_ROWS"}
    require(isinstance(inputs, dict) and inputs.keys() == expected_keys
            and all(isinstance(digest, str) and bool(re.fullmatch(r"[0-9a-f]{64}", digest))
                    for digest in inputs.values()), "manifest.json.provenance.inputs_sha256",
            "source input digests are missing or invalid")
    if role == "reranker":
        require(inputs["model.json"] == manifest["artifact"]["sha256"],
                "manifest.json.provenance.inputs_sha256", "must retain the source model digest")


def verify_package(package, role):
    manifest = parse_json(package["manifest.json"], "manifest.json")
    verify_manifest(manifest, role)
    example_raw = package["example.json"]
    require(sha256(example_raw) == manifest["example"]["sha256"], "example.json", "checksum mismatch")
    example = parse_json(example_raw, "example.json")
    if role == "reranker":
        check_example(example)
    else:
        validate_shape(example, obj(kind=STRING, input=FRAUD_INPUT, expected_output=FRAUD_OUTPUT),
                       "example.json")
        require(example["kind"] == "dummy", "example.json.kind", "must be dummy")
    if "model.json" not in package:
        raise FixtureError("ARTIFACT_MISSING", "model.json")
    model_raw = package["model.json"]
    if sha256(model_raw) != manifest["artifact"]["sha256"]:
        raise FixtureError("ARTIFACT_CHECKSUM_MISMATCH", "model.json / manifest.json.artifact.sha256")
    if role == "reranker":
        actual = {"ranking": rank_example(example["input"]["document_ids"], read_model(model_raw))}
    else:
        actual = verify_fraud(example["input"], parse_json(model_raw, "model.json"))
    require(actual == example["expected_output"], "example.json.expected_output",
            "lookup result differs from expected output")
    request_rows = next(iter(example["input"].values()))
    output_rows = next(iter(actual.values()))
    return manifest, request_rows, output_rows


def verify_bundle(files):
    require(parse_json(files["contract.json"], "contract.json") == CONTRACT, "contract.json", "contract content differs from the declared contract")
    cases = parse_json(files["cases.json"], "cases.json")
    require(cases == CASES, "cases.json", "fixture list differs from the expected cases")
    results = []
    for case in cases:
        name, role, expected = case["package"], case["role"], case["expected"]
        prefix = name + "/"
        package = {path[len(prefix):]: content for path, content in files.items() if path.startswith(prefix)}
        required = FILES - {"model.json"} if expected == "ARTIFACT_MISSING" else FILES
        require(package.keys() == required, name, "unexpected package files")
        try:
            manifest, request_rows, output_rows = verify_package(package, role)
        except FixtureError as exc:
            require(exc.code == expected, name, f"unexpected outcome (expected {expected}, got {exc.code})")
            results.append({"package": name, "result": str(exc), "files": len(package)})
        else:
            require(expected == "OK", name, f"expected rejection with {expected}")
            results.append({"package": name, "result": "OK", "files": len(package),
                            "model": f"{manifest['model_id']} {manifest['model_version']}",
                            "input_count": len(request_rows), "output_count": len(output_rows),
                            "input_preview": request_rows[:PREVIEW_ROWS],
                            "output_preview": output_rows[:PREVIEW_ROWS]})
    return results

def read_bundle(root, expected):
    expected_dirs = {Path(name).parent.as_posix() for name in expected} - {"."}
    require(root.is_dir() and not root.is_symlink() and root.resolve() == root, root.name,
            "bundle must be a regular local directory")
    require({child.name for child in root.iterdir()} ==
            expected_dirs | {name for name in expected if "/" not in name},
            root.name, "unexpected files in the bundle directory")
    for directory in expected_dirs:
        path = root / directory
        require(path.is_dir() and not path.is_symlink() and path.resolve() == path,
                directory, "fixture must be a regular local directory")
        require({child.name for child in path.iterdir()} ==
                {Path(name).name for name in expected if name.startswith(directory + "/")},
                directory, "unexpected files in the fixture directory")

    actual = {}
    for name, payload in expected.items():
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve() == path,
                name, "output must be a regular local file")
        with path.open("rb") as stream:
            raw = stream.read(len(payload) + 1)
        require(raw == payload, name, "existing bytes differ from the generated output; use another output directory")
        actual[name] = raw
    return actual


def publish_bundle(output_root, files):
    inventory = {name: sha256(content) for name, content in files.items()}
    digest = sha256(json_bytes(inventory))
    destination = output_root / f"v{CONTRACT_VERSION}-{digest}"
    if destination.exists() or destination.is_symlink():
        results = verify_bundle(read_bundle(destination, files))
        return destination, digest, "Verified existing bundle.", results

    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".step-2-", dir=str(output_root)) as directory:
        staged = Path(directory)
        for name, content in files.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        results = verify_bundle(read_bundle(staged, files))
        try:
            staged.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            results = verify_bundle(read_bundle(destination, files))
            return destination, digest, "Verified existing bundle.", results
    return destination, digest, "Exported verified bundle.", results

STAGES = ("source", "build", "verify", "export")


def run_stage(state, stage, config, action):
    """Clear dependent state before rerunning a stage."""
    index = STAGES.index(stage)
    for name in STAGES[index:]:
        state.pop(name, None)
    if index:
        if state.get("config") != config or any(name not in state for name in STAGES[:index]):
            print(f"Skipped {stage}: run the preceding stages first.")
            return None
    else:
        state["config"] = config
    try:
        result = action()
    except (ValueError, OSError) as exc:
        print(f"{stage.capitalize()} failed — {exc}")
        raise
    state[stage] = result
    return result
