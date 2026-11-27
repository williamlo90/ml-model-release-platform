"""Validate local fixture packages from disk and record contract-check results."""

import hashlib
import json
import platform
import re
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

import inspect_dummy_package
import prepare_platform_fixtures
from inspect_dummy_package import MAX_BYTES, InputError, check_example, check_model, parse_json
from prepare_platform_fixtures import CONTRACT, CONTRACT_VERSION, PROFILES, RUNTIME, validate_shape

VALIDATOR_VERSION = "1.0.0"
MAX_CASES = 32
PACKAGE_FILES = ("manifest.json", "model.json", "example.json")
APP_DIR = Path(__file__).resolve().parent


class ValidationError(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def require(condition, code, detail):
    if not condition:
        raise ValidationError(code, detail)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            + "\n").encode("utf-8")


def local_path(value):
    path = Path(value).expanduser().absolute()
    require(not str(path).startswith(("//", "\\\\")), "UNSAFE_PATH", "Expected a local path.")
    path = path.resolve()
    require(not str(path).startswith(("//", "\\\\")), "UNSAFE_PATH", "Expected a local path.")
    return path


def read_local_file(folder, name):
    """Read at most one file limit and distinguish missing files from unreadable files."""
    path = folder / name
    try:
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and path.resolve() == path,
                "UNSAFE_PATH", f"{name} must be a regular file in its package.")
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except FileNotFoundError:
        return None
    except (OSError, RuntimeError) as exc:
        raise ValidationError("FILE_UNREADABLE", f"Could not read {name}.") from exc
    require(len(raw) <= MAX_BYTES, "FILE_TOO_LARGE", f"{name} exceeds {MAX_BYTES} bytes.")
    return raw


def decode(raw, name):
    try:
        return parse_json(raw, name)
    except InputError as exc:
        raise ValidationError("INVALID_JSON", str(exc)) from exc


def check_manifest(manifest):
    code = "MANIFEST_INVALID"
    require(type(manifest) is dict and manifest.keys() == CONTRACT["manifest_required_fields"].keys(),
            code, "manifest.json fields do not match the contract.")
    role = manifest["role"]
    require(isinstance(role, str) and role in PROFILES, code, "manifest.json.role is unsupported.")
    profile = PROFILES[role]
    required_values = {
        "contract_version": CONTRACT_VERSION,
        "scope": "fixture_only",
        "runtime": RUNTIME,
        "input_schema": profile["input_schema"],
        "output_schema": profile["output_schema"],
        "evaluation": CONTRACT["evaluation_evidence"][role],
    }
    for key, expected in required_values.items():
        require(manifest[key] == expected, code, f"manifest.json.{key} does not match the contract.")
    for key in ("artifact", "example"):
        entry = manifest[key]
        name = "model.json" if key == "artifact" else "example.json"
        require(type(entry) is dict and entry.keys() == {"file", "sha256"}
                and entry["file"] == name and is_digest(entry["sha256"]),
                code, f"manifest.json.{key} must name {name} and declare its SHA-256.")
    version = manifest["model_version"]
    require(nonempty(manifest["model_id"]) and isinstance(version, str)
            and re.fullmatch(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", version),
            code, "manifest.json requires a model ID and a numeric x.y.z version.")

    provenance = manifest["provenance"]
    require(type(provenance) is dict and provenance.keys() == set(CONTRACT["provenance_fields"]),
            code, "manifest.json.provenance fields do not match the contract.")
    require(provenance["kind"] == "synthetic" and nonempty(provenance["origin"])
            and nonempty(provenance["source_version"]) and provenance["training_commit"] is None
            and provenance["training_run_id"] is None, code, "manifest.json.provenance is invalid.")
    hashes = provenance["inputs_sha256"]
    keys = set(PACKAGE_FILES) if role == "reranker" else {"FRAUD_ROWS"}
    require(type(hashes) is dict and hashes.keys() == keys and all(map(is_digest, hashes.values())),
            code, "manifest.json.provenance.inputs_sha256 is invalid.")
    if role == "reranker":
        require(hashes["model.json"] == manifest["artifact"]["sha256"],
                code, "Reranker provenance must retain the declared model digest.")
    return role


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def is_digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def check_fraud_example(example):
    profile = PROFILES["fraud_scorer"]
    require(type(example) is dict and example.keys() == {"kind", "input", "expected_output"}
            and example["kind"] == "dummy", "EXAMPLE_SCHEMA_INVALID", "Invalid fraud example envelope.")
    for key, schema in (("input", profile["input_schema"]), ("expected_output", profile["output_schema"])):
        try:
            validate_shape(example[key], schema, f"example.json.{key}")
        except ValueError as exc:
            raise ValidationError("EXAMPLE_SCHEMA_INVALID", str(exc)) from exc
    rows = example["input"]["transactions"]
    ids = [row["transaction_id"] for row in rows]
    require(bool(ids) and len(ids) == len(set(ids)), "EXAMPLE_SCHEMA_INVALID",
            "Transactions must have nonempty input and unique IDs.")
    for index, row in enumerate(rows):
        require(nonempty(row["transaction_id"]) and row["amount_cents"] >= 0
                and row["account_age_days"] >= 0 and row["channel"] in {"web", "mobile", "in_store"},
                "EXAMPLE_SCHEMA_INVALID", f"Invalid transaction at index {index}.")
    return ids


def replay_example(role, asset, example):
    """Calculate the fixture output from the verified bytes and the supplied input."""
    if role == "reranker":
        try:
            scores = check_model(asset)
        except InputError as exc:
            raise ValidationError("ARTIFACT_SCHEMA_INVALID", str(exc)) from exc
        try:
            ids, _ = check_example(example)
        except InputError as exc:
            raise ValidationError("EXAMPLE_SCHEMA_INVALID", str(exc)) from exc
        output_key, id_key, score_key = "ranking", "document_id", "score"
    else:
        code = "ARTIFACT_SCHEMA_INVALID"
        require(type(asset) is dict and asset.keys() == {"risk_scores_bps"},
                code, "model.json must contain only risk_scores_bps.")
        scores = asset["risk_scores_bps"]
        require(type(scores) is dict and bool(scores) and all(
            nonempty(key) and type(value) is int and 0 <= value <= 10000 for key, value in scores.items()),
            code, "risk_scores_bps must map nonempty IDs to integers from 0 to 10000.")
        ids = check_fraud_example(example)
        output_key, id_key, score_key = "scores", "transaction_id", "risk_score_bps"

    for index, key in enumerate(ids):
        require(key in scores, "EXAMPLE_UNKNOWN_ID", f"No model score for example input at index {index}.")
    if role == "reranker":
        ids = sorted(ids, key=lambda key: (-scores[key], key))
    output = [{id_key: key, score_key: scores[key]} for key in ids]
    require(example["expected_output"] == {output_key: output}, "EXAMPLE_OUTPUT_MISMATCH",
            "Fixture lookup differs from example.json.expected_output.")
    return len(output)


def validate_package(package_dir):
    """Determine a package outcome from local files, without case expectations."""
    result = {"role": None, "rows_checked": None, "file_sha256": {}}
    try:
        path = Path(package_dir).expanduser().absolute()
        folder = local_path(path)
        require(folder == path and not path.is_symlink(), "UNSAFE_PATH", "Package must be a direct local directory.")
        require(folder.is_dir(), "PACKAGE_MISSING", "Package directory is missing.")
        require(all(entry.name in PACKAGE_FILES for entry in folder.iterdir()), "UNEXPECTED_PACKAGE_FILE",
                "Package contains a filename outside the contract.")
        files = {}
        for name in PACKAGE_FILES:
            raw = read_local_file(folder, name)
            if raw is not None:
                files[name] = raw
                result["file_sha256"][name] = sha256(raw)

        require("manifest.json" in files, "MANIFEST_MISSING", "manifest.json is missing.")
        manifest = decode(files["manifest.json"], "manifest.json")
        role = check_manifest(manifest)
        result["role"] = role
        result["model_id"] = manifest["model_id"]
        result["model_version"] = manifest["model_version"]
        for filename, field, prefix in (("model.json", "artifact", "ARTIFACT"), ("example.json", "example", "EXAMPLE")):
            require(filename in files, f"{prefix}_MISSING", f"{filename} is missing.")
            require(result["file_sha256"][filename] == manifest[field]["sha256"],
                    f"{prefix}_CHECKSUM_MISMATCH", f"{filename} does not match the manifest SHA-256.")
        asset = decode(files["model.json"], "model.json")
        example = decode(files["example.json"], "example.json")
        result["rows_checked"] = replay_example(role, asset, example)
    except ValidationError as exc:
        return {**result, "code": exc.code, "detail": str(exc)[:300]}
    except (OSError, RuntimeError):
        return {**result, "code": "PACKAGE_UNREADABLE", "detail": "Could not inspect the package directory."}
    return {**result, "code": "OK"}


def load_cases(bundle):
    evidence = {}
    for name in ("contract.json", "cases.json"):
        raw = read_local_file(bundle, name)
        require(raw is not None, "SUITE_FILE_MISSING", f"{name} is missing.")
        evidence[name] = (raw, sha256(raw))
    require(decode(evidence["contract.json"][0], "contract.json") == CONTRACT,
            "CONTRACT_UNSUPPORTED", "Expected the Step 2 fixture contract v0.2.0.")
    cases = decode(evidence["cases.json"][0], "cases.json")
    require(type(cases) is list and 0 < len(cases) <= MAX_CASES, "CASES_INVALID",
            f"cases.json must contain between 1 and {MAX_CASES} cases.")
    names = set()
    for case in cases:
        require(type(case) is dict and case.keys() == {"package", "role", "expected"},
                "CASES_INVALID", "Each case must declare package, role, and expected.")
        name, role, code = case["package"], case["role"], case["expected"]
        require(isinstance(name, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name)
                and name not in names, "CASES_INVALID", "Package names must be unique local directory names.")
        require(isinstance(role, str) and role in PROFILES and isinstance(code, str)
                and re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", code),
                "CASES_INVALID", "Case role or expected code is invalid.")
        names.add(name)
    return cases, {name: evidence[name][1] for name in evidence}


def evaluate_bundle(bundle_dir):
    bundle = local_path(bundle_dir)
    require(bundle.is_dir(), "SUITE_MISSING", "Bundle directory is missing.")
    cases, inventory = load_cases(bundle)
    outcomes = []
    for case in cases:
        name = case["package"]
        observed = validate_package(bundle / name)
        inventory.update({f"{name}/{file}": digest for file, digest in observed.pop("file_sha256").items()})
        matches = case["expected"] == observed["code"] and observed["role"] in (None, case["role"])
        outcomes.append({"package": name, "expected_role": case["role"], "expected": case["expected"],
                         "observed": observed, "matched": matches})
    matches = sum(item["matched"] for item in outcomes)
    return {
        "result_schema_version": "1.0.0",
        "validator_version": VALIDATOR_VERSION,
        "scope": "local_json_fixture_contract",
        "input": {"contract_version": CONTRACT_VERSION, "inventory_sha256": sha256(json_bytes(inventory)),
                  "file_sha256": inventory},
        "parameters": {"max_file_bytes": MAX_BYTES, "max_cases": MAX_CASES, "device": "cpu",
                       "python": platform.python_version(), "implementation": platform.python_implementation(),
                       "timing_measured": False},
        "implementation_sha256": {
            Path(path).name: sha256(Path(path).read_bytes()) for path in (
                __file__, inspect_dummy_package.__file__, prepare_platform_fixtures.__file__)
        },
        "summary": {"cases": len(outcomes), "matched": matches, "all_matched": matches == len(outcomes),
                    "validated_rows": sum(item["observed"]["rows_checked"] or 0 for item in outcomes)},
        "cases": outcomes,
    }


def save_report(report, bundle_dir, output_dir):
    """Write a content-addressed local report without entering a prepared bundle."""
    bundle, output = local_path(bundle_dir), local_path(output_dir)
    prepared = APP_DIR / "data-local" / "step-2"
    require(output != bundle and bundle not in output.parents and output not in bundle.parents
            and output != prepared and prepared not in output.parents,
            "OUTPUT_OVERLAP", "Choose a separate results directory outside the prepared inputs.")
    raw = json_bytes(report)
    require(len(raw) <= MAX_BYTES, "REPORT_TOO_LARGE", "Report exceeds the local file limit.")
    digest = sha256(raw)
    destination = output / f"v{VALIDATOR_VERSION}-{digest}"
    filename = "report.json"
    if not destination.exists() and not destination.is_symlink():
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".step-3-", dir=output) as staging:
            stage = Path(staging)
            (stage / filename).write_bytes(raw)
            try:
                stage.rename(destination)
            except OSError:
                if not destination.exists():
                    raise
    require(destination.is_dir() and not destination.is_symlink() and destination.resolve() == destination,
            "UNSAFE_PATH", "Report directory must be a direct local directory.")
    require(read_local_file(destination, filename) == raw, "REPORT_CONFLICT",
            "Existing report bytes differ from the computed report.")
    return destination / filename, digest
