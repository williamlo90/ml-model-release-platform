"""Register immutable real-model packages in a project-local SQLite MLflow registry."""

import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from step4_preflight import ROOT, canonical, file_sha, make_plan, read_json, require, sha, verify_sources

VERSION = "step5-registry-v1"
MLFLOW_VERSION = "3.6.0"
BENCHMARK = "f21b7a2673274af2f670978d9a4aabb01ae87276dbad518b887ac6006958cb2c"
PLAN = "a5fd53aa421b24cd8f81d25ead4c4bcf01671843cd365cdfd92e444c3d730219"
STORE = ROOT / "data-local" / "step-5"
DB = STORE / "registry.sqlite"
ARTIFACTS = STORE / "artifacts"
NAMES = {"reranker": "p6-esci-bert-tiny", "fraud": "p6-fraud-lightgbm"}
EXPERIMENT = "project6-model-registration"
RECEIPT = STORE / "registration.json"


def git_record(directory):
    result = subprocess.run(["git", "-C", str(directory), "rev-parse", "--show-toplevel"],
                            capture_output=True, text=True)
    if result.returncode:
        return {"commit": None, "status": "unavailable", "reason": "Source directory is outside a Git repository."}
    commit = subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(directory), "status", "--porcelain"], text=True))
    return {"commit": commit, "status": "dirty" if dirty else "clean"}


def verify_evidence():
    raw = (ROOT / "data-local/step-4" / f"run-{BENCHMARK}" / "report.json").read_bytes()
    require(sha(raw) == BENCHMARK, "Step 4 report digest differs.")
    report = json.loads(raw)
    require(report["plan_sha256"] == PLAN and report["input_plan"] == make_plan(),
            "Step 4 sources, plan, or evaluator code changed.")
    config, paths, digest = verify_sources()
    require(report["config_sha256"] == digest and report["parameters"] == config["workloads"],
            "Step 4 configuration differs.")
    for role in NAMES:
        require(report[role]["gate"]["decision"] == "PASS"
                and all(report[role]["gate"]["checks"].values()), f"Step 4 {role} gate did not pass.")
    return report, config, paths, raw


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def schemas(role, config):
    text = {"type": "string", "minLength": 1}
    if role == "reranker":
        inputs = obj({"query": text, "titles": {"type": "array", "minItems": 1, "items": text}})
    else:
        features = obj({name: {"type": "integer", "minimum": 0}
                        for name in config["workloads"]["fraud"]["feature_columns"]})
        inputs = obj({"features": {"type": "array", "minItems": 1, "items": features}})
    output = obj({"scores": {"type": "array", "minItems": 1,
                             "items": {"type": "number", "minimum": 0, "maximum": 1}}})
    return {"schema_version": "1.0.0", "input": inputs, "output": output,
            "alignment": "One score per input item in input order.",
            "scope": "Query/title pairs" if role == "reranker" else "Named precomputed features in training order"}


def smoke_example(role, report, config, paths):
    saved = report["smoke"][role]
    if role == "reranker":
        from step4_cpu import read_rank_rows

        qid = saved["query_id"]
        baseline = read_rank_rows(paths["bm25_predictions"], ["example_id", "rank"], [qid])
        ids = [row["example_id"] for row in sorted(baseline, key=lambda row: row["rank"])[:2]]
        inputs = {row["example_id"]: row for row in read_rank_rows(
            paths["esci_candidates"], ["example_id", "query", "product_title"], [qid])}
        refs = {row["example_id"]: row["reranker_score"] for row in read_rank_rows(
            paths["bert_reference"], ["example_id", "reranker_score"], [qid])}
        request = {"query": inputs[ids[0]]["query"], "titles": [inputs[key]["product_title"] for key in ids]}
        reference = [refs[key] for key in ids]
        keys = {"query_id": qid, "example_ids": ids}
    else:
        from step4_preflight import fraud_test_inputs
        from step4_cpu import fraud_reference

        rows = {row[0]: row for row in fraud_test_inputs(paths, config["workloads"]["fraud"])}
        ids = saved["transaction_ids"]
        columns = config["workloads"]["fraud"]["feature_columns"]
        request = {"features": [dict(zip(columns, rows[key][3])) for key in ids]}
        refs = fraud_reference(paths["lgbm_reference"], "lightgbm")
        reference = [refs[key][2] for key in ids]
        keys = {"transaction_ids": ids}
    return {"input": request, "keys": keys, "step4_cpu_scores": saved["scores"],
            "training_reference_scores": reference, "cpu_atol": 1e-7,
            "source_atol": config["workloads"][role]["max_abs_parity_error"]}


def package_files(role, report, config, paths, benchmark_raw):
    report_key = "bert_report" if role == "reranker" else "lgbm_report"
    data_key = "esci_manifest" if role == "reranker" else "fraud_manifest"
    project = ROOT.parent / config["sources"][report_key]["path"].split("/")[0]
    source_code = (["step-4/train_reranker.py", "esci_bm25.py"] if role == "reranker"
                   else ["step4_experiment.py", "step3_baseline.py", "step2_preparation.py", "step2_artifacts.py"])
    upstream = paths[report_key]
    provenance = {
        "training_artifact_id": upstream.parent.name,
        "training_report_sha256": config["sources"][report_key]["sha256"],
        "training_report_path": config["sources"][report_key]["path"],
        "original_mlflow_training_run_id": None,
        "training_run_id_kind": "upstream artifact directory ID",
        "git": git_record(project),
        "observed_source_code_sha256": {name: file_sha(project / name) for name in source_code},
        "code_hash_scope": "Current local source snapshots; the upstream report does not attest these training-code hashes.",
        "step4_benchmark_sha256": BENCHMARK, "step4_plan_sha256": PLAN,
        "source_pins": config["sources"],
    }
    files = {
        "adapter.py": (ROOT / "registry_adapter.py").read_bytes(),
        "schemas.json": canonical(schemas(role, config)),
        "provenance.json": canonical(provenance),
        "evidence/step4_report.json": benchmark_raw,
        "evidence/training_report.json": upstream.read_bytes(),
        "evidence/data_manifest.json": paths[data_key].read_bytes(),
        "evidence/gate.json": canonical({"workload": role, "rules": config["workloads"][role],
                                         "observed": report[role]["gate"]}),
        "smoke.json": canonical(smoke_example(role, report, config, paths)),
        "step4_config.json": (ROOT / "step4_config.json").read_bytes(),
        "runtime.json": canonical({"model_runtime": report["runtime"]["packages"],
                                   "python": report["runtime"]["python"], "device": "cpu"}),
    }
    adapter_config = {"threads": config["threads"], **config["workloads"][role]}
    if role == "reranker":
        files.update({name: path.read_bytes() for name, path in paths.items() if name.startswith("checkpoint/")})
    else:
        files["lightgbm.txt"] = paths["lgbm_model"].read_bytes()
        adapter_config["rounds"] = read_json(paths["lgbm_report"])["selection"]["selected"]["rounds"]
    files["adapter_config.json"] = canonical(adapter_config)
    metadata = {"format": VERSION, "role": role, "model_name": NAMES[role],
                "files_sha256": {name: sha(raw) for name, raw in files.items()}}
    manifest = canonical(metadata)
    return {"role": role, "name": NAMES[role], "key": sha(manifest),
            "files": {**files, "package.json": manifest}, "provenance": provenance,
            "weight_sha256": config["sources"]["checkpoint/model.safetensors" if role == "reranker" else "lgbm_model"]["sha256"]}


def prepare_specs():
    if RECEIPT.is_file():
        return historical_specs()
    report, config, paths, raw = verify_evidence()
    return [package_files(role, report, config, paths, raw) for role in NAMES]


def historical_specs():
    """Review immutable registered evidence instead of resnapshotting current source code."""
    report, config, _, benchmark_raw = verify_evidence()
    receipt = read_json(RECEIPT)
    require(receipt["format"] == VERSION and len(receipt["models"]) == len(NAMES), "Receipt format differs.")
    c = client()
    specs = []
    with TemporaryDirectory(prefix="step5-history-", dir=STORE) as temp:
        for recorded in receipt["models"]:
            role = recorded["role"]
            require(role in NAMES and recorded["name"] == NAMES[role], "Unexpected registered role.")
            version = c.get_model_version(recorded["name"], recorded["version"])
            run = c.get_run(version.run_id)
            require(run.info.artifact_uri.startswith(ARTIFACTS.as_uri() + "/"), "Expected local artifacts.")
            destination = Path(temp) / role
            destination.mkdir()
            package = Path(c.download_artifacts(version.run_id, "package", str(destination))).resolve()
            from registry_adapter import verify_package
            metadata = verify_package(package, recorded["package_sha256"])
            require(metadata["format"] == VERSION and metadata["role"] == role
                    and metadata["model_name"] == NAMES[role], "Historical package identity differs.")
            files = {name: (package / name).read_bytes() for name in metadata["files_sha256"]}
            files["package.json"] = (package / "package.json").read_bytes()
            provenance = json.loads(files["provenance.json"])
            require(files["evidence/step4_report.json"] == benchmark_raw
                    and json.loads(files["step4_config.json"]) == config
                    and provenance["source_pins"] == config["sources"]
                    and provenance["step4_benchmark_sha256"] == BENCHMARK,
                    "Historical evidence differs from the frozen benchmark.")
            weight_file = "checkpoint/model.safetensors" if role == "reranker" else "lightgbm.txt"
            weight_sha = sha(files[weight_file])
            require(weight_sha == recorded["weight_sha256"], "Historical model weight differs.")
            spec = {"role": role, "name": NAMES[role], "key": recorded["package_sha256"],
                    "files": files, "provenance": provenance, "weight_sha256": weight_sha}
            require(registration_record(spec, version) == recorded, "Historical registration identity differs.")
            checked = destination / "checked"
            checked.mkdir()
            verify_download(c, spec, version, checked)
            specs.append(spec)
    require([spec["role"] for spec in specs] == list(NAMES), "Historical role order differs.")
    return specs


def client(create=False):
    require(importlib.metadata.version("mlflow-skinny") == MLFLOW_VERSION, "Use pinned mlflow-skinny==3.6.0.")
    os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    if create:
        STORE.mkdir(parents=True, exist_ok=True)
    else:
        require(DB.is_file() and RECEIPT.is_file(), "Create the local registrations before review mode.")
    from mlflow.tracking import MlflowClient

    uri = "sqlite:///" + DB.as_posix()
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


@contextlib.contextmanager
def registry_lock():
    STORE.mkdir(parents=True, exist_ok=True)
    with (STORE / ".registration.lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def expected_tags(spec):
    provenance = spec["provenance"]
    return {
        "p6.package_sha256": spec["key"], "p6.format": VERSION, "p6.role": spec["role"],
        "p6.model_name": spec["name"], "p6.weight_sha256": spec["weight_sha256"],
        "p6.upstream_artifact_id": provenance["training_artifact_id"],
        "p6.upstream_report_sha256": provenance["training_report_sha256"],
        "p6.source_commit": provenance["git"]["commit"] or "unavailable",
        "p6.step4_benchmark_sha256": BENCHMARK, "p6.step4_gate": "PASS",
    }


def require_tags(actual, expected):
    require(all(actual.get(key) == value for key, value in expected.items()),
            "Conflicting registry or run metadata; registration stopped.")


def version_list(c, name):
    versions, token = [], None
    while True:
        page = c.search_model_versions(f"name = '{name}'", max_results=100, page_token=token)
        versions.extend(page)
        token = page.token
        if not token:
            return versions


def run_list(c, experiment_id, key):
    from mlflow.entities import ViewType

    runs, token = [], None
    while True:
        page = c.search_runs([experiment_id], f"tags.p6_registration_key = '{key}'",
                             run_view_type=ViewType.ALL, max_results=100, page_token=token)
        runs.extend(page)
        token = page.token
        if not token:
            return runs


def artifact_entries(c, run_id, prefix):
    found = {}
    for item in c.list_artifacts(run_id, prefix):
        if item.is_dir:
            found.update(artifact_entries(c, run_id, item.path))
        else:
            found[item.path.removeprefix("package/")] = item.path
    return found


def verify_download(c, spec, version, temp):
    tags = expected_tags(spec)
    require_tags(version.tags, tags)
    require(str(version.status) == "READY" and str(version.current_stage) == "None",
            "Expected a ready model version without a promotion stage.")
    run = c.get_run(version.run_id)
    require_tags(run.data.tags, tags)
    require(run.info.status == "FINISHED", "Registration run is incomplete.")
    require(run.info.artifact_uri.startswith(ARTIFACTS.as_uri() + "/"), "Run artifacts must stay in local storage.")
    require(run.data.params.get("package_sha256") == spec["key"]
            and run.data.params.get("upstream_artifact_id") == spec["provenance"]["training_artifact_id"]
            and run.data.params.get("step4_benchmark_sha256") == BENCHMARK, "Run parameter readback differs.")
    benchmark = json.loads(spec["files"]["evidence/step4_report.json"])[spec["role"]]
    baseline, candidate = benchmark["baseline"], benchmark["candidate"]
    if spec["role"] == "fraud":
        baseline, candidate = baseline["recall"], candidate["recall"]
    expected_metrics = {"step4_baseline": baseline, "step4_candidate": candidate,
                        "step4_cpu_p95_ms": benchmark["latency"]["p95_ms"],
                        "step4_parity_max_abs": benchmark["parity"]["max_abs"]}
    require(all(run.data.metrics.get(key) == value for key, value in expected_metrics.items()),
            "Run metric readback differs.")
    expected_uri = run.info.artifact_uri.rstrip("/") + "/package"
    require(version.source in (expected_uri, f"runs:/{version.run_id}/package"), "Model artifact source differs.")
    download_uri = c.get_model_version_download_uri(spec["name"], version.version)
    require(download_uri in (expected_uri, f"runs:/{version.run_id}/package"), "Registry download URI differs.")
    package = Path(c.download_artifacts(version.run_id, "package", str(temp))).resolve()
    actual = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file()}
    require(actual.keys() == spec["files"].keys(), "Registered artifact inventory differs.")
    for name, path in actual.items():
        require(not path.is_symlink() and path.resolve() == path and path.read_bytes() == spec["files"][name],
                f"Registered artifact bytes differ: {name}.")
    return package


def upload_package(c, spec, run_id):
    existing = artifact_entries(c, run_id, "package")
    require(existing.keys() <= spec["files"].keys(), "Unexpected partial-run artifacts.")
    with TemporaryDirectory(prefix="step5-upload-", dir=STORE) as temporary:
        staging = Path(temporary)
        for name, raw in spec["files"].items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            if name in existing:
                with TemporaryDirectory(dir=STORE) as checked:
                    downloaded = Path(c.download_artifacts(run_id, existing[name], checked))
                    require(downloaded.read_bytes() == raw, f"Conflicting partial-run artifact: {name}.")
            else:
                parent = Path(name).parent.as_posix()
                c.log_artifact(run_id, str(path), "package" if parent == "." else f"package/{parent}")


def register_one(c, spec, experiment_id):
    from mlflow.exceptions import MlflowException

    tags = expected_tags(spec)
    try:
        c.get_registered_model(spec["name"])
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        c.create_registered_model(spec["name"], description="Local CPU model package with verified upstream and benchmark evidence.")
    all_versions = version_list(c, spec["name"])
    require(not any(v.tags.get("p6.step4_benchmark_sha256") == BENCHMARK
                    and v.tags.get("p6.package_sha256") != spec["key"] for v in all_versions),
            "Conflicting package metadata for this benchmark and model.")
    versions = [v for v in all_versions if v.tags.get("p6.package_sha256") == spec["key"]]
    require(len(versions) <= 1, "Duplicate matching versions found.")
    if versions:
        with TemporaryDirectory(dir=STORE) as temp:
            verify_download(c, spec, versions[0], temp)
        return versions[0]
    runs = run_list(c, experiment_id, spec["key"])
    require(len(runs) <= 1, "Duplicate matching registration runs found.")
    if runs:
        run = runs[0]
        require(run.info.lifecycle_stage == "active", "Matching registration run was deleted.")
        require_tags(run.data.tags, tags)
    else:
        run = c.create_run(experiment_id, tags={**tags, "p6_registration_key": spec["key"], "mlflow.runName": spec["name"]})
    run_id = run.info.run_id
    upload_package(c, spec, run_id)
    for key, value in {"package_sha256": spec["key"], "upstream_artifact_id": spec["provenance"]["training_artifact_id"],
                       "step4_benchmark_sha256": BENCHMARK}.items():
        current = c.get_run(run_id).data.params
        require(key not in current or current[key] == value, f"Run parameter conflict: {key}.")
        if key not in current:
            c.log_param(run_id, key, value)
    report = json.loads(spec["files"]["evidence/step4_report.json"])
    role = spec["role"]
    baseline, candidate = report[role]["baseline"], report[role]["candidate"]
    if role == "fraud":
        baseline, candidate = baseline["recall"], candidate["recall"]
    metrics = {"step4_baseline": baseline, "step4_candidate": candidate,
               "step4_cpu_p95_ms": report[role]["latency"]["p95_ms"],
               "step4_parity_max_abs": report[role]["parity"]["max_abs"]}
    current = c.get_run(run_id).data.metrics
    for key, value in metrics.items():
        require(key not in current or current[key] == value, f"Run metric conflict: {key}.")
        if key not in current:
            c.log_metric(run_id, key, value)
    c.set_terminated(run_id, "FINISHED")
    return c.create_model_version(spec["name"], f"runs:/{run_id}/package", run_id=run_id, tags=tags,
                                  description="Verified local CPU package; Step 4 paired gate passed.")


def registration_record(spec, version):
    return {"name": spec["name"], "role": spec["role"], "version": str(version.version),
            "run_id": version.run_id, "package_sha256": spec["key"], "weight_sha256": spec["weight_sha256"],
            "training_artifact_id": spec["provenance"]["training_artifact_id"],
            "training_report_sha256": spec["provenance"]["training_report_sha256"],
            "source_commit": spec["provenance"]["git"]["commit"],
            "benchmark_sha256": BENCHMARK, "gate": "PASS"}


def register(specs):
    with registry_lock():
        c = client(create=True)
        experiment = c.get_experiment_by_name(EXPERIMENT)
        if experiment is None:
            experiment_id = c.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS.as_uri())
        else:
            require(experiment.artifact_location == ARTIFACTS.as_uri() and experiment.lifecycle_stage == "active",
                    "Experiment artifact location or lifecycle differs.")
            experiment_id = experiment.experiment_id
        records = [registration_record(spec, register_one(c, spec, experiment_id)) for spec in specs]
        payload = canonical({"format": VERSION, "models": records})
        if RECEIPT.exists():
            require(RECEIPT.read_bytes() == payload, "Existing receipt differs; inspect registry metadata.")
        else:
            temporary = STORE / ".registration.pending"
            temporary.write_bytes(payload)
            temporary.replace(RECEIPT)
        return records


def review(specs, smoke=True):
    c = client()
    receipt = read_json(RECEIPT)
    require(receipt["format"] == VERSION and len(receipt["models"]) == len(specs), "Receipt format differs.")
    verified = []
    with TemporaryDirectory(prefix="step5-review-", dir=STORE) as temp:
        for spec, recorded in zip(specs, receipt["models"]):
            version = c.get_model_version(recorded["name"], recorded["version"])
            expected = registration_record(spec, version)
            require(recorded == expected, "Registry readback differs from the saved receipt.")
            require(not c.get_registered_model(spec["name"]).aliases, "Unexpected promotion alias.")
            folder = Path(temp) / spec["role"]
            folder.mkdir()
            package = verify_download(c, spec, version, folder)
            result = None
            if smoke:
                environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                               "PYTHONDONTWRITEBYTECODE": "1"}
                completed = subprocess.run(
                    [sys.executable, str(package / "adapter.py"), str(package),
                     "--manifest-sha256", spec["key"]],
                    cwd=package, env=environment, capture_output=True, text=True, encoding="utf-8",
                )
                require(completed.returncode == 0, f"Registry-loaded {spec['role']} smoke failed:\n{completed.stderr}")
                result = json.loads(completed.stdout)
            verified.append({**expected, "artifact_files": len(spec["files"]), "smoke": result})
    return verified


def save_verification(rows, qa=None):
    from importlib.metadata import distributions

    runtime = {dist.metadata["Name"]: dist.version for dist in distributions()}
    evidence = {"format": VERSION, "receipt_sha256": file_sha(RECEIPT), "models": rows,
                "registry_helper_sha256": file_sha(Path(__file__)), "runtime": runtime, "qa": qa}
    raw = canonical(evidence)
    folder = STORE / f"verification-{sha(raw)}"
    folder.mkdir(exist_ok=True)
    report = folder / "report.json"
    if report.exists():
        require(report.read_bytes() == raw, "Verification report conflict.")
    else:
        report.write_bytes(raw)
    return folder.name


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "review"))
    args = parser.parse_args()
    specs = prepare_specs()
    if args.mode == "register":
        register(specs)
    rows = review(specs)
    print(json.dumps(rows, indent=2))
    if args.mode == "register":
        print("Verification:", save_verification(rows))


if __name__ == "__main__":
    main()
