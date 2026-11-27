"""Integrate the pinned Project 2 raw-event feature engine with registry LightGBM."""

import csv
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import RLock
from itertools import groupby

import step5_registry as registry
from step4_preflight import ROOT, canonical, file_sha, require, sha

PROJECT = ROOT.parent / "Transaction Fraud Scoring"
UPSTREAM_REPORT = "4ade483452a96b469fe71c8fffd4cd99683b445fa8a62c336ec2f5d526407fd7"
STORE = ROOT / "data-local/step-6"
VERSION = "step6-serving-features-v1"


def verify_inputs():
    path = PROJECT / "outputs/step-6" / UPSTREAM_REPORT / "report.json"
    raw = path.read_bytes()
    require(sha(raw) == UPSTREAM_REPORT, "Project 2 feature report hash differs.")
    upstream = json.loads(raw)
    for name, digest in {**upstream["code_sha256"], **upstream["pinned_files"]}.items():
        require(file_sha(PROJECT / name) == digest, f"Pinned Project 2 input changed: {name}.")
    receipt = registry.RECEIPT.read_bytes()
    require(json.loads(receipt)["models"][1]["name"] == registry.NAMES["fraud"], "Unexpected fraud registry entry.")
    return upstream, {"upstream_report_sha256": UPSTREAM_REPORT,
                      "source_files_sha256": upstream["pinned_files"],
                      "source_code_sha256": upstream["code_sha256"],
                      "registry_receipt_sha256": sha(receipt),
                      "platform_code_sha256": {name: file_sha(ROOT / name)
                          for name in ("step6_fraud.py", "step5_registry.py", "registry_adapter.py")}}


def shared_engine():
    name = "p6_shared_transaction_features"
    spec = importlib.util.spec_from_file_location(name, PROJECT / "transaction_features.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_named_features(rows, expected):
    require(type(rows) is list and bool(rows), "FEATURE_INPUT_INVALID: expected nonempty feature rows.")
    for index, row in enumerate(rows):
        require(type(row) is dict and row.keys() == set(expected),
                f"FEATURE_NAMES_INVALID: row {index} has missing or unexpected features.")
        require(all(type(value) is int and value >= 0 for value in row.values()),
                f"FEATURE_VALUE_INVALID: row {index} requires nonnegative integers.")
    return [[row[name] for name in expected] for row in rows]


class FraudServingAdapter:
    def __init__(self, package, spec, engine, history_days):
        from registry_adapter import verify_package
        from lightgbm import Booster
        from datetime import timedelta

        verify_package(package, spec["key"])
        config = json.loads((package / "adapter_config.json").read_bytes())
        self.feature_names = config["feature_columns"]
        require(list(engine.FEATURE_COLUMNS) == self.feature_names, "FEATURE_ORDER_INVALID: shared/training order differs.")
        self.model = Booster(model_str=(package / "lightgbm.txt").read_text(encoding="utf-8"))
        require(self.model.feature_name() == self.feature_names and self.model.num_trees() == config["rounds"],
                "MODEL_CONTRACT_INVALID: registry feature order or tree count differs.")
        self.rounds, self.threads = config["rounds"], config["threads"]
        self.replay = engine.RawEventReplay(timedelta(days=history_days))
        self.lock = RLock()

    def score_features(self, rows):
        import numpy as np

        matrix = validate_named_features(rows, self.feature_names)
        scores = self.model.predict(np.asarray(matrix, dtype=np.int64), num_iteration=self.rounds,
                                    num_threads=self.threads).tolist()
        require(len(scores) == len(rows) and all(math.isfinite(score) and 0 <= score <= 1 for score in scores),
                "MODEL_OUTPUT_INVALID: expected one finite probability per feature row.")
        return scores

    def process_batch(self, raw_fields):
        with self.lock:
            vectors = self.replay.process_batch(raw_fields)
            if not vectors:
                return {}
            named = [dict(zip(self.feature_names, vector)) for vector in vectors.values()]
            scores = self.score_features(named)
            return {key: {"features": features, "score": score}
                    for key, features, score in zip(vectors, named, scores)}


def edge_checks(adapter):
    from datetime import datetime, timedelta

    def raw(identifier, at="2024-01-08T12:00:00", amount="1.00"):
        return {"TRANSACTION_ID": str(identifier), "CUSTOMER_ID": "1", "TERMINAL_ID": "1",
                "TX_DATETIME": at, "TX_AMOUNT": amount}
    first = adapter.process_batch([raw(1)])
    require(first[1]["features"] == dict(zip(adapter.feature_names, (100, 0, 0, 0, 0))),
            "Empty-history feature vector differs.")
    require(adapter.process_batch([raw(1)]) == first, "Retry changed the original result.")
    sample = first[1]["features"]
    ordered = adapter.score_features([sample])
    reordered = adapter.score_features([dict(reversed(list(sample.items())))])
    require(ordered == reordered, "Named feature reordering changed the score.")
    outcomes = {"empty_history": "PASS", "same_id_retry": "PASS", "named_key_reorder": "SAME_SCORE"}
    for label, request, expected in (
        ("missing_feature", [{k:v for k,v in sample.items() if k != adapter.feature_names[0]}], "FEATURE_NAMES_INVALID"),
        ("negative_feature", [{**sample, adapter.feature_names[0]: -1}], "FEATURE_VALUE_INVALID"),
    ):
        try:
            adapter.score_features(request)
        except ValueError as error:
            require(expected in str(error), "Unexpected feature failure diagnostic.")
            outcomes[label] = expected
        else:
            raise AssertionError(f"Expected failure: {label}.")
    for label, request, code in (
        ("conflicting_id", [raw(1, amount="2.00")], "CONFLICTING_TRANSACTION"),
        ("closed_timestamp", [raw(2)], "LATE_EVENT"),
        ("invalid_batch", [raw(2, at="2024-01-09T12:00:00"), raw(3, at="2024-01-09T12:00:00", amount="-1")], "INVALID_EVENT"),
    ):
        try:
            adapter.process_batch(request)
        except ValueError as error:
            require(getattr(error, "code", None) == code, f"Unexpected rejection for {label}.")
            outcomes[label] = code
        else:
            raise AssertionError(f"Expected failure: {label}.")
    expected = dict(zip(adapter.feature_names, (100, 1, 100, 1, 100)))
    require(adapter.process_batch([raw(2, at="2024-01-09T12:00:00")])[2]["features"] == expected,
            "Failed request mutated subsequent history.")
    outcomes["failed_batch_state_unchanged"] = "PASS"
    original_predict = adapter.model.predict
    def fail(*args, **kwargs):
        raise RuntimeError("Injected inference failure")
    adapter.model.predict = fail
    try:
        adapter.process_batch([raw(3, at="2024-01-10T12:00:00")])
    except RuntimeError as error:
        require(str(error) == "Injected inference failure", "Unexpected inference failure.")
    else:
        raise AssertionError("Expected inference failure.")
    finally:
        adapter.model.predict = original_predict
    result = adapter.process_batch([raw(3, at="2024-01-10T12:00:00")])
    require(result[3]["features"] == dict(zip(adapter.feature_names, (100, 2, 200, 2, 200))),
            "Retry after inference failure counted the event twice.")
    outcomes["inference_failure_same_id_retry"] = "PASS"
    return outcomes


def upstream_edges():
    result = subprocess.run([sys.executable, "-m", "unittest", "test_transaction_features", "-v"],
                            cwd=PROJECT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, encoding="utf-8")
    require(result.returncode == 0, "Shared adapter regressions failed:\n" + result.stderr)
    require("Ran 10 tests" in result.stderr and result.stderr.rstrip().endswith("OK"),
            "Unexpected upstream regression coverage.")
    return {"passed": 10, "command": "python -m unittest test_transaction_features -v",
            "log": result.stderr.replace(str(PROJECT), "Project 2")}


def replay(adapter, upstream):
    import numpy as np

    pinned = upstream["pinned_files"]
    raw_path = PROJECT / "data/step-2/handbook-120d/transactions.csv"
    manifest_path = PROJECT / ("outputs/step-2/" + upstream["export_parity"]["manifest_sha256"] + "/manifest.json")
    manifest = json.loads(manifest_path.read_bytes())
    export_path = manifest_path.with_name("features.csv")
    with export_path.open(encoding="utf-8", newline="") as stream:
        exported = {int(row["transaction_id"]): row for row in csv.DictReader(stream)}
    reference_path = registry.ROOT.parent / json.loads((registry.ROOT/"step4_config.json").read_bytes())["sources"]["lgbm_reference"]["path"]
    with reference_path.open(encoding="utf-8",newline="") as stream:
        references = {int(row["transaction_id"]):float(row["score"]) for row in csv.DictReader(stream)
                      if row["model"] == "lightgbm"}
    features = []
    served_scores = {}
    raw_count = batches = matched = 0
    split_counts = {key:0 for key in manifest["splits"] if key != "warmup"}
    example = None
    with raw_path.open(encoding="utf-8",newline="") as stream:
        for _, group in groupby(csv.DictReader(stream), key=lambda row: row["TX_DATETIME"]):
            batch = list(group)
            result = adapter.process_batch(batch)
            require(len(result) == len(batch), "Raw input contains duplicate IDs.")
            batches += 1
            raw_count += len(batch)
            for raw in batch:
                identifier = int(raw["TRANSACTION_ID"])
                observed = result[identifier]
                if identifier not in exported:
                    continue
                reference = exported[identifier]
                named = {name:int(reference[name]) for name in adapter.feature_names}
                require(observed["features"] == named, f"Feature mismatch at transaction {identifier}.")
                require(reference["event_at"].replace("T"," ") == raw["TX_DATETIME"].replace("T"," "),
                        f"Timestamp mismatch at transaction {identifier}.")
                period = manifest["splits"][reference["split"]]
                require(period["start"] <= reference["event_at"] < period["end_exclusive"]
                        and reference["label_available_at"] <= period["label_cutoff_inclusive"],
                        f"Supervised export cutoff differs at transaction {identifier}.")
                split_counts[reference["split"]] += 1
                matched += 1
                features.append((identifier, named))
                served_scores[identifier] = observed["score"]
                if example is None:
                    scoring_fields = {key:raw[key] for key in
                                      ("TRANSACTION_ID","TX_DATETIME","CUSTOMER_ID","TERMINAL_ID","TX_AMOUNT")}
                    example = {"raw":scoring_fields,**observed}
    require(raw_count == upstream["raw_replay"]["rows"] and batches == upstream["raw_replay"]["timestamp_batches"]
            and matched == len(exported) and split_counts == {name:desc["exported"] for name,desc in manifest["splits"].items()
                                                            if name != "warmup"}, "Replay coverage differs.")
    # A second prediction from the exact frozen training-export values tests every prepared row.
    frozen_scores = adapter.score_features([named for _,named in features])
    feature_errors = [abs(served_scores[key]-score) for (key,_),score in zip(features,frozen_scores)]
    require(max(feature_errors) <= 1e-10, "Raw-path and frozen-feature inference differ.")
    require(set(references) <= served_scores.keys(), "Held-out reference ID is missing.")
    errors = [abs(served_scores[key]-score) for key,score in references.items()]
    require(max(errors) <= 1e-10, "Registered inference differs from held-out scores.")
    return {"raw_events":raw_count, "timestamp_batches":batches, "exported_rows_matched":matched,
            "feature_mismatches":0, "split_rows":split_counts, "frozen_feature_score_rows":len(feature_errors),
            "frozen_feature_score_max_abs":max(feature_errors), "heldout_score_rows":len(errors),
            "heldout_score_max_abs":max(errors), "example":example,
            "prediction_sha256":sha(canonical([[key,served_scores[key]] for key,_ in features]))}


def run_full():
    upstream, pins = verify_inputs()
    specs = registry.prepare_specs()
    spec = next(item for item in specs if item["role"] == "fraud")
    engine = shared_engine()
    c = registry.client()
    version = c.get_model_version(spec["name"], "1")
    STORE.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".step6-model-",dir=STORE) as temp:
        package = registry.verify_download(c,spec,version,Path(temp))
        adapter = FraudServingAdapter(package,spec,engine,7)
        result = replay(adapter,upstream)
        edges = edge_checks(FraudServingAdapter(package,spec,engine,7))
        from types import SimpleNamespace
        wrong_order = SimpleNamespace(FEATURE_COLUMNS=tuple(reversed(engine.FEATURE_COLUMNS)))
        try:
            FraudServingAdapter(package,spec,wrong_order,7)
        except ValueError as error:
            require("FEATURE_ORDER_INVALID" in str(error), "Unexpected configured-order diagnostic.")
            edges["configured_feature_order"] = "FEATURE_ORDER_INVALID"
        else:
            raise AssertionError("Wrong configured feature order was accepted.")
        shared = upstream_edges()
    require(verify_inputs()[1] == pins, "Source or code changed during replay.")
    report = {"version":VERSION,"scope":"synthetic event-time replay with precomputed-label export cutoffs",
              "pins":pins,"feature_columns":list(engine.FEATURE_COLUMNS),"contract":upstream["contract"],
              "history_days":7,"warmup":"Replay all raw events from source start, including immature and non-exported events.",
              "label_delay_days":7,"split_cutoffs":upstream["export_parity"]["splits"],
              "registry":{"name":spec["name"],"version":"1","run_id":version.run_id,
                          "package_sha256":spec["key"],"weight_sha256":spec["weight_sha256"]},
              "replay":result,"platform_edges":edges,"shared_edges":shared,
              "runtime":{"python":platform.python_version(),"numpy":importlib_version("numpy"),
                         "lightgbm":importlib_version("lightgbm"),"threads":2},
              "inference_failure_policy":"Feature commit survives model failure; retry identical scoring fields to reuse the cached vector.",
              "source_commit":None,"source_code_version":UPSTREAM_REPORT}
    raw=canonical(report)
    destination=STORE/sha(raw)
    destination.mkdir(exist_ok=True)
    path=destination/"report.json"
    if path.exists():
        require(path.read_bytes()==raw,"Saved report content differs.")
    else:
        pending=destination/".report.pending"
        pending.write_bytes(raw)
        pending.replace(path)
    return destination.name,report


def importlib_version(name):
    from importlib.metadata import version
    return version(name)


def review(digest):
    path=STORE/digest/"report.json"
    raw=path.read_bytes()
    require(sha(raw)==digest,"Step 6 report checksum differs.")
    report=json.loads(raw)
    require(report["version"]==VERSION and report["pins"]==verify_inputs()[1],"Step 6 sources or code changed.")
    specs=registry.prepare_specs()
    spec=next(item for item in specs if item["role"]=="fraud")
    require(report["registry"]["package_sha256"]==spec["key"],"Registered package differs.")
    # Readback checks all bytes and tags without loading model weights in review mode.
    registry.review(specs,smoke=False)
    return report


def main():
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("replay","review"))
    parser.add_argument("--report")
    args=parser.parse_args()
    if args.mode=="replay":
        digest,report=run_full()
    else:
        require(bool(args.report),"Supply the saved report digest.")
        digest,report=args.report,review(args.report)
    print("Report:",digest)
    print(json.dumps(report["replay"],indent=2))
    print("Platform edges:",report["platform_edges"])
    print("Shared edge tests:",report["shared_edges"]["passed"])


if __name__=="__main__":
    main()
