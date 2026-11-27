"""CPU adapters and paired replay for the reviewed Step 4 plan."""

import csv
import math
import os
import platform
from time import perf_counter_ns

from step4_preflight import (
    canonical, file_sha, fraud_test_inputs, make_plan, package_versions, read_json,
    require, sha, verify_sources,
)

RANK_LATENCY_SCOPE = "One fixed query: tokenize and score its BM25 head on CPU and sort the head."
FRAUD_LATENCY_SCOPE = "One fixed precomputed feature row: build the ordered matrix and predict on CPU."


def validate_scores(scores, expected_count):
    require(len(scores) == expected_count and all(math.isfinite(score) and 0 <= score <= 1 for score in scores),
            "Adapter output must contain one finite score in [0, 1] per input.")
    return scores


class BertCPU:
    def __init__(self, paths, config):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from transformers import BertForSequenceClassification, BertTokenizerFast

        torch.set_num_threads(config["threads"])
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.torch = torch
        cfg = config["workloads"]["reranker"]
        checkpoint = paths["checkpoint/model.safetensors"].parent
        for name, path in paths.items():
            if name.startswith("checkpoint/"):
                require(file_sha(path) == config["sources"][name]["sha256"], f"Checkpoint changed: {name}.")
        self.tokenizer = BertTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
        model, load_info = BertForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True, output_loading_info=True,
        )
        require(not any(load_info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
                "Checkpoint loading did not match BertForSequenceClassification.")
        require([model.config.id2label[index] for index in range(4)] == cfg["labels"], "Checkpoint label order differs.")
        self.model = model.to(device="cpu", dtype=torch.float32).eval()
        self.gains = torch.tensor(cfg["gains"], dtype=torch.float32)
        self.max_length = cfg["max_length"]

    def predict(self, query, titles):
        require(isinstance(query, str) and bool(query.strip()) and bool(titles)
                and all(isinstance(title, str) and title.strip() for title in titles), "Invalid BERT query/title input.")
        encoded = self.tokenizer([query] * len(titles), titles, truncation=True, padding="max_length",
                                 max_length=self.max_length, return_tensors="pt")
        with self.torch.inference_mode():
            scores = (self.model(**encoded).logits.float().softmax(dim=-1) @ self.gains).tolist()
        return validate_scores(scores, len(titles))


def fraud_matrix(rows, feature_names):
    import numpy as np

    require(bool(rows) and all(len(row) == len(feature_names) for row in rows), "Invalid fraud feature width.")
    matrix = np.asarray(rows)
    require(matrix.dtype.kind in "iu" and bool((matrix >= 0).all()),
            "Fraud features must be nonnegative integers in the training column order.")
    return matrix.astype(np.int64, copy=False)


class LightGBMCPU:
    def __init__(self, paths, config):
        from lightgbm import Booster

        model = paths["lgbm_model"].read_bytes()
        require(sha(model) == config["sources"]["lgbm_model"]["sha256"], "LightGBM model changed.")
        report = read_json(paths["lgbm_report"])
        self.rounds = report["selection"]["selected"]["rounds"]
        self.threads = config["threads"]
        self.features = config["workloads"]["fraud"]["feature_columns"]
        self.model = Booster(model_str=model.decode("utf-8"))
        require(self.model.feature_name() == self.features and self.model.num_trees() == self.rounds,
                "LightGBM feature names or tree count differ from the training report.")

    def predict(self, rows):
        matrix = fraud_matrix(rows, self.features)
        scores = self.model.predict(matrix, num_iteration=self.rounds, num_threads=self.threads).tolist()
        return validate_scores(scores, len(rows))


def read_rank_rows(path, columns, query_ids):
    from pyarrow.parquet import read_table

    return read_table(path, columns=columns, filters=[
        ("split", "=", "test"), ("query_id", "in", query_ids),
    ]).to_pylist()


def ranking_inputs(paths, fixture, top_k):
    counts = dict(zip(fixture["query_ids"], fixture["candidate_counts"]))
    counts[fixture["latency_query_id"]] = fixture["latency_candidate_count"]
    ids = list(counts)
    key_cols = ["query_id", "example_id"]
    groups = {key: {} for key in ids}
    for row in read_rank_rows(paths["esci_candidates"], key_cols + ["query", "product_title", "esci_label"], ids):
        group = groups[row["query_id"]]
        require(row["example_id"] not in group, "Duplicate ESCI candidate ID.")
        group[row["example_id"]] = row
    baseline = {key: {} for key in ids}
    for row in read_rank_rows(paths["bm25_predictions"], key_cols + ["rank", "bm25_score"], ids):
        group = baseline[row["query_id"]]
        require(row["example_id"] not in group, "Duplicate BM25 candidate ID.")
        group[row["example_id"]] = row
    reference = {key: {} for key in ids}
    for row in read_rank_rows(paths["bert_reference"], key_cols + ["rank", "bm25_score", "reranker_score"], ids):
        group = reference[row["query_id"]]
        require(row["example_id"] not in group, "Duplicate checkpoint reference candidate ID.")
        group[row["example_id"]] = row

    prepared = {}
    for query_id, count in counts.items():
        source, base, stored = (view[query_id] for view in (groups, baseline, reference))
        require(source.keys() == base.keys() == stored.keys() and len(source) == count,
                f"ESCI/BM25/reference candidate mismatch for query {query_id}.")
        base_ids = sorted(base, key=lambda key: base[key]["rank"])
        head_ids = set(base_ids[:top_k])
        require([base[key]["rank"] for key in base_ids] == list(range(1, count + 1))
                and sorted(row["rank"] for row in stored.values()) == list(range(1, count + 1)),
                f"Noncontiguous ranks for query {query_id}.")
        require(all(math.isclose(base[key]["bm25_score"], stored[key]["bm25_score"], rel_tol=0, abs_tol=1e-12)
                    for key in base_ids)
                and {key for key, row in stored.items() if row["reranker_score"] is not None} == head_ids,
                f"Checkpoint reference BM25 scores or scored head differ for query {query_id}.")
        rows = [source[key] for key in base_ids]
        require(len({row["query"] for row in rows}) == 1, f"Mixed query texts for query {query_id}.")
        prepared[query_id] = (rows, stored)
    return prepared


def fraud_reference(path, model=None):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test" or (model is not None and row["model"] != model):
                continue
            key = int(row["transaction_id"])
            require(key not in rows, "Duplicate transaction ID in reference scores.")
            rows[key] = (row["event_at"], int(row["target"]), float(row["score"]))
    validate_scores([row[2] for row in rows.values()], len(rows))
    return rows


def fraud_references(paths, rows):
    baseline = fraud_reference(paths["lr_reference"])
    from_step4 = fraud_reference(paths["lgbm_reference"], "logistic_regression")
    candidate = fraud_reference(paths["lgbm_reference"], "lightgbm")
    population = {row[0]: row[1:3] for row in rows}
    require(population.keys() == baseline.keys() == from_step4.keys() == candidate.keys()
            and baseline == from_step4, "Fraud baseline and candidate populations differ.")
    require(all(baseline[key][:2] == candidate[key][:2] == value for key, value in population.items()),
            "Fraud held-out timestamps or labels differ from the feature manifest population.")
    return baseline, candidate


def ndcg(gains):
    discounts = [1 / math.log2(index + 2) for index in range(10)]
    ideal = math.fsum(gain * weight for gain, weight in zip(sorted(gains, reverse=True), discounts))
    actual = math.fsum(gain * weight for gain, weight in zip(gains, discounts))
    return actual / ideal if ideal else 0.0


def recall_at_budget(rows, score_by_id, budget):
    days = {}
    for key, timestamp, target, _ in rows:
        days.setdefault(timestamp[:10], []).append((key, target))
    positives = sum(row[2] for row in rows)
    require(positives > 0, "Recall requires at least one positive in the scored population.")
    caught = selected = 0
    for pairs in days.values():
        queue = sorted(pairs, key=lambda pair: (-score_by_id[pair[0]], pair[0]))[:budget]
        caught += sum(target for _, target in queue)
        selected += len(queue)
    return {"recall": caught / positives, "caught": caught, "positives": positives,
            "reviewed": selected, "days": len(days)}


def p95(values):
    require(bool(values), "p95 requires observations.")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def parity(actual, reference):
    require(len(actual) == len(reference) and bool(actual), "Parity samples are not aligned.")
    errors = [abs(left - right) for left, right in zip(actual, reference)]
    return {"rows": len(errors), "max_abs": max(errors), "mean_abs": math.fsum(errors) / len(errors),
            "p95_abs": p95(errors)}


def latency(predict, warmup, samples, scope):
    for _ in range(warmup):
        predict()
    durations = []
    for _ in range(samples):
        start = perf_counter_ns()
        predict()
        durations.append((perf_counter_ns() - start) / 1_000_000)
    return {"p95_ms": p95(durations), "warmup": warmup, "samples_ms": durations, "scope": scope}


def assess_gate(baseline, candidate, drift, p95_ms, cfg):
    values = (baseline, candidate, drift, p95_ms)
    require(all(math.isfinite(value) for value in values) and 0 <= baseline <= 1 and 0 <= candidate <= 1
            and drift >= 0 and p95_ms >= 0, "Invalid evaluation evidence.")
    checks = {"quality": candidate - baseline >= cfg["min_delta"], "latency": p95_ms <= cfg["max_p95_ms"],
              "parity": drift <= cfg["max_abs_parity_error"]}
    return {"evidence_status": "VALID", "decision": "PASS" if all(checks.values()) else "FAIL",
            "checks": checks, "delta": candidate - baseline}


def rank_order(pairs, scores):
    head = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    return [pairs[index] for index in head] + pairs[len(scores):]


def score_query(model, pairs, limit):
    head = pairs[:limit]
    scores = model.predict(head[0]["query"], [row["product_title"] for row in head])
    return scores, rank_order(pairs, scores)


def replay_ranking(model, fixtures, plan, cfg):
    actual, saved, predictions, per_query = [], [], [], []
    gains = dict(zip(cfg["labels"], cfg["gains"]))
    for query in plan["query_ids"]:
        candidates, stored = fixtures[query]
        scores, ranked = score_query(model, candidates, cfg["top_k"])
        baseline_ndcg = ndcg([gains[row["esci_label"]] for row in candidates])
        candidate_ndcg = ndcg([gains[row["esci_label"]] for row in ranked])
        gpu_top = {key for key, row in stored.items() if row["rank"] <= 10}
        cpu_top = {row["example_id"] for row in ranked[:10]}
        per_query.append({"query_id": query, "bm25_ndcg": baseline_ndcg, "cpu_ndcg": candidate_ndcg,
                          "cpu_gpu_top10_overlap": len(cpu_top & gpu_top) / len(cpu_top)})
        for row, score in zip(candidates, scores):
            target = float(stored[row["example_id"]]["reranker_score"])
            actual.append(score)
            saved.append(target)
            predictions.append({"query_id": query, "example_id": row["example_id"], "cpu": score, "reference_fp16": target})
    timing_pairs, _ = fixtures[plan["latency_query_id"]]
    timing = latency(lambda: score_query(model, timing_pairs, cfg["top_k"]),
                     cfg["warmup"], cfg["latency_samples"], RANK_LATENCY_SCOPE)
    timing["query_id"] = plan["latency_query_id"]
    timing["scored_pairs_per_request"] = min(len(timing_pairs), cfg["top_k"])
    diffs = parity(actual, saved)
    bm25 = math.fsum(row["bm25_ndcg"] for row in per_query) / len(per_query)
    cpu = math.fsum(row["cpu_ndcg"] for row in per_query) / len(per_query)
    return {"baseline": bm25, "candidate": cpu, "parity": diffs, "latency": timing,
            "gate": assess_gate(bm25, cpu, diffs["max_abs"], timing["p95_ms"], cfg),
            "queries": per_query, "predictions": predictions}


def replay_fraud(model, rows, references, plan, cfg):
    ids = [row[0] for row in rows]
    inputs = [row[3] for row in rows]
    baseline, stored_candidate = references
    scores = model.predict(inputs)
    scores_by_id = dict(zip(ids, scores))
    reference_scores = [stored_candidate[key][2] for key in ids]
    baseline_scores = {key: baseline[key][2] for key in ids}
    base = recall_at_budget(rows, baseline_scores, cfg["daily_budget"])
    candidate = recall_at_budget(rows, scores_by_id, cfg["daily_budget"])
    fixed = [inputs[ids.index(plan["latency_transaction_id"])]]
    timing = latency(lambda: model.predict(fixed), cfg["warmup"], cfg["latency_samples"], FRAUD_LATENCY_SCOPE)
    timing["transaction_id"] = plan["latency_transaction_id"]
    diffs = parity(scores, reference_scores)
    return {"baseline": base, "candidate": candidate, "parity": diffs, "latency": timing,
            "gate": assess_gate(base["recall"], candidate["recall"], diffs["max_abs"], timing["p95_ms"], cfg),
            "predictions": [{"transaction_id": key, "cpu": score, "reference": reference, "logistic": baseline_scores[key]}
                            for key, score, reference in zip(ids, scores, reference_scores)]}


def cpu_name():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def run_benchmark(expected_plan_sha256):
    require(bool(expected_plan_sha256), "Supply the expected preflight plan SHA-256.")
    plan = make_plan()
    plan_sha = sha(canonical(plan))
    require(expected_plan_sha256 == plan_sha,
            "Preflight plan digest differs: inputs, configuration, or code changed.")
    runtime = package_versions()
    missing = [name for name, version in runtime.items() if version is None]
    require(not missing, f"Missing CPU benchmark dependencies: {', '.join(missing)}.")
    config, paths, config_sha = verify_sources()
    require(config_sha == plan["config_sha256"], "Configuration changed after preflight.")
    rank_cfg, fraud_cfg = (config["workloads"][name] for name in ("reranker", "fraud"))
    pairs = ranking_inputs(paths, plan["reranker"], rank_cfg["top_k"])
    rows = fraud_test_inputs(paths, fraud_cfg)
    refs = fraud_references(paths, rows)

    bert, lgbm = BertCPU(paths, config), LightGBMCPU(paths, config)
    smoke_rows = [row for row in rows if row[0] in plan["fraud"]["smoke_transaction_ids"]]
    matrix = fraud_matrix([row[3] for row in smoke_rows], fraud_cfg["feature_columns"])
    require(matrix.tolist() == [list(row[3]) for row in smoke_rows], "Feature adapter changed training-export values.")
    qid = plan["reranker"]["smoke_query_id"]
    smoke_pairs = pairs[qid][0][:2]
    smoke_ranking = bert.predict(smoke_pairs[0]["query"], [row["product_title"] for row in smoke_pairs])
    smoke_fraud = lgbm.predict([row[3] for row in smoke_rows])
    return {"version": config["version"], "plan_sha256": plan_sha, "config_sha256": config_sha,
            "input_plan": plan, "parameters": config["workloads"],
            "runtime": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "os": platform.system(),
                        "python": platform.python_version(), "threads": config["threads"], "packages": runtime,
                        "bert_intraop_threads": bert.torch.get_num_threads(),
                        "bert_interop_threads": bert.torch.get_num_interop_threads(),
                        "tokenizers_parallelism": False},
            "smoke": {"reranker": {"query_id": qid, "scores": smoke_ranking},
                      "fraud": {"transaction_ids": [row[0] for row in smoke_rows], "scores": smoke_fraud,
                                "feature_columns": fraud_cfg["feature_columns"], "matrix_matches_export": True}},
            "reranker": replay_ranking(bert, pairs, plan["reranker"], rank_cfg),
            "fraud": replay_fraud(lgbm, rows, refs, plan["fraud"], fraud_cfg)}


def run_preflight():
    """Check source joins and exercise the gate with synthetic numbers, without loading a model."""
    plan = make_plan()
    config, paths, config_sha = verify_sources()
    require(config_sha == plan["config_sha256"], "Configuration changed during preflight.")
    rank_cfg, fraud_cfg = (config["workloads"][name] for name in ("reranker", "fraud"))
    rank = plan["reranker"]
    pairs = ranking_inputs(paths, rank, rank_cfg["top_k"])
    rows = fraud_test_inputs(paths, fraud_cfg)
    fraud_references(paths, rows)
    features = [row[3] for row in rows[:2]]
    compatible = fraud_matrix(features, fraud_cfg["feature_columns"]).tolist() == [list(row) for row in features]
    require(compatible, "Feature matrix changed the source training-column values.")
    try:
        fraud_matrix([(1, 2)], fraud_cfg["feature_columns"])
    except ValueError:
        malformed = "FORMAT_REJECTED"
    else:
        raise AssertionError("Malformed feature width was accepted.")
    pass_control = assess_gate(0.50, 0.50, 0.0, 1.0, rank_cfg)
    negative = assess_gate(0.50, 0.49, 0.0, 1.0, rank_cfg)
    require(pass_control["decision"] == "PASS" and negative["decision"] == "FAIL"
            and negative["checks"] == {"quality": False, "latency": True, "parity": True},
            "Synthetic gate controls did not match the predeclared rules.")
    require(rank_order([1, 2, 3, 4], [0.1, 0.2]) == [2, 1, 3, 4], "Rerank tail changed.")
    return {
        "plan_sha256": sha(canonical(plan)), "plan": plan,
        "checks": {
            "reranker_joined_queries_including_latency": len(pairs),
            "reranker_quality_candidate_rows": sum(rank["candidate_counts"]),
            "reranker_quality_scored_pairs": sum(min(count, rank_cfg["top_k"]) for count in rank["candidate_counts"]),
            "fraud_joined_test_rows": len(rows), "fraud_feature_smoke_rows": len(features),
            "fraud_training_column_matrix_matches": compatible,
            "synthetic_gate_pass": pass_control, "synthetic_gate_regression": negative,
            "malformed_feature_fixture": malformed, "loaded_models": False,
        },
    }


def main():
    import argparse
    from step4_preflight import save_record

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("preflight", help="Verify inputs and save the replay plan.")
    benchmark = stages.add_parser("benchmark", help="Run the pinned local CPU replay.")
    benchmark.add_argument("--plan-sha256", required=True, help="Expected preflight plan digest.")
    args = parser.parse_args()
    if args.stage == "preflight":
        record = run_preflight()
        print("Preflight record:", save_record("preflight", record))
        print("Plan SHA-256:", record["plan_sha256"])
    else:
        report = run_benchmark(args.plan_sha256)
        print("Run SHA-256:", save_record("run", report))


if __name__ == "__main__":
    main()
