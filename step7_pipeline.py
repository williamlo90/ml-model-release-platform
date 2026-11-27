"""Build and check pinned local candidates; gate failures return nonzero."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import step5_registry as registry
from step4_preflight import ROOT, canonical, file_sha, require, sha

STORE = ROOT / "data-local/step-7"
PIPELINE = ROOT / "pipeline"
CONFIG_PATH = PIPELINE / "config.json"
DOCKER_WINDOWS = Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe")


class Blocked(ValueError):
    def __init__(self, code, message, exit_code=2):
        super().__init__(message)
        self.code, self.exit_code = code, exit_code


def docker():
    binary = shutil.which("docker")
    if binary:
        return binary
    require(DOCKER_WINDOWS.is_file(), "Docker CLI was not found.")
    return str(DOCKER_WINDOWS)


def command(args, stdin=None):
    return subprocess.run([docker(), *args], input=stdin, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def json_output(result):
    for line in reversed(result.stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if type(value) is dict:
            return value
    raise ValueError("Container did not return JSON:\n" + result.stdout + result.stderr)


def load_config():
    config = json.loads(CONFIG_PATH.read_bytes())
    require(config["version"] == "step7-local-cpu-v1" and "@sha256:" in config["base_image"],
            "Unsupported pipeline configuration or unpinned base image.")
    lock = json.loads((PIPELINE / "dependencies.json").read_bytes())
    require(config["base_image"] == lock["base_image"], "Base image differs from dependency staging.")
    for name, digest in lock["files_sha256"].items():
        require(file_sha(STORE / "dependencies" / name) == digest, f"Dependency bytes differ: {name}.")
    require(file_sha(PIPELINE / "requirements.lock") == lock["requirements_sha256"], "Dependency lock changed.")
    return config, lock


def source_snapshot(role):
    files = {"container_check.py": (PIPELINE/"container_check.py").read_bytes(),
             "Dockerfile":(PIPELINE/"Dockerfile").read_bytes(),
             "runner.py":Path(__file__).read_bytes(),
             "workflow.yml":(ROOT/".github/workflows/candidate.yml").read_bytes(),
             "stage_dependencies.py":(PIPELINE/"stage_dependencies.py").read_bytes()}
    if role=="fraud":
        path=ROOT.parent/"Transaction Fraud Scoring/transaction_features.py"
        files["transaction_features.py"]=path.read_bytes()
    return files


def candidate_identity(config, role, spec, snapshot, lock):
    cfg=config["workloads"][role]
    return {"pipeline_version":config["version"],"role":role,"model_name":spec["name"],
            "model_version":cfg["model_version"],"run_id":cfg["run_id"],
            "package_sha256":spec["key"],"base_image":config["base_image"],
            "source_sha256":{name:sha(raw) for name,raw in snapshot.items()},
            "requirements_sha256":lock["requirements_sha256"],
            "dependency_manifest_sha256":file_sha(PIPELINE/"dependencies.json"),
            "config_sha256":file_sha(CONFIG_PATH)}


def verify_candidate(config, role, spec, snapshot):
    cfg=config["workloads"][role]
    require(cfg["model_name"] == spec["name"], "Configured model name differs.")
    if spec["key"] != cfg["package_sha256"]:
        raise Blocked("PACKAGE_PIN_MISMATCH", "Configured package digest differs from registered version.")
    receipt=json.loads(registry.RECEIPT.read_bytes())
    record=next(row for row in receipt["models"] if row["role"]==role)
    require(record["version"]==cfg["model_version"] and record["run_id"]==cfg["run_id"]
            and record["package_sha256"]==spec["key"], "Configured model version or run differs.")
    require(sha(spec["files"]["package.json"])==spec["key"], "Package manifest differs.")
    metadata=json.loads(spec["files"]["package.json"])
    require(metadata["files_sha256"]=={name:sha(raw) for name,raw in spec["files"].items() if name!="package.json"},
            "Package file inventory differs.")
    provenance=json.loads(spec["files"]["provenance.json"])
    require(provenance["training_artifact_id"]==record["training_artifact_id"]
            and provenance["training_report_sha256"]==record["training_report_sha256"],
            "Training identity differs.")
    if role=="fraud" and sha(snapshot["transaction_features.py"])!=cfg["feature_source_sha256"]:
        raise Blocked("FEATURE_SOURCE_CHANGED", "Feature code needs new parity evidence and candidate provenance.")
    if role=="fraud":
        digest=cfg["feature_parity_report_sha256"]
        raw=(ROOT/"data-local/step-6"/digest/"report.json").read_bytes()
        require(sha(raw)==digest,"Frozen feature parity report differs.")
        parity=json.loads(raw)
        require(parity["pins"]["source_code_sha256"]["transaction_features.py"]==cfg["feature_source_sha256"]
                and parity["registry"]["package_sha256"]==spec["key"]
                and parity["replay"]["feature_mismatches"]==0
                and parity["replay"]["heldout_score_max_abs"]<=1e-10,"Feature snapshot lacks matching parity evidence.")
    return record


def frozen_gate(config, role, spec, strict=False):
    raw=spec["files"]["evidence/step4_report.json"]
    require(sha(raw)==registry.BENCHMARK, "Frozen benchmark hash differs.")
    report=json.loads(raw)
    require(report["plan_sha256"]==registry.PLAN, "Frozen benchmark plan differs.")
    config4=json.loads(spec["files"]["step4_config.json"])
    require(sha(spec["files"]["step4_config.json"])==report["config_sha256"]
            and report["input_plan"]["sources"]==config4["sources"], "Frozen benchmark input binding differs.")
    weight="checkpoint/model.safetensors" if role=="reranker" else "lgbm_model"
    expected=config4["sources"][weight]["sha256"]
    require(expected==spec["weight_sha256"], "Frozen benchmark model weight binding differs.")
    evidence=report[role]
    policy=copy.deepcopy(config["workloads"][role]["policy"])
    require(policy==config4["workloads"][role], "Default regression policy differs from frozen Step 4.")
    if strict:
        policy["min_delta"]=config["negative_policy"]["min_delta"]
    base,candidate=evidence["baseline"],evidence["candidate"]
    if role=="fraud":
        base,candidate=base["recall"],candidate["recall"]
    predictions=evidence["predictions"]
    refkey="reference_fp16" if role=="reranker" else "reference"
    drift=max(abs(row["cpu"]-row[refkey]) for row in predictions)
    times=sorted(evidence["latency"]["samples_ms"])
    p95=times[math.ceil(0.95*len(times))-1]
    require(drift==evidence["parity"]["max_abs"] and p95==evidence["latency"]["p95_ms"],
            "Frozen parity or p95 summary differs from numeric evidence.")
    require(all(math.isfinite(value) for value in (base,candidate,drift,p95)), "Non-finite frozen evidence.")
    checks={"quality":candidate-base>=policy["min_delta"],"parity":drift<=policy["max_abs_parity_error"],
            "latency":p95<=policy["max_p95_ms"]}
    return {"evidence_sha256":registry.BENCHMARK,"policy_version":config["negative_policy"]["version"] if strict else "step4-frozen-v1",
            "policy_sha256":sha(canonical(policy)), "thresholds":policy,"baseline":base,"candidate":candidate,
            "delta":candidate-base,"max_abs_drift":drift,"p95_ms":p95,"checks":checks,
            "decision":"PASS" if all(checks.values()) else "FAIL",
            "scope":"Frozen Step 4 regression replay and fixed-input Windows CPU microbenchmark."}


def stage_context(identity, key, spec, snapshot, lock):
    context=STORE/"contexts"/key
    files={**{f"model/{name}":raw for name,raw in spec["files"].items()},
           "container_check.py":snapshot["container_check.py"],"Dockerfile":snapshot["Dockerfile"],
           "requirements.lock":(PIPELINE/"requirements.lock").read_bytes(),
           **{f"source/{name}":raw for name,raw in snapshot.items()}}
    app_hashes={name:sha(raw) for name,raw in files.items() if name!="Dockerfile"}
    metadata={**identity,"candidate_sha256":key,"files_sha256":app_hashes,
              "feature_source_sha256":identity["source_sha256"].get("transaction_features.py"),
              "runtime_packages":list(lock["versions"])}
    files["candidate.json"]=canonical(metadata)
    if not context.exists():
        context.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(prefix=".context-",dir=context.parent) as temporary:
            staged=Path(temporary)
            for name,raw in files.items():
                path=staged/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(raw)
            for name in lock["files_sha256"]:
                target=staged/name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(STORE/"dependencies"/name,target)
            staged.rename(context)
    expected={**{name:sha(raw) for name,raw in files.items()},**lock["files_sha256"]}
    actual={path.relative_to(context).as_posix():file_sha(path) for path in context.rglob("*") if path.is_file()}
    require(actual==expected,"Build context bytes differ.")
    return context,expected


def build(config, identity, key, context, work):
    iidfile=work/"image-id.txt"
    result=command(["build","--platform","linux/amd64","--network","none","--provenance=false",
                    "--build-arg",f"BASE_IMAGE={config['base_image']}",
                    "--build-arg",f"CANDIDATE_SHA256={key}",
                    "--build-arg",f"MODEL_NAME={identity['model_name']}",
                    "--build-arg",f"MODEL_VERSION={identity['model_version']}",
                    "--build-arg",f"PACKAGE_SHA256={identity['package_sha256']}",
                    "--iidfile",str(iidfile),"-t",f"p6-step7-{identity['role']}:{key}",str(context)])
    (work/"build.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    if result.returncode:
        raise Blocked("IMAGE_BUILD_FAILED","See build.log for the failed Docker build.",4)
    image=iidfile.read_text().strip()
    inspected=command(["image","inspect",image])
    require(inspected.returncode==0,"Built image could not be inspected.")
    info=json.loads(inspected.stdout)[0]
    require(info["Id"]==image and info["Architecture"]=="amd64" and info["Os"]=="linux",
            "Built image platform differs.")
    require(info["Config"]["Labels"]["p6.candidate_sha256"]==key
            and info["Config"]["Labels"]["p6.package_sha256"]==identity["package_sha256"],
            "Built image labels differ.")
    return image


def run_image(image, mode="contract", request=None):
    args=["run","--rm","--platform","linux/amd64","--network","none","--read-only","--cpus","2",
          "--memory","2g","--tmpfs","/tmp:rw,nosuid,noexec,size=64m","--cap-drop","ALL","--security-opt","no-new-privileges","-i",image,mode]
    result=command(args,None if request is None else json.dumps(request))
    return {"exit_code":result.returncode,"output":json_output(result)}


def invalid_requests(role, spec):
    request=json.loads(spec["files"]["smoke.json"])["input"]
    if role=="reranker":
        return [{"query":request["query"],"titles":[]},{"query":request["query"],"titles":[""]},
                {**request,"unexpected":True}]
    first=request["features"][0]
    key=next(iter(first))
    return [{"features":[{k:v for k,v in first.items() if k!=key}]},
            {"features":[{**first,key:-1}]},{"features":[{**first,key:True}]}]


def execute(role, control="none"):
    STORE.mkdir(parents=True,exist_ok=True)
    report={"version":"step7-local-cpu-v1","role":role,"control":control,"status":"BLOCKED"}
    with TemporaryDirectory(prefix=".run-",dir=STORE) as temporary:
        work=Path(temporary)
        exit_code=0
        try:
            config,lock=load_config()
            specs=registry.prepare_specs()
            spec=next(item for item in specs if item["role"]==role)
            snapshot=source_snapshot(role)
            if control=="bad-package":
                config=copy.deepcopy(config)
                config["workloads"][role]["package_sha256"]="0"*64
            elif control=="feature-change":
                require(role=="fraud","Feature source control applies to fraud.")
                snapshot["transaction_features.py"]+=b"\n# Different feature-code snapshot for provenance rejection test.\n"
            identity=candidate_identity(config,role,spec,snapshot,lock)
            key=sha(canonical(identity))
            report.update(candidate_sha256=key,identity=identity,runner_sha256=file_sha(Path(__file__)))
            verify_candidate(config,role,spec,snapshot)
            # Registry client readback verifies exact version tags and artifact bytes.
            registry.review(specs,smoke=False)
            context,hashes=stage_context(identity,key,spec,snapshot,lock)
            report["context_sha256"]=sha(canonical(hashes))
            report["context_files"]=len(hashes)
            report["base_image"]=config["base_image"]
            report["image_id"]=build(config,identity,key,context,work)
            smoke=run_image(report["image_id"])
            report["container_smoke"]=smoke
            if smoke["exit_code"] or smoke["output"].get("status")!="PASS":
                raise Blocked("CONTAINER_SMOKE_FAILED","Container inference contract or parity failed.",5)
            require(smoke["output"]["package_sha256"]==spec["key"] and
                    smoke["output"]["candidate_sha256"]==key,"Container identity differs.")
            negatives=[run_image(report["image_id"],"infer",request) for request in invalid_requests(role,spec)]
            report["invalid_inputs"]=negatives
            require(all(row["exit_code"]==10 and row["output"]["code"]=="INPUT_CONTRACT_INVALID" for row in negatives),
                    "An invalid input was accepted or failed outside the contract check.")
            report["score_corruption_control"]=run_image(report["image_id"],"parity-negative")
            require(report["score_corruption_control"]["exit_code"]==13
                    and report["score_corruption_control"]["output"]["code"]=="REAL_INFERENCE_PARITY_FAILED",
                    "The synthetic 0.001 score corruption did not fail parity.")
            report["frozen_gate"]=frozen_gate(config,role,spec,strict=control=="strict-policy")
            if report["frozen_gate"]["decision"]!="PASS":
                raise Blocked("QUALITY_GATE_REJECTED","The versioned policy rejected verified numeric evidence.",3)
            report.update(status="PASS",code="CANDIDATE_ACCEPTED")
        except Blocked as exc:
            exit_code=exc.exit_code
            report.update(code=exc.code,detail=str(exc))
        except Exception as exc:
            exit_code=2
            report.update(code="PIPELINE_VALIDATION_FAILED",detail=f"{type(exc).__name__}: {exc}")
        report["exit_code"]=exit_code
        report["logs_sha256"]={path.name:file_sha(path) for path in work.iterdir() if path.is_file()}
        raw=canonical(report)
        target=STORE/"runs"/sha(raw)
        target.mkdir(parents=True,exist_ok=True)
        for path in work.iterdir():
            if path.is_file():
                destination=target/path.name
                if destination.exists(): require(destination.read_bytes()==path.read_bytes(),"Saved log changed.")
                else: shutil.copyfile(path,destination)
        saved=target/"report.json"
        if saved.exists(): require(saved.read_bytes()==raw,"Saved report conflict.")
        else: saved.write_bytes(raw)
    return target.name,report


def review(digest):
    folder=STORE/"runs"/digest
    raw=(folder/"report.json").read_bytes()
    require(sha(raw)==digest,"Pipeline report hash differs.")
    report=json.loads(raw)
    config,lock=load_config()
    require(report["runner_sha256"]==file_sha(Path(__file__)),"Runner changed since this report.")
    specs=registry.prepare_specs()
    spec=next(item for item in specs if item["role"]==report["role"])
    identity=candidate_identity(config,report["role"],spec,source_snapshot(report["role"]),lock)
    if report["control"]=="none":
        require(report["identity"]==identity,"Reviewed candidate inputs changed.")
        require(report["frozen_gate"]==frozen_gate(config,report["role"],spec),"Frozen gate result changed.")
    for name,digest in report["logs_sha256"].items():
        require(file_sha(folder/name)==digest,"Pipeline log changed.")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    run=sub.add_parser("run")
    run.add_argument("--workload",choices=("reranker","fraud"),required=True)
    run.add_argument("--control",choices=("none","bad-package","strict-policy","feature-change"),default="none")
    saved=sub.add_parser("review")
    saved.add_argument("--report",required=True)
    args=parser.parse_args()
    if args.mode=="run":
        digest,result=execute(args.workload,args.control)
        print(json.dumps({"report_sha256":digest,**result},indent=2))
        raise SystemExit(result["exit_code"])
    result=review(args.report)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
