"""Container-local inference contract checks for immutable native model packages."""

import hashlib
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import version

from jsonschema import Draft202012Validator

ROOT = Path("/app")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def fail(code, detail, exit_code):
    print(json.dumps({"status": "BLOCKED", "code": code, "detail": detail}))
    raise SystemExit(exit_code)


def verify_image_inputs():
    candidate = read("candidate.json")
    for name, expected in candidate["files_sha256"].items():
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            fail("IMAGE_ARTIFACT_MISMATCH", name, 11)
    import importlib.util
    spec = importlib.util.spec_from_file_location("registered_adapter", ROOT / "model/adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_package(ROOT / "model", candidate["package_sha256"])
    return candidate, module


def infer(module, candidate, request):
    schemas = read("model/schemas.json")
    errors = list(Draft202012Validator(schemas["input"]).iter_errors(request))
    if errors:
        error = errors[0]
        fail("INPUT_CONTRACT_INVALID", f"{list(error.absolute_path)}: {error.message}", 10)
    if candidate["role"] == "reranker":
        import torch
        # Use the native CPU path for parity with the frozen Windows FP32 fixture.
        torch.backends.mkldnn.enabled = False
    output = module.predict(ROOT / "model", candidate["package_sha256"], request)
    errors = list(Draft202012Validator(schemas["output"]).iter_errors(output))
    if errors:
        fail("OUTPUT_CONTRACT_INVALID", errors[0].message, 12)
    return output


def contract(candidate, module, perturb=False):
    fixture = read("model/smoke.json")
    actual = infer(module, candidate, fixture["input"])["scores"]
    if perturb:
        # Explicit synthetic score-corruption control, after real model inference.
        actual[0] += 0.001
    if len(actual) != len(fixture["step4_cpu_scores"]):
        fail("OUTPUT_CONTRACT_INVALID", "Prediction count differs.", 12)
    cpu_error = max(abs(left-right) for left,right in zip(actual, fixture["step4_cpu_scores"]))
    upstream_error = max(abs(left-right) for left,right in zip(actual, fixture["training_reference_scores"]))
    if cpu_error > fixture["cpu_atol"] or upstream_error > fixture["source_atol"]:
        fail("REAL_INFERENCE_PARITY_FAILED", f"CPU drift {cpu_error}; source drift {upstream_error}.", 13)
    print(json.dumps({"status":"PASS", "scores":actual, "rows":len(actual),
                      "cpu_max_abs":cpu_error, "upstream_max_abs":upstream_error,
                      "candidate_sha256":candidate["candidate_sha256"],
                      "model_name":candidate["model_name"], "model_version":candidate["model_version"],
                      "package_sha256":candidate["package_sha256"],
                      "feature_source_sha256":candidate.get("feature_source_sha256"),
                      "cpu_atol":fixture["cpu_atol"], "source_atol":fixture["source_atol"],
                      "runtime":{"python":platform.python_version(), "os":platform.system(),
                                 "bert_mkldnn_enabled":False if candidate["role"]=="reranker" else None,
                                 "packages":{name:version(name) for name in candidate["runtime_packages"]}}}))


def main():
    candidate, module = verify_image_inputs()
    command = sys.argv[1] if len(sys.argv)>1 else "contract"
    if command == "contract":
        contract(candidate,module)
    elif command == "parity-negative":
        contract(candidate,module,perturb=True)
    elif command == "infer":
        output = infer(module,candidate,json.load(sys.stdin))
        print(json.dumps(output))
    else:
        fail("UNKNOWN_COMMAND", command, 10)


if __name__=="__main__":
    main()
