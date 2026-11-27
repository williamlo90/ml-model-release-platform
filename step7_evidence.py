"""Verify a saved local pipeline suite without building or running containers."""

import copy
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import step7_pipeline as pipeline
from step4_preflight import canonical, file_sha, require, sha

EXPECTED = [
    ("reranker", "none", 0, "CANDIDATE_ACCEPTED"),
    ("fraud", "none", 0, "CANDIDATE_ACCEPTED"),
    ("fraud", "strict-policy", 3, "QUALITY_GATE_REJECTED"),
    ("reranker", "bad-package", 2, "PACKAGE_PIN_MISMATCH"),
    ("fraud", "feature-change", 2, "FEATURE_SOURCE_CHANGED"),
]


def preserve_before():
    """Create a local preservation guard once; never replace the earlier record."""
    path=pipeline.STORE/"preservation-before.json"
    if path.exists():
        return
    root=pipeline.ROOT
    files=list(root.glob('0[1-6]-*.ipynb'))+[root/'step4_config.json',root/'registry_adapter.py',root/'step6_fraud.py']
    for base in ['data-local/step-4','data-local/step-5/artifacts','data-local/step-6']:
        files.extend(p for p in (root/base).rglob('*') if p.is_file() and '_venv' not in p.parts
                     and (base!='data-local/step-4' or p.name=='report.json'))
    with sqlite3.connect(f"file:{pipeline.registry.DB.as_posix()}?mode=ro",uri=True) as connection:
        tables={name:connection.execute('SELECT * FROM '+name+' ORDER BY 1,2').fetchall()
                for name in ['runs','model_versions','model_version_tags','registered_model_aliases']}
    baseline={'files':{str(p.relative_to(root)):file_sha(p) for p in dict.fromkeys(files)},'registry':tables}
    pipeline.STORE.mkdir(parents=True,exist_ok=True)
    path.write_bytes(canonical(baseline))


def save_suite(cases):
    reports=check_suite(cases)
    images={}
    for report in reports[:2]:
        result=pipeline.command(['image','inspect',report['image_id']])
        require(result.returncode==0,'Image inspection failed.')
        image=json.loads(result.stdout)[0]
        images[report['role']]={'id':image['Id'],'platform':image['Os']+'/'+image['Architecture'],
                                'user':image['Config']['User'],'labels':image['Config']['Labels']}
    version=pipeline.command(['version','--format','{{.Server.Version}}'])
    require(version.returncode==0,'Docker engine version was unavailable.')
    suite={'version':'step7-local-suite-v1','cases':cases,'images':images,'docker_engine':version.stdout.strip(),
           'reader_sha256':file_sha(Path(__file__)),'config_sha256':file_sha(pipeline.CONFIG_PATH),
           'preservation_sha256':file_sha(pipeline.STORE/'preservation-before.json'),
           'fresh_scope':'Linux CPU image build, real two-row inference per model, schema rejection and synthetic score-corruption rejection.',
           'gate_scope':'Hash-verified frozen Step 4 quality, reference-score parity and Windows CPU microbenchmark p95; numeric predicates recalculated.',
           'runtime_policy':'BERT uses native CPU operations with MKLDNN disabled; original registered CPU tolerance 1e-7 and upstream tolerance 0.005 are unchanged.',
           'workflow_scope':'workflow_dispatch configured for a prepared self-hosted Windows runner; executed locally, not on GitHub.'}
    raw=canonical(suite)
    digest=sha(raw)
    folder=pipeline.STORE/'suites'/digest
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'report.json').write_bytes(raw)
    return digest


def run_suite():
    """Explicit opt-in: run actual CLI processes and retain their exit codes."""
    preserve_before()
    cases=[]
    for role,control,expected,code in EXPECTED:
        result=subprocess.run([sys.executable,'-u',str(Path(pipeline.__file__)),
                               'run','--workload',role,'--control',control],cwd=pipeline.ROOT,
                              capture_output=True,text=True,encoding='utf-8')
        try:
            report=json.loads(result.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(result.stdout+result.stderr) from None
        print(f"{role}: {control}; exit {result.returncode}; {report['code']}",flush=True)
        require(result.returncode==expected and report['code']==code,'Unexpected pipeline outcome.')
        cases.append({'role':role,'control':control,'process_exit_code':result.returncode,
                      'report_sha256':report['report_sha256']})
    return save_suite(cases)


def check_suite(cases):
    require(len(cases)==len(EXPECTED),"Expected the complete five-case pipeline suite.")
    config,lock=pipeline.load_config()
    specs={s["role"]:s for s in pipeline.registry.prepare_specs()}
    reports=[]
    for record,(role,control,exit_code,code) in zip(cases,EXPECTED):
        require(record["role"]==role and record["control"]==control
                and record["process_exit_code"]==exit_code,"Observed CLI outcome differs from the test case.")
        report=pipeline.review(record["report_sha256"])
        require(report["exit_code"]==exit_code and report["code"]==code,"Pipeline report outcome differs.")
        require(report["status"]==("PASS" if exit_code==0 else "BLOCKED"),"Candidate status differs.")
        snapshot=pipeline.source_snapshot(role)
        effective=copy.deepcopy(config)
        if control=="bad-package":
            effective["workloads"][role]["package_sha256"]="0"*64
        elif control=="feature-change":
            snapshot["transaction_features.py"]+=b"\n# Different feature-code snapshot for provenance rejection test.\n"
        identity=pipeline.candidate_identity(effective,role,specs[role],snapshot,lock)
        require(identity==report["identity"] and sha(canonical(identity))==report["candidate_sha256"],
                "Candidate provenance does not match its source snapshot.")
        if control in ("bad-package","feature-change"):
            try:
                pipeline.verify_candidate(effective,role,specs[role],snapshot)
            except pipeline.Blocked as error:
                require(error.code==code,"Failure reason does not reproduce.")
            else:
                raise AssertionError("Invalid candidate was accepted.")
            require("image_id" not in report,"Integrity rejection should precede the build.")
        else:
            require(report["frozen_gate"]==pipeline.frozen_gate(config,role,specs[role],strict=control=="strict-policy"),
                    "Numeric gate decisions differ.")
            require(re.fullmatch(r"sha256:[0-9a-f]{64}",report["image_id"]),"Expected an immutable image ID.")
            context=pipeline.STORE/"contexts"/report["candidate_sha256"]
            files={p.relative_to(context).as_posix():file_sha(p) for p in context.rglob("*") if p.is_file()}
            require(len(files)==report["context_files"] and sha(canonical(files))==report["context_sha256"],
                    "Saved build context differs.")
            smoke=report["container_smoke"]
            require(smoke["exit_code"]==0 and smoke["output"]["status"]=="PASS","Container smoke failed.")
            observed=smoke["output"]
            require(observed["candidate_sha256"]==report["candidate_sha256"]
                    and observed["package_sha256"]==specs[role]["key"]
                    and observed["model_version"]=="1","Container model identity differs.")
            expected=json.loads(specs[role]["files"]["smoke.json"])
            actual=observed["scores"]
            require(len(actual)==len(expected["step4_cpu_scores"])==2,"Smoke row count differs.")
            require(max(abs(a-b) for a,b in zip(actual,expected["step4_cpu_scores"]))==observed["cpu_max_abs"]
                    and observed["cpu_max_abs"]<=expected["cpu_atol"],"Fresh CPU parity differs.")
            require(max(abs(a-b) for a,b in zip(actual,expected["training_reference_scores"]))==observed["upstream_max_abs"]
                    and observed["upstream_max_abs"]<=expected["source_atol"],"Fresh upstream parity differs.")
            require(observed["runtime"]["packages"]==lock["versions"] and observed["runtime"]["os"]=="Linux",
                    "Container dependency versions differ from the lock.")
            require(observed["cpu_atol"]==expected["cpu_atol"]
                    and observed["source_atol"]==expected["source_atol"],"Original parity tolerances changed.")
            if role=="reranker":
                require(observed["runtime"]["bert_mkldnn_enabled"] is False,"Expected the native CPU path.")
            corrupted=report["score_corruption_control"]
            require(corrupted["exit_code"]==13 and corrupted["output"]["code"]=="REAL_INFERENCE_PARITY_FAILED",
                    "Synthetic score-corruption control did not reject.")
            require(len(report["invalid_inputs"])==3
                    and all(row["exit_code"]==10 and row["output"]["code"]=="INPUT_CONTRACT_INVALID"
                            for row in report["invalid_inputs"]),"Invalid input checks did not fail as expected.")
        reports.append(report)
    require(reports[1]["image_id"]==reports[2]["image_id"],"Strict policy must evaluate the unchanged candidate image.")
    require(reports[4]["candidate_sha256"]!=reports[1]["candidate_sha256"],
            "Feature code difference did not produce new provenance.")
    return reports


def review(digest):
    raw=(pipeline.STORE/"suites"/digest/"report.json").read_bytes()
    require(sha(raw)==digest,"Suite content hash differs.")
    suite=json.loads(raw)
    require(suite["reader_sha256"]==file_sha(Path(__file__)),"Suite reader code changed.")
    require(suite["config_sha256"]==file_sha(pipeline.CONFIG_PATH),"Pipeline configuration changed.")
    baseline_path=pipeline.STORE/"preservation-before.json"
    require(file_sha(baseline_path)==suite["preservation_sha256"],"Preservation snapshot changed.")
    baseline=json.loads(baseline_path.read_bytes())
    for name,expected in baseline["files"].items():
        require(file_sha(pipeline.ROOT/name)==expected,f"Earlier artifact changed: {name}.")
    with sqlite3.connect(f"file:{(pipeline.ROOT/'data-local/step-5/registry.sqlite').as_posix()}?mode=ro",uri=True) as connection:
        for name,expected in baseline["registry"].items():
            actual=connection.execute('SELECT * FROM '+name+' ORDER BY 1,2').fetchall()
            require(json.loads(json.dumps(actual))==expected,f"Registry table changed: {name}.")
    reports=check_suite(suite["cases"])
    for report in reports[:2]:
        observed=suite["images"][report["role"]]
        labels=observed["labels"]
        require(observed["id"]==report["image_id"] and observed["platform"]=="linux/amd64"
                and observed["user"]=="65532:65532","Saved image inspection differs.")
        require(labels["p6.candidate_sha256"]==report["candidate_sha256"]
                and labels["p6.package_sha256"]==report["identity"]["package_sha256"]
                and labels["p6.model_version"]=="1"
                and labels["p6.model_name"]==report["identity"]["model_name"],"Image identity labels differ.")
    return suite,reports
