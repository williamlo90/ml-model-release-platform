# Isolated serving-release rollback

Step 11 demonstrates a post-promotion **serving-release** regression and rollback. It has two real image/release revisions per service and one unchanged learned-model version. The main Step 9 release directory, staging/release containers, MLflow versions/tags/aliases, model packages and earlier evidence remain unchanged.

## Artifact creation and prerequisites

Complete Steps 1-10 and retain their local artifacts. Use `data-local/step-4/_venv/Scripts/python.exe` and Docker Desktop's Linux engine. Existing main/staging containers stay stopped. Ports 19881/19882 (demo baselines) and 19981/19982 (demo candidates) must be free.

`rollback/config.json` declares accepted parent image IDs, isolated ports/resources, marker initially off, three-request gates, the three-failure detector and terminal quarantine rules. `step11_rollback.py prepare` verifies accepted Step 9/10 evidence, source/image/model provenance and preservation, then saves `data-local/step-11/plans/<hash>/report.json` with source snapshots. Each plan has a separate SQLite file and Docker network/container namespace.

`build` uses cached exact accepted images and an offline minimal Dockerfile. It adds only `proxy.py` and a hashed manifest. The build receipt records actual new image IDs, source/config recipe hashes, parent-layer prefixes and logs. No dependencies, weights, models or native serving code are replaced.

The proxy starts the inherited `/stage/server.py` unchanged as a child on container port 8080 and exposes port 8081. Normal inference is always forwarded to the native server. `/health` freshly queries native identity and separately reports proxy revision/source/parent, child PID and marker status. The native candidate port is not host-published. The proxy records startup and terminates/reaps its child during container shutdown; containers use Docker init and read-only non-root runtime resources.

## Workflow

1. Deploy and golden-test a real baseline on its own loopback port; persist bootstrap generation 1.
2. Test the derived candidate with marker off, exact wrapper/native identity, output schema, three original two-row golden predictions and native invalid-input rejection. Promote it atomically as generation 2 with the retained baseline in previous. Confirm fresh predictions resolved through the active directory.
3. Only after that commit, enable a candidate-specific `/tmp` marker carrying recipe/release ID and activation time. Its `/predict` then returns structured `503 / CONTROLLED_SERVING_REGRESSION / demo=true`.
4. The detector resolves the active URL and records three actual failures. At the frozen threshold it durably quarantines the candidate and saves rollback intent. The controller verifies the retained baseline identity and three fresh golden predictions before committing generation 3 and rollback history atomically.
5. New requests resolve the restored baseline URL from the directory and verify native identity and scores. Previous is cleared; the failed candidate remains in quarantine/history and cannot become a healthy fallback. Repeated rollback returns `ALREADY_ROLLED_BACK`; a fresh promotion request for the known-bad candidate exits `6 / RELEASE_QUARANTINED`, with unchanged history/pointers. This proves quarantine enforcement, not a separate stale-generation argument check.

The reranker includes a labeled process-exit proof: the controller exits 94 after retained-target verification but before active-pointer commit. Pending rollback/quarantine persist at generation 2. A new Python invocation re-verifies the target and completes generation 3. This is a process-boundary recovery proof, not a host-power-loss or disk-failure test.

SQLite writers use DELETE journal/FULL synchronous settings, per-plan/service OS locks, compare-and-set generation checks and atomic pointer/history transactions. A target that fails verification is never committed as restored. Bootstrap, candidate promotion, fault activation, detection, rollback and retry evidence are separate records. There is no fixed-port traffic router: clients resolve the active endpoint from the isolated directory.

## Commands

From the project directory:

```powershell
$runtime = 'data-local/step-4/_venv/Scripts/python.exe'
& $runtime step11_rollback.py prepare
& $runtime step11_demo.py run --plan <printed-plan-sha256>
& $runtime step11_demo.py review --report <printed-report-sha256>
```

The orchestrator executes the phase commands through real processes where recovery/retry outcomes are measured. Individual commands for an isolated plan are:

```powershell
& $runtime step11_rollback.py build --plan <plan>
& $runtime step11_rollback.py deploy --plan <plan> --build <build-receipt>
& $runtime step11_rollback.py bootstrap --plan <plan> --role reranker
& $runtime step11_rollback.py promote --plan <plan> --role reranker
& $runtime step11_rollback.py fault --plan <plan> --role reranker
& $runtime step11_rollback.py detect --plan <plan> --role reranker
& $runtime step11_rollback.py rollback --plan <plan> --role reranker
& $runtime step11_rollback.py status --plan <plan> --role reranker
& $runtime step11_rollback.py cleanup --plan <plan>
```

The same commands apply to fraud. Fresh golden checks always execute real native inference. Model quality figures remain historical Step 8 evidence for the unchanged weights; this step does not run a new full quality or load benchmark.

The report under `data-local/step-11/reports/<hash>/report.json` contains CLI commands/exits/raw outputs, database snapshots/history/quarantine, fault timestamps, actual HTTP requests/responses, resolved release/image IDs, parent/source hashes, trigger evidence and cleanup/log hashes. Default notebook and CLI review use saved files only. A completed plan returns its existing verified report; prepare a new plan for another isolated execution.

The runner's `finally` cleanup stops only exact owned demo containers and verifies all four ports closed, retaining images, containers, state and networks. Candidate child-stop logs are checked. Main release/staging containers remain stopped throughout. Cleanup also runs on workflow failure; phase commands used manually require explicit cleanup afterward.
