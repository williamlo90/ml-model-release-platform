# Local promotion

`promotion/config.json` selects the exact accepted Step 8 suite and serving image IDs, release/proof ports, resources, verification rules and SQLite settings. `step9_promotion.py prepare` verifies that evidence, freezes source hashes and original package smoke fixtures, records the earlier artifact/container/MLflow state, and initializes the separate `data-local/step-9/release-state.sqlite`. Its printed plan hash addresses `data-local/step-9/plans/<hash>/report.json` and source snapshots.

The release database is the authoritative local active-endpoint directory. It stores complete candidate descriptors, including image, parent image, Step 8 evidence, package digest, model version, MLflow run and upstream training artifact/report. Serving uses the unchanged accepted image; no rebuild or registry update occurs.

## Commit protocol

1. Acquire an OS file lock for the target/service. Other services may proceed independently; a competing writer for the same service exits `4 / LOCK_BUSY`.
2. Commit an intent containing the expected generation, candidate, port and owned container name before creating the Docker network/container.
3. Create or recover the exact owned container. Confirm its image ID, loopback port, user/resources, complete HTTP health identity, response schema and original smoke-score tolerances.
4. In one SQLite transaction, append history, move the old active descriptor to previous, commit the verified active descriptor, increment generation and clear pending. The first release sets previous to null.

Reads use a SQLite read transaction so service pointers and history share one snapshot. Writers use `journal_mode=DELETE` and `synchronous=FULL`. The per-service lock spans intent, Docker effects, verification and final commit. A repeated active candidate revalidates its endpoint and returns `ALREADY_ACTIVE` without changing pointers, generation or history.

A fresh invocation reconciles a pending intent through deterministic ownership labels/name and repeats verification before committing. An unexpected owner or image blocks promotion and leaves active unchanged. Pending intent from a different plan requires operator review. Docker calls and SQLite are not one distributed transaction: reconciliation closes that gap.

Future distinct-candidate promotions must declare a **new free port** in a new frozen plan while retaining the old active endpoint. The active directory then selects the new URL and previous retains the old descriptor. This step has one validated candidate per model; bootstrap uses `previous=null`. It does not demonstrate replacing it with an invented model version.

## Commands

Run from the project directory with the existing CPU runtime:

```powershell
$runtime = 'data-local/step-4/_venv/Scripts/python.exe'
& $runtime step9_promotion.py prepare
& $runtime step9_proofs.py run --plan <printed-plan-sha256>
& $runtime step9_proofs.py review --suite <printed-suite-sha256>
& $runtime step9_promotion.py status --plan <plan-sha256> --role reranker
& $runtime step9_promotion.py status --plan <plan-sha256> --role fraud
```

The proof runner performs actual promotions on ports 18781/18782, fresh-process reads and repeats. Isolated plan-specific targets exercise process exits after durable intent (`91`), after container creation (`92`) and after commit before acknowledgement (`93`), wrong-image rejection (`5`), competing-writer rejection (`4`) and independent-service progress. Recovery invokes new Python processes. Proof resources are stopped afterward; the deliberate wrong-image container is removed only after checking ownership and absence of persistent data mounts. Actual release state and Step 8 staging remain available.

Every CLI command, actual exit code, output/state snapshot and proof cleanup is retained in the content-addressed suite. Default notebook review checks saved evidence and earlier-file/registry preservation without Docker or inference. `status` reads the current durable directory. A completed plan's proof runner returns its existing verified suite; prepare a new plan for fresh isolated proofs, with old proof containers stopped.

Durability evidence covers the recorded **Python process termination boundaries** and restart reconciliation on this machine. It does not test host power loss, storage failure, crash during an SQLite commit, or failover across computers. There is no stable-port traffic router: clients resolve the active URL from the directory. Monitoring and rollback are later steps.
