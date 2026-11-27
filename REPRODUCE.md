# Review and reproduce

## Portable review: already prepared

The included [ZIP](portfolio/evidence.zip) and [manifest](portfolio/evidence.json) were created from accepted local reports/packages with:

```powershell
python -I -S step12_portfolio.py pack
```

That authoring command verifies original report hashes and native artifact bytes and reads registry metadata without writes. The compact archive contains selected final reports, numerical replay inputs, model manifests/fixtures, registry identities, image/source lineage and actual HTTP/history proofs. It excludes weights, datasets, environments and unrelated development runs. Each copied member is bound to its original hash; numerical projections identify their source hashes/fields.

Reviewers already have the archive. Python 3.10+ is sufficient:

```powershell
python -I -S step12_portfolio.py review
python -I -S step12_docs.py check
```

Review performs standard-library file/ZIP/JSON checks and numerical recomputation. [Notebook 12](12-portfolio-review.ipynb) uses the same reviewer; Jupyter is needed only for the notebook. `step12_docs.py render` regenerates README tables from verified evidence.

## Restore live prerequisites before consumers

Live commands target the prepared Windows workspace or a fully restored frozen input snapshot. The portable ZIP is not a runnable model/registry backup.

| Required input | Original producer / creation order | Consumer |
| --- | --- | --- |
| Sibling Project 1/2 data, trained artifacts, scores and shared fraud adapter | Exact paths/digests in [step4_config.json](step4_config.json); [04 replay inputs](04-experiment.ipynb) | Native package/feature validation |
| Frozen CPU and feature-parity reports | [04](04-experiment.ipynb), then [06](06-feature-parity.ipynb) | Locked gates |
| Complete Step 5 SQLite registry, receipt and native artifact trees | [05 registration](05-model-registry.ipynb), after CPU evidence | Package/image/lineage consumers |
| Frozen local input/evidence store, Steps 4–11 | Accepted plans, contexts, logs and reports at recorded paths | Original stage reviewers/controllers |
| CPU environment and locked Linux dependencies | Environment instructions in [04](04-experiment.ipynb)/[05](05-model-registry.ipynb); then [07](07-candidate-pipeline.ipynb) | Live Python/image build commands |
| Exact accepted HTTP images | [07 candidate build](07-candidate-pipeline.ipynb), then [08 qualification](08-http-staging.ipynb) | Promotion and rollback |
| New isolated demo plan | `step11_rollback.py prepare`, after all inputs/images exist | Demo execution |

For exact accepted IDs, restore the original registry/packages and frozen store; a new registry run or benchmark has its own IDs/timings and does not replace locked inputs. Keep registry artifact locations valid. The two archived Step 4/6 JSON gate inputs can be restored separately, without overwriting differing files:

```powershell
python -I -S step12_portfolio.py restore-frozen
```

This restores only those JSON files, not weights or the full live store. Original model registration used `step5_registry.py register`; its notebook introduces inputs before creation.

On the original prepared host, create an image archive after qualification; load it before serving on a restored host:

```powershell
docker image save --output accepted-serving-images.tar sha256:739a8ed81c2c86d36cc2fd100b2fc117e340f6d12ca17221232929865e8bf9d5 sha256:78d21a98de86fb8e5489c241ac8fe47a999f4dffb3010268ee20a8983e66c8f9
docker image load --input accepted-serving-images.tar
```

Images do not restore host-specific container IDs. Original main-directory/monitoring commands need the exact retained Step 9 containers. Fresh isolated Step 11 plans create their own resources. Docker Desktop's Linux engine is needed only for live execution.

## Accepted, rejected and restored

With live prerequisites restored, the same candidate pipeline selects either workload. The last command is the recorded fraud-only rejection control and intentionally exits 3:

```powershell
$runtime = 'data-local/step-4/_venv/Scripts/python.exe'
& $runtime pipeline/stage_dependencies.py
& $runtime step7_pipeline.py run --workload reranker
& $runtime step7_pipeline.py run --workload fraud
& $runtime step7_pipeline.py run --workload fraud --control strict-policy
```

It applies minimum delta 1.0 to unchanged frozen evidence, not a newly trained degraded model. Other recorded controls reject a reranker package-pin mismatch and fraud feature change before build. Blocked invocations perform no promotion action.

Accepted promotion/history is verified in portable review and [09](09-durable-promotion.ipynb). On the recorded host, these read-only commands inspect selected releases even when endpoints are stopped:

```powershell
& $runtime step9_promotion.py status --plan 7e4dfe64fec7c7bf680fa2b1bb9a894fd0d38d050b9534cbd71952994ade7776 --role reranker
& $runtime step9_promotion.py status --plan 7e4dfe64fec7c7bf680fa2b1bb9a894fd0d38d050b9534cbd71952994ade7776 --role fraud
```

For fresh serving promotion/failure/rollback, keep demo ports 19881/19882/19981/19982 free. Prepare before consuming the printed plan:

```powershell
& $runtime step11_rollback.py prepare
& $runtime step11_demo.py run --plan <printed-demo-plan>
& $runtime step11_demo.py review --report <printed-demo-report>
```

Both roles share this workflow. Healthy derived serving images retain MLflow v1 weights. Post-promotion demo markers cause real 503s; the controller verifies/restores retained baselines, then new directory-resolved requests verify original scores. Quarantine/retry and process-restart proofs are included. Historical Step 8 full-quality/load, Step 10 bounded probes and Step 11 functional checks remain separate scopes and windows; no new full benchmark is claimed.

Cleanup stops only owned demo services and retains containers/images/state. If invoking phases manually, finish with:

```powershell
& $runtime step11_rollback.py cleanup --plan <printed-demo-plan>
```

Keep frozen main state unchanged. [Promotion](promotion/RUNBOOK.md), [monitor lifecycle](monitoring/RUNBOOK.md) and [rollback](rollback/RUNBOOK.md) document phase details. Portable review and documentation checks start no services.
