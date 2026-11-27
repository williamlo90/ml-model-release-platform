# ML Deployment Platform

One local release workflow for a product-search reranker and transaction-fraud scorer: verified native packages, MLflow registration, configurable candidate gates, HTTP staging, durable promotion, monitoring, and serving-release rollback. Both services use the same role-configured pipeline and controllers, with hash-linked model, image, policy and run provenance.

## Review

The included [evidence archive](portfolio/evidence.zip) and [manifest](portfolio/evidence.json) support standard-library review without Docker, credentials, network, Torch, MLflow installation or model weights:

```powershell
python -I -S step12_portfolio.py review
```

The reviewer checks archived hashes, recomputes metrics and verifies release lineage. [Notebook walkthrough](12-portfolio-review.ipynb) · [Reproduction and artifact creation order](REPRODUCE.md).

## Validated results

**Historical Step 8 HTTP replay:** 128 sampled ESCI queries/2,550 scored pairs; 8,472 synthetic fraud test rows/22 days. Fraud caught 339/1011 positives in 440 reviews.

| Service | Quality metric | Paired baseline | HTTP candidate | HTTP p95 ms |
| --- | --- | ---: | ---: | ---: |
| Reranker | nDCG@10 | 0.695090 | 0.727040 | 71.6600 |
| Fraud | Recall@20/day | 0.327399 | 0.335312 | 30.1136 |

Both gates passed. Warm load used two closed-loop clients: 60 requests with 50 titles, and 100 requests with 1 named fraud feature row. Model loading and raw feature generation were excluded. The shared raw adapter matched 32,251 training-export feature rows.

**Separate Step 10 monitoring:** one client repeated each two-row golden fixture after three warmups. p95 uses successful verified probes only.

| Service | Successful probes | Error rate | Probe p95 ms |
| --- | ---: | ---: | ---: |
| Reranker | 20/20 | 0% | 35.1011 |
| Fraud | 20/20 | 0% | 26.5472 |

These bounded local windows are distinct from each other and the Step 4 Windows in-process benchmark; they are not production saturation measurements.

## Release decisions

- **Accepted:** both candidate services passed gates and HTTP qualification. Step 9 committed generation 1 with `previous=null`; repeated promotion preserved state/history. Real process-exit and writer-lock controls exercised recovery.
- **Rejected before promotion:** the recorded fraud strict-policy invocation required quality delta **1**, observed **0.00791296**, and returned **exit 3 / QUALITY_GATE_REJECTED**. This control re-evaluates the unchanged image under a stricter policy; that invocation never reached promotion. Separate controls rejected a reranker package-pin mismatch and fraud feature-code change before build.
- **Rolled back:** isolated Step 11 candidates were distinct serving images with unchanged MLflow v1 weights. Explicit markers enabled after healthy promotion produced three HTTP 503s per service. The controller verified/restored each retained baseline; three fresh active-directory-resolved requests per service returned original scores. Quarantine blocked known-bad promotion, retries preserved history, and controller exit/restart recovery passed.

Demo containers were stopped afterward and retained. Saved evidence describes recorded readiness, not live availability. Main release state and MLflow records stayed unchanged during the rollback demo.

## Provenance

| Service | Registered model | MLflow registration run |
| --- | --- | --- |
| Reranker | `p6-esci-bert-tiny@1` | `d6999b0a5dd94956b52a62f68169b71f` |
| Fraud | `p6-fraud-lightgbm@1` | `94746bdf58aa43938f7b0b498574caf2` |

Registration records link upstream training artifacts, reports, and source snapshots by hash. Packages use Safetensors or native LightGBM text with explicit loaders.

[Upstream file pins](step4_config.json) · [Shared pipeline config](pipeline/config.json) · [Original evidence hashes](portfolio/evidence.json) · [Rollback protocol](rollback/RUNBOOK.md).

The GitHub workflow is configured for a prepared self-hosted Windows runner; recorded execution was local.

Archive SHA-256: `649b2d1b67b3a9a38dcfa1da0a8dfd3dea98551c0d59f391cc0a2624010fe51e`.
