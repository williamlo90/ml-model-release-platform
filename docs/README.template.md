# ML Model Release & Deployment Platform

**Case study · Releasing two ML services through one workflow**

## Problem
Ranking and fraud services need a shared release process with repeatable validation, traceable promotion and recovery when serving fails.

## Approach
1. Package the real search reranker and fraud model with schemas and artifact hashes.
2. Register both in MLflow and run configurable parity, quality and latency gates.
3. Qualify candidates over HTTP and commit release state durably.
4. Inject serving failures to verify rollback, quarantine and controller recovery.

## Results
| Local release evidence | Outcome |
| --- | --- |
| Model services using the shared workflow | **2** |
| Fraud feature rows matched | **32,251** |
| Accepted candidates | Both services passed |
| Rejected candidate | Stricter quality policy blocked promotion |
| Recovery | Both serving releases restored with fresh score-parity probes |

Rollback compares distinct serving images with unchanged MLflow v1 weights. It verifies release recovery, not a rollback between separately trained model versions. Recorded CI and deployments ran locally.

**Stack:** Python, MLflow, Docker, SQLite, configurable CI gates, HTTP model serving.

![Actual registered model packages and smoke results](docs/screenshots/01-model-registry.png)

[Screenshots and evidence](docs/SCREENSHOTS.md) · [Run and reproduce](REPRODUCE.md) · [Detailed evaluation](ENGINEERING.md) · [Release walkthrough](12-portfolio-review.ipynb)

Upstream workloads: Amazon ESCI reranking and synthetic Fraud Detection Handbook transactions; [source and artifact pins](step4_config.json).
