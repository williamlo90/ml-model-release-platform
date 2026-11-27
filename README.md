# ML Model Release & Deployment Platform

One release workflow for search-ranking and fraud-scoring services, with MLflow registration, configurable quality gates, durable promotion, serving-image rollback, and recovery checks.

**Stack:** Python, MLflow, Docker, SQLite, HTTP model serving, configurable CI gates

## Results

| Local release evidence | Outcome |
| --- | --- |
| Model services | **2** |
| Matched fraud feature rows | **32,251** |
| Accepted candidates | Both services |
| Rejection control | Stricter policy blocked promotion |
| Recovery | Both serving releases restored and score parity rechecked |

The 40-member evidence archive can be reviewed with the Python standard library. Serving-image rollback retains the same MLflow v1 weights; it does not demonstrate switching between separately trained model versions.

## Quick verification

```sh
python scripts/check_repository.py
python -I -S step12_portfolio.py review
```

These commands verify source or recorded evidence without model downloads or retraining.

## Workflow

Restore upstream artifacts; register models in MLflow; check feature parity; gate schema, quality, and latency; qualify HTTP candidates; promote durably; verify rollback and controller recovery.

## Data and dependencies

`portfolio/evidence.zip` supports portable evidence review without external packages. It excludes datasets, weights, and environment state. Live execution also needs upstream model artifacts, the MLflow registry snapshot, and recorded Docker images. Follow `REPRODUCE.md`; the archive is not a serving backup. `step4_config.json` records source paths and artifact digests.

See [data instructions](data/README.md) and [dependencies](requirements.txt).

## Repository map

- `data/`: dataset and checkpoint setup.
- `results/`: measured results and scope.
- `tests/`: test entry points.
- `scripts/`: source-package validation.
- `docs/`: report screenshots and documentation.
- Original modules and phase folders retain their import paths for reproduction.

## Notebooks

- [01-input-selection.ipynb](01-input-selection.ipynb)
- [02-input-preparation.ipynb](02-input-preparation.ipynb)
- [03-baseline.ipynb](03-baseline.ipynb)
- [04-experiment.ipynb](04-experiment.ipynb)
- [05-model-registry.ipynb](05-model-registry.ipynb)
- [06-feature-parity.ipynb](06-feature-parity.ipynb)
- [07-candidate-pipeline.ipynb](07-candidate-pipeline.ipynb)
- [08-http-staging.ipynb](08-http-staging.ipynb)
- [09-durable-promotion.ipynb](09-durable-promotion.ipynb)
- [10-release-monitoring.ipynb](10-release-monitoring.ipynb)
- [11-serving-rollback.ipynb](11-serving-rollback.ipynb)
- [12-portfolio-review.ipynb](12-portfolio-review.ipynb)
