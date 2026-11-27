# Screenshots

Project 6 - ML Deployment Platform

Application images are preserved captures from the recorded local runs. Evaluation images render actual saved notebook outputs; capture does not execute training or inference.

## Two registered model packages

Actual MLflow v1 registrations, package identity and model smoke checks for reranking and fraud.

![Two registered model packages](screenshots/01-model-registry.png)

Source: [05-model-registry.ipynb](../05-model-registry.ipynb) · saved output cells 5, 7, 8 (zero-based) · [readable output](screenshots/reports/01-model-registry.html)

## HTTP qualification and release gates

Historical quality replay and separately scoped warm HTTP timing; an intentionally stricter fraud policy rejects promotion.

![HTTP qualification and release gates](screenshots/02-staging-gates.png)

Source: [08-http-staging.ipynb](../08-http-staging.ipynb) · saved output cells 8, 10, 12 (zero-based) · [readable output](screenshots/reports/02-staging-gates.html)

## Durable release promotion

Saved promotion generation, committed release identity and process/lock recovery checks.

![Durable release promotion](screenshots/03-durable-promotion.png)

Source: [09-durable-promotion.ipynb](../09-durable-promotion.ipynb) · saved output cells 4, 6, 8 (zero-based) · [readable output](screenshots/reports/03-durable-promotion.html)

## Serving rollback and quarantine

Injected HTTP 503s trigger restoration, fresh parity probes and quarantine. Serving images differ; learned weights remain MLflow v1.

![Serving rollback and quarantine](screenshots/04-serving-rollback.png)

Source: [11-serving-rollback.ipynb](../11-serving-rollback.ipynb) · saved output cells 4, 6, 8, 10 (zero-based) · [readable output](screenshots/reports/04-serving-rollback.html)

## Recreate the documentation images

From the project root, with Node.js 22 or later:

```powershell
npm install --prefix docs/tools
npx --prefix docs/tools playwright install chromium
node docs/tools/capture.cjs
```

Saved notebook outputs are the inputs. No Python environment, model weights or GPU is required. Original UI captures are copied byte-for-byte when available; otherwise the retained copies are checksum-verified against [the manifest](screenshots/manifest.json). Fresh live application capture uses the project's demo guide.

Verify screenshot hashes, source bindings and local documentation links with standard-library Python:

```powershell
python docs/tools/verify_docs.py
```
