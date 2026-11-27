# Bounded release monitoring

This collector observes the two selected releases without changing release state, model packages, MLflow metadata or serving images. It is a finite local probe run, not an all-traffic or continuous availability measurement.

## Inputs and artifact creation

1. Complete Steps 1-9. Keep the accepted Step 9 SQLite directory, plan and proof suite, Step 8 evidence, original package smoke fixtures and existing CPU environment. The selected release descriptors link exact image, package, model version, MLflow run and upstream training evidence.
2. `monitoring/config.json` fixes three warmups, twenty measured predictions per service, one client, a 50 ms gap, timeout, response limit, fixture, timing boundary and cleanup policy. `step10_monitor.py prepare` verifies the accepted evidence, reads both pointers and their histories in one SQLite read-only transaction, inspects owned containers, and freezes sources/config/fixtures/history/gates before measurement.
3. The resulting `data-local/step-10/plans/<sha256>/report.json` contains that snapshot, source hashes and preservation guard. Source copies live below its `source/` directory.
4. `collect` saves a content-addressed `data-local/step-10/reports/<sha256>/report.json`: UTC windows, every warmup and measured health/prediction response, status/body/errors/timing, denominators, successful-only p95, desired state before/after, lifecycle, separate controls, historical gates and byte/logical SQLite guards.

## Start, collect and stop

Docker Desktop's Linux engine must already be available. The owned release containers must be retained with their accepted image, ownership labels, resource limits and ports. The collector does not build images, create containers, recreate networks or load host-side models.

The selected containers are:

- Reranker: `ca4fc5617d454f6fb2c0a0bab397fef09446752521395e88831fd2a35231b7ab`, loopback port `18781`.
- Fraud: `679f4491c8fb956c98050a82532ac97532ee73b5928bc8e9016ebcce43d74d41`, loopback port `18782`.

Starting and stopping are managed by `collect`. It checks exact IDs/images/owners/ports against the directory before starting a stopped container and records which services it started. A `finally` cleanup stops only those services, retains containers/images/volumes, verifies stopped state and closed ports, and restores pre-existing container state. An initially running service is left running. Old staging containers remain stopped. Do not start old staging or proof targets for monitoring.

From the project directory:

```powershell
$runtime = 'data-local/step-4/_venv/Scripts/python.exe'
& $runtime step10_monitor.py prepare
& $runtime step10_monitor.py collect --plan <printed-plan-sha256>
& $runtime step10_monitor.py review --report <printed-report-sha256>
& $runtime step10_monitor.py state
```

`state` reads desired active descriptors without endpoint contact and reports readiness as `NOT_OBSERVED`. Review verifies saved files, source hashes, response classifications, denominators, p95 and preservation without Docker or inference. To collect again after a changed directory, prepare a new plan. The notebook's explicit run mode prepares and collects; default mode only reviews.

## Interpretation

Active means selected by the durable release directory. Readiness is observed at the saved UTC times. Generation 1 with previous null is a normal first release. The collector holds both service locks while observing and reads SQLite using `mode=ro`, `query_only=ON` and one read transaction for pointers/history. It records unchanged database bytes and logical state during collection; the historical report does not require the live directory to remain forever unchanged.

Each `/predict` is preceded by an exact identity health check. Every response must decode fully, match the registered output contract/count, contain finite scores and satisfy original fixture tolerances. Client timing covers prediction serialization, new TCP connection, response transfer/decoding and close. It excludes identity checks, startup, three warmups and gaps.

Error rate is failed measured predictions divided by twenty. p95 is nearest rank over successful verified measured responses only, with its success denominator displayed; zero successes yields null. Historical Step 8 quality and load gates retain their own source, fixture size/concurrency and UTC window and are never pooled with current probes.

One invalid request per model is an excluded contract control. A temporary, closed-after-use loopback HTTP server separately exercises valid, empty, malformed, truncated and partial-score-list 2xx responses, HTTP 503 and closed-port transport. The seven controls yield one success and six failures. The all-failure subset reuses those same failed observations to verify null p95. These controls do not simulate a post-promotion model regression. Monitoring does not promote or roll back releases.
