# Operating Headline Lab

The [public demo](https://headline-lab-rahulteja23.vercel.app) runs the first domain fold’s linear classifier in Node.js on Vercel. Both the browser ZIP and server use [the same JavaScript scorer](../src/offline.js). The Python API is a separate local option. The hosted model version is the first 12 characters of the exported JSON file's SHA-256 digest.

## Observe the live model

- [Health](https://headline-lab-rahulteja23.vercel.app/api/health) loads the weights and checks a normal prediction and an abstention. The response includes the model digest.
- The [request handler](../hosting/lib/service.js) emits JSON events with the endpoint, model version, HTTP status, outcome and handler time. It excludes request bodies, headline text and user identifiers. Infrastructure logs are separate. Use synthetic data.
- [GitHub Actions](../.github/workflows/monitor.yml) checks the public API daily and on service changes. It fails on an unexpected HTTP status, label, version or request failure. Each run saves JSON observations for 30 days. Check the failing case first, then inspect function logs for the matching time and status.

Run from the repository root with Python 3.12 and Node 24.

```bash
python monitor/probe.py --rounds 7
```

The [initial probe](../results/http-probe.json) recorded 35 serial requests. The 21 valid prediction requests had a 3,615 ms median and a 4,914 ms p95 round trip from one remote client. Each request opens a connection. The timings include routing and connection overhead. They describe this sample only. The other 14 requests tested readiness and expected input rejection. All checks matched expectations. The app shows browser round-trip time so readers can compare their connection.

## Train and register

```bash
python -m pip install -r requirements-ops.txt
python -m unittest discover -s ops -v
python -m src.retrain
mlflow ui --backend-store-uri sqlite:///artifacts/ops/registry.db --host 127.0.0.1
```

The [trainer](../src/retrain.py) logs the dataset checksum, split, parameters, revision, metrics, model and serialized weights to MLflow. SQLite keeps the local registry history across runs. The [example run](../results/mlflow-run.json) records the third local version. Versions count registrations, so identical weights can share the same digest across versions.

The candidate must clear three engineering thresholds on 4,253 held-out titles from 432 domains. Macro-F1 must reach 0.70 on answered titles, recall must reach 0.55 on all FAKE-labelled titles, and coverage must reach 0.98. An abstention on a FAKE title counts as a miss. These are regression checks on a known split. Repeated reuse cannot estimate future accuracy.

[Automatic retraining](../.github/workflows/retrain.yml) runs when the dataset, training code, dependency manifests or training workflow change on main. It also supports manual runs. Each hosted runner has a fresh SQLite registry. Use the workflow run ID and full weights digest across runners. Actions holds the report and weights for 30 days. Only a passing model gets the MLflow candidate alias. Failed checks leave the public version untouched.

## Release and rollback

Review the measurement report and the errors before promotion. The workflow has read-only repository permissions and no hosting credentials. It never auto-promotes a new model. To package a candidate, run the following commands with the reviewed file path.

```bash
python -m src.package_web --model artifacts/linear.json
node monitor/test_service.cjs
```

The output directory is `artifacts/site`. Only its public HTML, server functions, scorer and compressed coefficients belong on the host. Use the Vercel project with the framework preset Other and output directory `public`. Check the new model digest, update the expected version in `monitor/probe.py` when releasing and repeat the HTTP checks. To roll back, restore the last known good deployment in Vercel and restore its expected digest. Keep the SQLite database and development environment local.
