"""Retrain, validate and register a candidate. Never deploy from this process."""

import hashlib
import json
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from sklearn.metrics import f1_score, recall_score

from .inference import Predictor
from .model import ARCHIVE
from .train import train

NAME = "headline-domain-lr"
ROOT = ARCHIVE.parent / "artifacts/ops"
LIMITS = {"macro_f1": 0.70, "fake_recall": 0.55, "coverage": 0.98}


def passes(metrics):
    return all(
        np.isfinite(metrics[k]) and value <= metrics[k] <= 1
        for k, value in LIMITS.items()
    )


def evaluate(pipeline, test, restored):
    x = pipeline.named_steps["tfidf"].transform(test.title)
    mask = x.getnnz(axis=1) > 0
    scores = pipeline.decision_function(test.title)
    y = test.real.to_numpy()
    if not mask.any() or set(y) != {0, 1}:
        raise ValueError("Cannot assess this split")
    pred = (scores > 0).astype(int)
    # Charge abstentions on FAKE titles as missed detections in the recall gate.
    return {
        "macro_f1": float(
            f1_score(
                y[mask], pred[mask], average="macro", labels=[0, 1], zero_division=0
            )
        ),
        "fake_recall": float(recall_score(y, np.where(mask, pred, 1), pos_label=0)),
        "coverage": float(mask.mean()),
        "train_rows": restored.train_rows,
        "test_rows": int(len(y)),
        "test_domains": int(test.group.nunique()),
        "abstentions": int((~mask).sum()),
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    tracking = os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///" + str(ROOT / "registry.db")
    )
    mlflow.set_tracking_uri(tracking)
    client = MlflowClient()
    experiment = client.get_experiment_by_name("Domain holdout")
    if not experiment:
        if "MLFLOW_TRACKING_URI" in os.environ:
            client.create_experiment("Domain holdout")
        else:
            client.create_experiment(
                "Domain holdout", artifact_location=(ROOT / "runs").as_uri()
            )
    mlflow.set_experiment("Domain holdout")
    with mlflow.start_run(run_name="balanced-logistic") as run:
        run_id = run.info.run_id
        folder = ROOT / run_id
        weights = folder / "linear.json"
        params = {
            "seed": 42,
            "fold": 1,
            "split": "stratified-group-by-source",
            "class_weight": "balanced",
            "dataset_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "revision": os.environ.get("GITHUB_SHA", "local"),
            **{"min_" + k: v for k, v in LIMITS.items()},
        }
        mlflow.log_params(params)
        pipeline, test = train(weights)
        restored = Predictor(weights)
        metrics = evaluate(pipeline, test, restored)
        mlflow.log_metrics(metrics)
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        decision = passes(metrics)
        record = {
            "run_id": run_id,
            "model_name": NAME,
            "model_sha256": digest,
            "parameters": params,
            "metrics": metrics,
            "gate_passed": decision,
            "mlflow_version": mlflow.__version__,
            "workflow_run": os.environ.get("GITHUB_RUN_ID"),
        }
        mlflow.set_tags(
            {"export_sha256": digest, "quality_gate": "pass" if decision else "fail"}
        )
        mlflow.log_artifact(str(weights), artifact_path="serving")
        if decision:
            info = mlflow.sklearn.log_model(
                pipeline,
                name="pipeline",
                serialization_format="skops",
                pip_requirements=[
                    "scikit-learn==1.8.0",
                    "skops==0.16.0",
                    "numpy==2.3.5",
                    "scipy==1.17.0",
                ],
                registered_model_name=NAME,
            )
            version = str(info.registered_model_version)
            client.set_model_version_tag(NAME, version, "export_sha256", digest)
            client.set_registered_model_alias(NAME, "candidate", version)
            candidate = client.get_model_version_by_alias(NAME, "candidate")
            if str(candidate.version) != version or candidate.run_id != run_id:
                raise RuntimeError("Candidate alias did not resolve to this run")
            record["registry_version"] = version
            record["alias"] = "candidate"
        summary = folder / "report.json"
        summary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        (ROOT / "latest.json").write_bytes(summary.read_bytes())
        mlflow.log_artifact(str(summary))
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(
                    "## Candidate evaluation\n\n```json\n"
                    + summary.read_text()
                    + "```\n"
                )
        print(summary.read_text())
        if not decision:
            raise SystemExit("Quality gate failed. The candidate alias is unchanged.")


if __name__ == "__main__":
    main()
