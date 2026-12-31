"""Build the public web demo from the same verified export as the offline app."""

import argparse
import base64
import gzip
import json
import shutil
from pathlib import Path

from .inference import DEFAULT_MODEL, Predictor

ROOT = Path(__file__).resolve().parents[1]


def package(model, out):
    predictor = Predictor(model)
    if predictor.predict("Qzxwjk Vvzyyqq")["label"] != "ABSTAIN":
        raise ValueError("unexpected vocabulary")
    shutil.copytree(ROOT / "hosting", out, dirs_exist_ok=True)
    shutil.copyfile(ROOT / "src/offline.js", out / "lib/offline.js")
    payload = base64.b64encode(gzip.compress(model.read_bytes(), mtime=0)).decode()
    (out / "lib/weights.json").write_text(
        json.dumps({"gzip": payload}), encoding="ascii"
    )
    page = (ROOT / "src/demo.html").read_text(encoding="utf8")
    changes = [
        (
            '<a href="/docs">API docs →</a>',
            '<a href="/api/health">Service health →</a>',
        ),
        ("fetch('/predict'", "fetch('/api/predict'"),
        (
            "const response = await fetch",
            "const start = performance.now();\n  const response = await fetch",
        ),
        (
            "return response.json();",
            "const data = await response.json();\n  data.roundtrip = Math.round(performance.now() - start);\n  return data;",
        ),
        (
            "'Local model · '+data.model_version",
            "'Model '+data.model_version+' · '+data.roundtrip+' ms round trip'",
        ),
        ("Local inference", "Connecting…"),
        ("Check the local service and try again.", "Please try again later."),
        (
            "It cannot verify facts.",
            "It cannot verify facts. Use public examples only. The server receives your headline.",
        ),
    ]
    for before, after in changes:
        if page.count(before) != 1:
            raise ValueError(f"Unexpected template around {before}")
        page = page.replace(before, after)
    (out / "public").mkdir(exist_ok=True)
    (out / "public/index.html").write_text(page, encoding="utf8")
    print(f"Packaged {predictor.version} in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/site")
    args = parser.parse_args()
    package(args.model, args.out)
