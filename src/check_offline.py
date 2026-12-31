"""Compare the packaged JS scorer against Python on every first-fold test title."""

import json
import re
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

from .benchmark import prepare, splits
from .inference import DEFAULT_MODEL, Predictor
from .model import load_data
from .offline import ARCHIVE, DEMO, SRC, render_page


def bundled_weights():
    with ZipFile(ARCHIVE) as package:
        if package.namelist() != [DEMO]:
            raise ValueError("Expected only the demo page")
        page = package.read(DEMO).decode("utf-8")
    match = re.search(
        r'<script type="application/json" id="model">(.*?)</script>', page
    )
    if not match:
        raise ValueError("Missing embedded model")
    weights = json.dumps(json.loads(match[1]), allow_nan=False).encode()
    if render_page(weights) != page:
        raise ValueError("Rebuild the demo to match the current source")
    return weights


def compare():
    weights = bundled_weights()
    rows = prepare(load_data(domains=True))
    _, test = next(splits(rows, "domain"))
    texts = rows.iloc[test].title.tolist() + [
        "Qzxwjk vvzyyqq",
        "city CITY City news",
        "the and",
        "café — news 2026",
    ]
    # Run the checked-in JavaScript module. The ZIP contributes JSON data only.
    program = """
    const input = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
    const score = require('./offline.js')(input.model, 'test');
    process.stdout.write(JSON.stringify(input.texts.map(score)));
    """
    result = subprocess.run(
        ["node", "-e", program],
        input=json.dumps({"model": json.loads(weights), "texts": texts}),
        capture_output=True,
        check=True,
        text=True,
        cwd=SRC,
        timeout=60,
    )
    predictions = json.loads(result.stdout)
    fresh = Predictor(DEFAULT_MODEL)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "linear.json"
        file.write_bytes(weights)
        bundled = Predictor(file)
    for i, (text, js) in enumerate(zip(texts, predictions, strict=True)):
        for predictor in (bundled, fresh):
            py = predictor.predict(text)
            if any(py[k] != js[k] for k in ("label", "matched_terms")):
                raise AssertionError(f"Classification mismatch on example {i}")
            if py["margin"] is None:
                if js["margin"] is not None or js["contributions"]:
                    raise AssertionError(f"Unexpected abstention output on example {i}")
            elif abs(py["margin"] - js["margin"]) > 1e-5:
                raise AssertionError(f"Margin mismatch on example {i}")
            if predictor is bundled and py["contributions"] != js["contributions"]:
                raise AssertionError(f"Explanation mismatch on example {i}")
    print(
        f"Verified {len(test)} held-out titles and {len(texts) - len(test)} edge cases."
    )


if __name__ == "__main__":
    compare()
