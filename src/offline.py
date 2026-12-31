"""Build one self-contained HTML demo from the fitted JSON model."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .inference import DEFAULT_MODEL, Predictor

SRC = Path(__file__).resolve().parent
DEMO = "HeadlineLab.html"
ARCHIVE = SRC.parent / "results" / "HeadlineLab.zip"


def render_page(weights):
    # Escape '<' even inside JSON so that a term can never close its script tag.
    state = json.dumps(json.loads(weights), separators=(",", ":"), allow_nan=False)
    state = state.replace("<", r"\u003c")
    version = hashlib.sha256(weights).hexdigest()[:12]
    markup = (SRC / "demo.html").read_text(encoding="utf-8")
    js = (SRC / "offline.js").read_text(encoding="utf-8")
    start = markup.index("<!-- inference:start -->")
    end = markup.index("<!-- inference:end -->") + len("<!-- inference:end -->")
    scripts = f"""<script type="application/json" id="model">{state}</script>
<script>
{js}
const requestPrediction = createPredictor(
  JSON.parse(document.getElementById('model').textContent), '{version}'
);
</script>"""
    markup = markup[:start] + scripts + markup[end:]
    markup = markup.replace(
        '<a href="/docs">API docs →</a>', "<span>Offline demo</span>"
    ).replace("Check the local service and try again.", "Reopen the offline demo.")
    policy = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; form-action 'none'; base-uri 'none'"
    return markup.replace(
        "<head>",
        f'<head>\n<meta http-equiv="Content-Security-Policy" content="{policy}">',
    )


def build(model_path, output):
    Predictor(model_path)  # Validate schema and dimensions before packaging.
    page = render_page(model_path.read_bytes())
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        info = ZipInfo(DEMO, date_time=(2026, 1, 1, 0, 0, 0))
        info.external_attr = 0o644 << 16
        archive.writestr(
            info, page.encode(), compress_type=ZIP_DEFLATED, compresslevel=9
        )
    print(f"Open {DEMO} after extracting {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_MODEL.with_name(ARCHIVE.name)
    )
    args = parser.parse_args()
    build(args.model, args.out)
