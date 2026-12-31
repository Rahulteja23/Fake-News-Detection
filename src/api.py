"""Local demo for inspecting label predictions, without a hosted model or API key."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .inference import DEFAULT_MODEL, Predictor


class Headline(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(
        min_length=1, max_length=300, examples=["Two teams meet in the finals"]
    )


class Term(BaseModel):
    term: str
    weight: float


class Prediction(BaseModel):
    label: Literal["FAKE", "REAL", "ABSTAIN"]
    margin: float | None
    matched_terms: int
    contributions: list[Term]
    model_version: str
    scope: str = (
        "Predicts dataset labels from wording alone. Verify facts independently."
    )


def create_app(model_path=DEFAULT_MODEL):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = Predictor(model_path)
        yield

    app = FastAPI(
        title="Headline classifier",
        description="Inspect TF-IDF features and a linear decision margin. "
        "A positive margin favours REAL. Scores are uncalibrated.",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def demo():
        return FileResponse(Path(__file__).with_name("demo.html"))

    @app.get("/health")
    def health(request: Request):
        model = request.app.state.model
        return {
            "status": "ready",
            "model_version": model.version,
            "train_rows": model.train_rows,
        }

    @app.post("/predict", response_model=Prediction)
    def predict(headline: Headline, request: Request):
        model = request.app.state.model
        return Prediction(model_version=model.version, **model.predict(headline.text))

    return app


app = create_app()
