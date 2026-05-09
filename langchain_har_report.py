#!/usr/bin/env python3
"""LangChain example for summarizing HAR experiment metrics.

Default usage runs with LangChain's fake chat model, so it does not make an API
call and does not require an API key:

    python examples/langchain_har_report.py

To use a real OpenAI-backed chat model instead:

    OPENAI_API_KEY=... python examples/langchain_har_report.py --provider openai

Install the optional dependencies with:

    python -m pip install -r examples/requirements-langchain.in
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SAMPLE_METRICS: dict[str, Any] = {
    "experiment": "MultiTask-LSTM-HAR baseline",
    "dataset": "wearable accelerometer and gyroscope windows",
    "window": "2 seconds at 100 Hz",
    "classes": [
        "DOWNSTAIRS",
        "LYING",
        "RUNNING",
        "SITTING",
        "STANDING",
        "UPSTAIRS",
        "WALKING",
    ],
    "metrics": {
        "accuracy": 0.873,
        "balanced_accuracy": 0.842,
        "macro_f1": 0.836,
        "weighted_f1": 0.869,
    },
    "largest_confusions": [
        {"true": "UPSTAIRS", "predicted": "DOWNSTAIRS", "count": 16},
        {"true": "SITTING", "predicted": "STANDING", "count": 11},
        {"true": "WALKING", "predicted": "UPSTAIRS", "count": 8},
    ],
    "notes": [
        "Static postures are close in feature space.",
        "Stair direction errors dominate the dynamic-class misses.",
    ],
}


FAKE_RESPONSE = """Summary:
The HAR baseline is strong overall, with 87.3% accuracy and 84.2% balanced accuracy.
The gap between accuracy and balanced accuracy suggests some class-level imbalance or
uneven per-class recall.

Likely failure modes:
- UPSTAIRS and DOWNSTAIRS are being confused, so the model may not be separating
  stair direction features cleanly.
- SITTING and STANDING errors are plausible because both are low-motion static
  postures.

Next actions:
- Inspect per-class recall and confusion matrices before only optimizing global
  accuracy.
- Add targeted augmentation or features for vertical motion and posture transitions.
- Compare accelerometer-only, gyroscope-only, and fused-sensor variants."""


def load_metrics(path: Path | None) -> dict[str, Any]:
    """Load metrics from JSON, or return the built-in example payload."""
    if path is None:
        return SAMPLE_METRICS

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_model(provider: str, model_name: str, temperature: float):
    """Create either a fake test model or a real OpenAI chat model."""
    if provider == "fake":
        try:
            from langchain_core.language_models.fake_chat_models import (
                GenericFakeChatModel,
            )
        except ImportError as exc:
            raise SystemExit(
                "LangChain is not installed. Run:\n"
                "  python -m pip install -r examples/requirements-langchain.in"
            ) from exc

        return GenericFakeChatModel(messages=iter([FAKE_RESPONSE]))

    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit(
                "--provider openai requires OPENAI_API_KEY in the environment."
            )

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise SystemExit(
                "langchain-openai is not installed. Run:\n"
                "  python -m pip install -r examples/requirements-langchain.in"
            ) from exc

        return ChatOpenAI(model=model_name, temperature=temperature)

    raise ValueError(f"Unsupported provider: {provider}")


def build_chain(model):
    """Build a LangChain Expression Language chain."""
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
    except ImportError as exc:
        raise SystemExit(
            "LangChain is not installed. Run:\n"
            "  python -m pip install -r examples/requirements-langchain.in"
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a concise machine-learning analyst. Convert HAR "
                "experiment metrics into a short research note. Do not invent "
                "metrics that are not present in the JSON.",
            ),
            (
                "human",
                "Experiment metrics JSON:\n{metrics_json}\n\n"
                "Write three sections: Summary, Likely failure modes, Next actions.",
            ),
        ]
    )

    return prompt | model | StrOutputParser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use LangChain to summarize HAR experiment metrics."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        help="Optional path to a JSON file with experiment metrics.",
    )
    parser.add_argument(
        "--provider",
        choices=["fake", "openai"],
        default="fake",
        help="Use 'fake' for a deterministic local demo or 'openai' for a real model.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        help="OpenAI model name when --provider openai is used.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature when --provider openai is used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = load_metrics(args.metrics)
    metrics_json = json.dumps(metrics, indent=2, sort_keys=True)

    model = build_model(args.provider, args.model, args.temperature)
    chain = build_chain(model)
    report = chain.invoke({"metrics_json": metrics_json})

    print(report)


if __name__ == "__main__":
    main()
