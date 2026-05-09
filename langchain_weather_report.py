#!/usr/bin/env python3
"""LangChain example that pulls data from a weather API and summarizes it.

Default usage runs with LangChain's fake chat model, so it does not make an LLM
API call:

    python langchain_weather_report.py

Use a real OpenAI-backed chat model instead:

    OPENAI_API_KEY=... python langchain_weather_report.py --provider openai
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import requests


FAKE_RESPONSE = """Summary:
Today is mild with a comfortable temperature range and light winds.

Notable conditions:
- No severe weather indicated.
- Precipitation chances are low.

Suggested actions:
- Light layers are enough for outdoor activity.
- No weather-driven changes needed for plans."""


def fetch_weather(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch current and daily weather data from Open-Mete."""
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,wind_speed_10m,precipitation",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        },
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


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
                "  python -m pip install -r requirements-langchain.in"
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
                "  python -m pip install -r requirements-langchain.in"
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
            "  python -m pip install -r requirements-langchain.in"
        ) from exc

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a concise weather analyst. Summarize the weather data "
                "without inventing values.",
            ),
            (
                "human",
                "Weather API JSON:\n{weather_json}\n\n"
                "Write three sections: Summary, Notable conditions, Suggested actions.",
            ),
        ]
    )

    return prompt | model | StrOutputParser()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use LangChain to summarize weather data from an API."
    )
    parser.add_argument("--lat", type=float, default=40.7128)
    parser.add_argument("--lon", type=float, default=-74.0060)
    parser.add_argument(
        "--provider",
        choices=["fake", "openai"],
        default="fake",
        help="Use 'fake' for a deterministic demo or 'openai' for a real model.",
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
    weather = fetch_weather(args.lat, args.lon)
    weather_json = json.dumps(weather, indent=2, sort_keys=True)

    model = build_model(args.provider, args.model, args.temperature)
    chain = build_chain(model)
    report = chain.invoke({"weather_json": weather_json})

    print(report)


if __name__ == "__main__":
    main()
