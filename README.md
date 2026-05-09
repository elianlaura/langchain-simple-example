# LangChain Simple Examples

Small and self-contained LangChain demos for summarizing Human Activity Recognition
(HAR) experiment metrics and for generating a weather report summary.
This project reflects the strength of my skills and knowledge acquired from the
Coursera DeepLearning.ai course "Generative AI with Large Language Models".

## Requirements

- Python 3.10+
- Optional: OpenAI API key for the real model path

Install dependencies:

```bash
python -m pip install -r requirements-langchain.in
```

## HAR Metrics Report

Run the deterministic local demo (no API calls):

```bash
python langchain_har_report.py
```

Use your own metrics JSON:

```bash
python langchain_har_report.py --metrics outputs/my_metrics.json
```

Use a real OpenAI-backed chat model:

```bash
OPENAI_API_KEY=... python langchain_har_report.py --provider openai
```

## Weather Report

Run the deterministic local demo (no API calls):

```bash
python langchain_weather_report.py
```

Use a real OpenAI-backed chat model:

```bash
OPENAI_API_KEY=... python langchain_weather_report.py --provider openai
```

Override location (defaults to New York City):

```bash
python langchain_weather_report.py --lat 40.7128 --lon -74.0060
```

## Notes

- The default provider is `fake`, which uses a deterministic response for quick
  local checks.
- The weather demo calls the Open-Meteo API; no API key is required for the
  weather data itself.
