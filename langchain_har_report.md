# LangChain HAR Report Example

This example uses LangChain to turn HAR experiment metrics into a short analysis
note. It is intentionally separate from the main TensorFlow requirements because
modern LangChain requires Python 3.10+.

Install the optional dependencies:

```bash
python -m pip install -r examples/requirements-langchain.in
```

Run the deterministic local demo:

```bash
python examples/langchain_har_report.py
```

Use your own metrics JSON:

```bash
python examples/langchain_har_report.py --metrics outputs/my_metrics.json
```

Use a real OpenAI-backed chat model:

```bash
OPENAI_API_KEY=... python examples/langchain_har_report.py --provider openai
```

The script demonstrates the standard LangChain chain shape:

```python
prompt | model | StrOutputParser()
```

The default `fake` provider is useful for checking that the LangChain plumbing
works without paying for or depending on an external model call. Use
`--provider openai` when you want the response to be generated from the supplied
metrics.
