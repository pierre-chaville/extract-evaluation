# LLM Structured Extraction Evaluator

Compare prompts and OpenAI models for structured JSON extraction across multiple use cases with visual metrics.

## Features
- **Multiple use cases**: schema + gold dataset per use case
- **Multiple solutions**: model + prompts + temperature
- **Async evaluation**: configurable concurrency and timeout
- **Metrics**: field-level accuracy, micro-average, exact-match rate
- **Visualization**: interactive tables and Altair charts

## Data format
Upload datasets as CSV, JSONL, or JSON. Required fields per record:
- `input`: free-text input for the model
- `expected`: JSON object with fields matching your schema

Example CSV:
```csv
input,expected
"My name is Alice and I'm 34.","{\"name\": \"Alice\", \"age\": 34}"
"Contact me at bob@example.com.","{\"name\": null, \"age\": null, \"email\": \"bob@example.com\"}"
```

A ready-to-use sample dataset is included at `extract-evaluation/samples/person_extraction.jsonl`.

## Quickstart
1. Create and activate a virtual environment.
2. Install dependencies:
```bash
python -m pip install -r extract-evaluation/requirements.txt
```
3. Run the app:
```bash
streamlit run extract-evaluation/app.py
```
4. In the sidebar, set your OpenAI API Key (or export `OPENAI_API_KEY`).
5. Create use cases and solutions, then run evaluation in the Evaluate tab.

## Notes
- Only OpenAI Chat Completions API is used.
- The app enforces `response_format={"type": "json_object"}` and also robustly extracts JSON from responses.
- Metrics treat missing fields as incorrect and use tolerance for numeric equality.
