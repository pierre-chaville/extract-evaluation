from __future__ import annotations

import io
import json
from typing import Any, Dict, List

import pandas as pd


JsonDict = Dict[str, Any]


def _ensure_expected_is_json(obj: Any) -> Any:
    if isinstance(obj, str):
        obj = obj.strip()
        try:
            return json.loads(obj)
        except Exception:  # noqa: BLE001
            return obj
    return obj


def read_records_from_upload(upload) -> List[JsonDict]:
    """Read uploaded CSV/JSON/JSONL. Expect fields: 'input', 'expected'.

    - CSV: columns 'input' (str) and 'expected' (JSON string or object)
    - JSONL: each line a JSON object with the keys
    - JSON: an array of objects with the keys
    """
    name: str = getattr(upload, "name", "uploaded")
    content: bytes = upload.read()

    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
        if "input" not in df.columns or "expected" not in df.columns:
            raise ValueError("CSV must contain 'input' and 'expected' columns")
        records: List[JsonDict] = []
        for _, row in df.iterrows():
            records.append(
                {
                    "input": str(row["input"]),
                    "expected": _ensure_expected_is_json(row["expected"]),
                }
            )
        return records

    if name.endswith(".jsonl"):
        lines = content.decode("utf-8", errors="ignore").splitlines()
        records = []
        for line in lines:
            if not line.strip():
                continue
            obj = json.loads(line)
            if "input" not in obj or "expected" not in obj:
                raise ValueError("Each JSONL line must contain 'input' and 'expected'")
            obj["expected"] = _ensure_expected_is_json(obj["expected"])  # type: ignore[index]
            records.append(obj)
        return records

    if name.endswith(".json"):
        data = json.loads(content.decode("utf-8", errors="ignore"))
        if not isinstance(data, list):
            raise ValueError("JSON must be an array of objects")
        records = []
        for obj in data:
            if "input" not in obj or "expected" not in obj:
                raise ValueError("Each record must contain 'input' and 'expected'")
            obj["expected"] = _ensure_expected_is_json(obj["expected"])  # type: ignore[index]
            records.append(obj)
        return records

    raise ValueError("Unsupported file type. Use CSV, JSONL, or JSON.")


