from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

from evaluator import UseCase, Solution


BASE_DIR = os.path.join(os.path.dirname(__file__), "storage")
USE_CASES_FILE = os.path.join(BASE_DIR, "use_cases.json")
SOLUTIONS_FILE = os.path.join(BASE_DIR, "solutions.json")
EVALS_DIR = os.path.join(BASE_DIR, "evaluations")


def _ensure_dirs() -> None:
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(EVALS_DIR, exist_ok=True)


def save_use_cases(use_cases: Dict[str, UseCase]) -> None:
    _ensure_dirs()
    serializable = {
        name: {"name": uc.name, "schema": uc.schema, "records": uc.records}
        for name, uc in use_cases.items()
    }
    with open(USE_CASES_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def load_use_cases() -> Dict[str, UseCase]:
    _ensure_dirs()
    if not os.path.exists(USE_CASES_FILE):
        return {}
    with open(USE_CASES_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    result: Dict[str, UseCase] = {}
    for name, obj in data.items():
        result[name] = UseCase(name=obj.get("name", name), schema=obj.get("schema", {}), records=obj.get("records", []))
    return result


def save_solutions(solutions: Dict[str, Solution]) -> None:
    _ensure_dirs()
    serializable = {
        name: {
            "name": sol.name,
            "model": sol.model,
            "temperature": sol.temperature,
            "system_prompt": sol.system_prompt,
            "user_prompt_template": sol.user_prompt_template,
        }
        for name, sol in solutions.items()
    }
    with open(SOLUTIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def load_solutions() -> Dict[str, Solution]:
    _ensure_dirs()
    if not os.path.exists(SOLUTIONS_FILE):
        return {}
    with open(SOLUTIONS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    result: Dict[str, Solution] = {}
    for name, obj in data.items():
        result[name] = Solution(
            name=obj.get("name", name),
            model=obj.get("model", "gpt-4o-mini"),
            temperature=float(obj.get("temperature", 0.0)),
            system_prompt=obj.get("system_prompt", ""),
            user_prompt_template=obj.get("user_prompt_template", ""),
        )
    return result


def save_evaluation_run(
    results: Dict[Tuple[str, str], Dict[str, Any]],
    config: Dict[str, Any],
) -> str:
    _ensure_dirs()
    created_at = datetime.utcnow().isoformat() + "Z"
    # Convert tuple keys to strings for JSON
    results_str_keys = {f"{uc}|||{sol}": val for (uc, sol), val in results.items()}
    payload = {
        "created_at": created_at,
        "config": config,
        "results": results_str_keys,
    }
    fname = f"run_{created_at.replace(':', '').replace('-', '').replace('.', '')}.json"
    fpath = os.path.join(EVALS_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return fpath


def list_evaluation_runs() -> List[Dict[str, Any]]:
    _ensure_dirs()
    runs: List[Dict[str, Any]] = []
    if not os.path.exists(EVALS_DIR):
        return runs
    for fname in sorted(os.listdir(EVALS_DIR), reverse=True):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(EVALS_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            runs.append({
                "file": fpath,
                "created_at": data.get("created_at"),
                "config": data.get("config", {}),
            })
        except Exception:
            continue
    return runs


def load_evaluation_run(file_path: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results_raw = data.get("results", {})
    # Convert back to tuple keys
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, val in results_raw.items():
        if "|||" in key:
            uc, sol = key.split("|||", 1)
        else:
            parts = key.split("::", 1)
            uc, sol = parts[0], (parts[1] if len(parts) > 1 else "")
        results[(uc, sol)] = val
    return results


