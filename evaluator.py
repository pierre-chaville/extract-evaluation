from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI


JsonDict = Dict[str, Any]


@dataclass
class UseCase:
    name: str
    schema: JsonDict
    records: List[JsonDict]  # each has keys: input (str), expected (dict)


@dataclass
class Solution:
    name: str
    model: str
    temperature: float
    system_prompt: str
    user_prompt_template: str


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip()
    return value


def _values_equal(expected: Any, predicted: Any) -> bool:
    expected = _normalize_value(expected)
    predicted = _normalize_value(predicted)
    if isinstance(expected, (int, float)) and isinstance(predicted, (int, float)):
        # Numeric tolerance
        return math.isclose(float(expected), float(predicted), rel_tol=1e-6, abs_tol=1e-6)
    return expected == predicted


def compute_metrics(schema: JsonDict, expected_list: List[JsonDict], predicted_list: List[JsonDict]) -> Dict[str, Any]:
    field_names = list(schema.keys())
    num_examples = len(expected_list)
    per_field_correct_counts: Dict[str, int] = {f: 0 for f in field_names}
    exact_match_count = 0

    for exp, pred in zip(expected_list, predicted_list):
        all_correct = True
        for field in field_names:
            exp_val = exp.get(field)
            pred_val = pred.get(field)
            is_correct = _values_equal(exp_val, pred_val)
            if is_correct:
                per_field_correct_counts[field] += 1
            else:
                all_correct = False
        if all_correct:
            exact_match_count += 1

    # Aggregate metrics
    per_field_accuracy = {
        f"acc_{field}": (per_field_correct_counts[field] / num_examples if num_examples else 0.0)
        for field in field_names
    }
    micro_avg_acc = sum(per_field_correct_counts.values()) / (num_examples * max(1, len(field_names))) if num_examples else 0.0
    exact_match_rate = exact_match_count / num_examples if num_examples else 0.0

    metrics: Dict[str, Any] = {
        "num_examples": num_examples,
        "exact_match_rate": exact_match_rate,
        "micro_avg_field_accuracy": micro_avg_acc,
    }
    metrics.update(per_field_accuracy)
    return metrics


def _extract_first_json(text: str) -> Optional[JsonDict]:
    # Try to find a JSON object substring
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:  # noqa: BLE001
            return None
    return None


class Evaluator:
    def __init__(
        self,
        concurrency: int = 8,
        request_timeout_sec: float = 45.0,
        per_case_limit: int = 50,
    ) -> None:
        self.client = AsyncOpenAI()
        self.semaphore = asyncio.Semaphore(concurrency)
        self.timeout = request_timeout_sec
        self.per_case_limit = per_case_limit

    async def _call_model(
        self, solution: Solution, schema: JsonDict, input_text: str
    ) -> Tuple[Optional[JsonDict], Optional[str]]:
        user_content = solution.user_prompt_template.format(
            schema=json.dumps(schema, ensure_ascii=False, indent=2),
            input=input_text,
        )
        try:
            print('-' * 100)
            print(f"Calling {solution.model} with temperature {solution.temperature}, user_content: {user_content}")
            async with self.semaphore:
                response = await asyncio.wait_for(
                    self.client.chat.completions.create(
                        model=solution.model,
                        temperature=solution.temperature,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": solution.system_prompt},
                            {"role": "user", "content": user_content},
                        ],
                    ),
                    timeout=self.timeout,
                )
        except Exception as e:  # noqa: BLE001
            print(f"Error calling {solution.model}: {e}")
            return None, f"API error: {e}"

        try:
            content = response.choices[0].message.content if response.choices else ""
            if not content:
                return None, "Empty response"
            try:
                data = json.loads(content)
            except Exception:
                data = _extract_first_json(content)
                if data is None:
                    return None, "Could not parse JSON from response"
            return data, None
        except Exception as e:  # noqa: BLE001
            return None, f"Parse error: {e}"

    async def evaluate_one(
        self, use_case: UseCase, solution: Solution
    ) -> Dict[str, Any]:
        limited_records = use_case.records[: self.per_case_limit]
        expected_list: List[JsonDict] = []
        predicted_list: List[JsonDict] = []
        errors: List[str] = []
        examples: List[Dict[str, Any]] = []

        async def _eval_record(record: JsonDict) -> None:
            input_text = str(record.get("input", ""))
            expected = record.get("expected", {})
            pred, err = await self._call_model(solution, use_case.schema, input_text)
            if err is not None or pred is None:
                errors.append(err or "Unknown error")
                # Use empty dict to avoid exceptions; still collect example
                pred = {}
            expected_list.append(expected)
            predicted_list.append(pred)
            is_exact = all(
                _values_equal(expected.get(field), pred.get(field)) for field in use_case.schema.keys()
            )
            examples.append(
                {
                    "input": input_text,
                    "expected": expected,
                    "predicted": pred,
                    "is_exact_match": is_exact,
                }
            )

        await asyncio.gather(*[_eval_record(r) for r in limited_records])

        metrics = compute_metrics(use_case.schema, expected_list, predicted_list)
        return {
            "metrics": metrics,
            "errors": errors,
            "examples": examples,
        }

    async def evaluate_all(
        self, use_cases: List[UseCase], solutions: List[Solution]
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        results: Dict[Tuple[str, str], Dict[str, Any]] = {}

        async def _run_pair(uc: UseCase, sol: Solution) -> None:
            res = await self.evaluate_one(uc, sol)
            results[(uc.name, sol.name)] = res

        await asyncio.gather(
            *[_run_pair(uc, sol) for uc in use_cases for sol in solutions]
        )
        return results


