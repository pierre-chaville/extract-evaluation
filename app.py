import asyncio
import json
import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from evaluator import Evaluator, UseCase, Solution, _values_equal
from data_loader import read_records_from_upload
from storage import (
    save_use_cases,
    load_use_cases,
    save_solutions,
    load_solutions,
    save_evaluation_run,
    list_evaluation_runs,
    load_evaluation_run,
)


APP_TITLE = "LLM Structured Extraction Evaluator"


load_dotenv()


def _init_session_state() -> None:
    if "use_cases" not in st.session_state:
        st.session_state.use_cases: Dict[str, UseCase] = load_use_cases()
    if "solutions" not in st.session_state:
        st.session_state.solutions: Dict[str, Solution] = load_solutions()
    if "last_results" not in st.session_state:
        st.session_state.last_results = None
    if "saved_runs" not in st.session_state:
        st.session_state.saved_runs = list_evaluation_runs()


def sidebar_controls() -> Tuple[int, float, int]:
    st.sidebar.header("Configuration")

    max_concurrency = st.sidebar.slider(
        "Max concurrency", min_value=1, max_value=32, value=8, help="Parallel requests"
    )
    request_timeout_sec = st.sidebar.slider(
        "Request timeout (sec)", min_value=5, max_value=120, value=45
    )
    per_case_limit = st.sidebar.number_input(
        "Per-use case evaluation limit (rows)", min_value=1, value=50, step=1
    )

    return max_concurrency, float(request_timeout_sec), int(per_case_limit)


def use_cases_section() -> None:
    st.subheader("Use Cases")
    st.caption(
        "Define a use case by providing a schema (fields to extract) and a sample dataset with inputs and expected JSON outputs."
    )

    with st.expander("Add new use case", expanded=False):
        new_name = st.text_input("Use case name", key="new_uc_name")
        schema_text = st.text_area(
            "Schema (JSON object mapping field -> type or description)",
            help='Example: {\n  "name": "string",\n  "age": "number",\n  "email": "string"\n}',
            height=140,
            key="new_uc_schema",
        )
        uploaded = st.file_uploader(
            "Upload dataset (CSV or JSONL). Must contain columns/keys: 'input' and 'expected' (expected is JSON).",
            type=["csv", "jsonl", "json"],
            key="new_uc_upload",
        )
        add_btn = st.button("Add use case", type="primary", key="btn_add_use_case")

        if add_btn:
            if not new_name:
                st.warning("Provide a name for the use case.")
            else:
                try:
                    schema_obj = json.loads(schema_text) if schema_text.strip() else {}
                except json.JSONDecodeError as e:
                    st.error(f"Invalid schema JSON: {e}")
                    return
                records = []
                if uploaded is not None:
                    try:
                        records = read_records_from_upload(uploaded)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Failed to read dataset: {e}")
                        return
                st.session_state.use_cases[new_name] = UseCase(
                    name=new_name,
                    schema=schema_obj,
                    records=records,
                )
                st.success(f"Use case '{new_name}' added with {len(records)} records.")
                save_use_cases(st.session_state.use_cases)

    if not st.session_state.use_cases:
        st.info("No use cases defined yet.")
        return

    for name, uc in st.session_state.use_cases.items():
        with st.expander(f"{name}", expanded=False):
            st.json(uc.schema, expanded=False)
            st.write(f"Records: {len(uc.records)}")
            if uc.records:
                preview_df = pd.DataFrame(
                    [
                        {
                            "input": r.get("input"),
                            "expected": json.dumps(
                                r.get("expected"), ensure_ascii=False
                            ),
                        }
                        for r in uc.records[:5]
                    ]
                )
                st.dataframe(preview_df, use_container_width=True)

            replace_file = st.file_uploader(
                f"Replace dataset for '{name}' (optional)",
                type=["csv", "jsonl", "json"],
                key=f"replace_{name}",
            )
            col_a, col_b = st.columns([1, 1])
            with col_a:
                if st.button(
                    f"Replace dataset for {name}", key=f"btn_replace_uc_{name}"
                ):
                    if replace_file is not None:
                        try:
                            st.session_state.use_cases[name].records = (
                                read_records_from_upload(replace_file)
                            )
                            st.success(
                                f"Replaced dataset. Now {len(st.session_state.use_cases[name].records)} records."
                            )
                            save_use_cases(st.session_state.use_cases)
                        except Exception as e:  # noqa: BLE001
                            st.error(f"Replace failed: {e}")
                    else:
                        st.warning("Upload a file first.")
            with col_b:
                if st.button(f"Delete {name}", key=f"btn_delete_uc_{name}"):
                    st.session_state.use_cases.pop(name, None)
                    save_use_cases(st.session_state.use_cases)
                    st.rerun()


def solutions_section(default_model: str = "gpt-4o-mini") -> None:
    st.subheader("Solutions")
    st.caption(
        "Each solution is a set of model and prompt parameters to extract fields as JSON. Add multiple solutions to compare."
    )

    with st.expander("Add new solution", expanded=False):
        sol_name = st.text_input("Solution name", key="new_sol_name")
        model = st.selectbox(
            "OpenAI model",
            options=[
                "gpt-5",
                "gpt-5-mini",
                "gpt-5-nano",
                "gpt-4.1",
                "gpt-4.1-mini",
                "gpt-4.1",
                "gpt-4o-mini",
                "gpt-4o"
            ],
            index=0,
            key="new_sol_model",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            key="new_sol_temp",
        )
        system_prompt = st.text_area(
            "System prompt",
            value=(
                "You are a precise information extraction engine. "
                "Your task is to extract the requested fields from the user input and return a valid JSON object only. "
                "If a field is not present, return null for that field. Do not add extra fields."
            ),
            height=120,
            key="new_sol_sys",
        )
        user_prompt_template = st.text_area(
            "User prompt template",
            value=(
                "Extract the following schema from the input.\n\n"
                "Schema (field: type/description):\n{schema}\n\n"
                "Input:\n{input}\n\n"
                "Return only a JSON object with exactly the schema fields."
            ),
            height=160,
            key="new_sol_user",
        )
        add_btn = st.button("Add solution", type="primary", key="btn_add_solution")

        if add_btn:
            if not sol_name:
                st.warning("Provide a name for the solution.")
            else:
                st.session_state.solutions[sol_name] = Solution(
                    name=sol_name,
                    model=model,
                    temperature=temperature,
                    system_prompt=system_prompt,
                    user_prompt_template=user_prompt_template,
                )
                st.success(f"Solution '{sol_name}' added.")
                save_solutions(st.session_state.solutions)

    if not st.session_state.solutions:
        st.info("No solutions defined yet.")
        return

    for name, sol in st.session_state.solutions.items():
        with st.expander(f"{name}", expanded=False):
            st.write(f"Model: {sol.model} | Temperature: {sol.temperature}")
            st.text_area(
                "System prompt",
                value=sol.system_prompt,
                height=100,
                disabled=True,
                key=f"sol_{name}_sys_prompt_display",
            )
            st.text_area(
                "User prompt template",
                value=sol.user_prompt_template,
                height=140,
                disabled=True,
                key=f"sol_{name}_user_prompt_display",
            )
            if st.button(f"Delete {name}", key=f"btn_delete_sol_{name}"):
                st.session_state.solutions.pop(name, None)
                save_solutions(st.session_state.solutions)
                st.rerun()


def run_evaluation_section(
    max_concurrency: int, timeout_sec: float, per_case_limit: int
) -> None:
    st.subheader("Run Evaluation")

    if not st.session_state.use_cases:
        st.info("Add at least one use case.")
        return
    if not st.session_state.solutions:
        st.info("Add at least one solution.")
        return

    selected_use_cases = st.multiselect(
        "Select use cases",
        options=list(st.session_state.use_cases.keys()),
        default=list(st.session_state.use_cases.keys()),
    )
    selected_solutions = st.multiselect(
        "Select solutions",
        options=list(st.session_state.solutions.keys()),
        default=list(st.session_state.solutions.keys()),
    )

    eval_btn = st.button("Run evaluation", type="primary", key="btn_run_evaluation")

    if eval_btn:
        if not os.environ.get("OPENAI_API_KEY"):
            st.error(
                "Set OPENAI_API_KEY in your environment or .env file before running."
            )
            return

        use_cases = [st.session_state.use_cases[name] for name in selected_use_cases]
        solutions = [st.session_state.solutions[name] for name in selected_solutions]

        evaluator = Evaluator(
            concurrency=max_concurrency,
            request_timeout_sec=timeout_sec,
            per_case_limit=per_case_limit,
        )

        with st.spinner(
            "Evaluating... This may take a while depending on dataset size."
        ):
            results = asyncio.run(evaluator.evaluate_all(use_cases, solutions))
            st.session_state.last_results = results

    if st.session_state.last_results:
        st.markdown("---")
        st.subheader("Results")

        # Summary table
        summary_rows = []
        for (uc_name, sol_name), res in st.session_state.last_results.items():
            row = {"use_case": uc_name, "solution": sol_name}
            row.update(res["metrics"])  # metrics dict
            summary_rows.append(row)
        summary_df = pd.DataFrame(summary_rows)
        if not summary_df.empty:
            # Display percentages for accuracy columns
            display_df = summary_df.copy()
            percent_cols = [
                c
                for c in display_df.columns
                if c == "exact_match_rate"
                or c == "micro_avg_field_accuracy"
                or c.startswith("acc_")
            ]
            for c in percent_cols:
                try:
                    display_df[c] = (display_df[c].astype(float) * 100).round(1).astype(
                        str
                    ) + "%"
                except Exception:
                    pass
            st.dataframe(display_df, use_container_width=True)

            # Bar chart: exact match rate across solutions (grouped by use case)
            if "exact_match_rate" in summary_df.columns:
                em_plot = (
                    alt.Chart(summary_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("solution:N", title="Solution"),
                        xOffset=alt.XOffset("use_case:N"),
                        y=alt.Y(
                            "exact_match_rate:Q",
                            title="Exact match rate",
                            scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format=".0%"),
                        ),
                        color=alt.Color("use_case:N", title="Use case"),
                        tooltip=[
                            "use_case",
                            "solution",
                            alt.Tooltip("exact_match_rate:Q", format=".1%"),
                        ],
                    )
                    .properties(height=260)
                )
                st.altair_chart(em_plot, use_container_width=True)

            # Plot: field-level accuracy by solution (fields overlaid in same graph, faceted by use case)
            field_cols = [c for c in summary_df.columns if c.startswith("acc_")]
            if field_cols:
                fields = [c[len("acc_") :] for c in field_cols]
                long_rows = []
                for _, r in summary_df.iterrows():
                    for f, c in zip(fields, field_cols):
                        long_rows.append(
                            {
                                "use_case": r["use_case"],
                                "solution": r["solution"],
                                "field": f,
                                "accuracy": float(r.get(c, 0.0) or 0.0),
                            }
                        )
                field_df = pd.DataFrame(long_rows)
                if not field_df.empty:
                    st.markdown("Field-level accuracy")
                    field_plot = (
                        alt.Chart(field_df)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("field:N", title="Field", sort=fields),
                            y=alt.Y(
                                "accuracy:Q",
                                title="Accuracy",
                                scale=alt.Scale(domain=[0, 1]),
                                axis=alt.Axis(format=".0%"),
                            ),
                            color=alt.Color("solution:N", title="Solution"),
                            detail="solution:N",
                            column=alt.Column("use_case:N", title="Use case"),
                            tooltip=[
                                "use_case",
                                "solution",
                                "field",
                                alt.Tooltip("accuracy:Q", format=".1%"),
                            ],
                        )
                        .properties(height=260)
                    )
                    st.altair_chart(field_plot, use_container_width=True)

        # Detailed per-pair results
        for (uc_name, sol_name), res in st.session_state.last_results.items():
            with st.expander(f"Details: {uc_name} × {sol_name}", expanded=False):
                st.write("Metrics:")
                st.json(res["metrics"], expanded=False)
                errs = res.get("errors", [])
                if errs:
                    st.write(f"Errors: {len(errs)}")
                examples = res.get("examples", [])
                if examples:
                    ex_df = pd.DataFrame(
                        [
                            {
                                "input": e.get("input"),
                                "expected": json.dumps(
                                    e.get("expected"), ensure_ascii=False
                                ),
                                "predicted": json.dumps(
                                    e.get("predicted"), ensure_ascii=False
                                ),
                                "is_exact_match": e.get("is_exact_match"),
                            }
                            for e in examples[:50]
                        ]
                    )
                    st.dataframe(ex_df, use_container_width=True)

                    # Field-by-field results
                    try:
                        schema_fields = list(
                            st.session_state.use_cases[uc_name].schema.keys()
                        )
                    except Exception:
                        schema_fields = []
                    if schema_fields:
                        ff_rows = []
                        for e in examples[:50]:
                            expected_obj = e.get("expected") or {}
                            predicted_obj = e.get("predicted") or {}
                            for field in schema_fields:
                                exp_val = expected_obj.get(field)
                                pred_val = predicted_obj.get(field)
                                is_correct = _values_equal(exp_val, pred_val)
                                ff_rows.append(
                                    {
                                        "input": e.get("input"),
                                        "field": field,
                                        "expected": json.dumps(
                                            exp_val, ensure_ascii=False
                                        ),
                                        "predicted": json.dumps(
                                            pred_val, ensure_ascii=False
                                        ),
                                        "is_correct": is_correct,
                                    }
                                )
                        if ff_rows:
                            ff_df = pd.DataFrame(ff_rows)
                            st.dataframe(ff_df, use_container_width=True)

        # Persist this evaluation run
        col1, _ = st.columns([1, 3])
        with col1:
            if st.button("Save this run", key="btn_save_run"):
                config = {
                    "selected_use_cases": selected_use_cases,
                    "selected_solutions": selected_solutions,
                    "per_case_limit": per_case_limit,
                    "timeout_sec": timeout_sec,
                }
                path = save_evaluation_run(st.session_state.last_results, config)
                st.success(f"Saved run: {path}")
                st.session_state.saved_runs = list_evaluation_runs()
    # Saved runs section (always visible)
    st.markdown("---")
    st.subheader("Saved runs")
    if st.session_state.saved_runs:
        runs_df = pd.DataFrame(st.session_state.saved_runs)[['created_at', 'config']]
        st.dataframe(runs_df, use_container_width=True)
        selected_row = st.selectbox(
            "Load run",
            options=list(range(len(st.session_state.saved_runs))),
            format_func=lambda i: f"{st.session_state.saved_runs[i]['created_at']}",
            key="select_saved_run",
        )
        if st.button("Load selected run", key="btn_load_run"):
            fpath = st.session_state.saved_runs[int(selected_row)]["file"]
            st.session_state.last_results = load_evaluation_run(fpath)
            st.rerun()
    else:
        st.info("No saved runs found.")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _init_session_state()

    st.title(APP_TITLE)
    st.caption(
        "Compare prompts and models for structured JSON extraction against gold-standard datasets."
    )

    max_concurrency, timeout_sec, per_case_limit = sidebar_controls()

    tabs = st.tabs(["Use Cases", "Solutions", "Evaluate"])
    with tabs[0]:
        use_cases_section()
    with tabs[1]:
        solutions_section()
    with tabs[2]:
        run_evaluation_section(max_concurrency, timeout_sec, per_case_limit)


if __name__ == "__main__":
    main()
