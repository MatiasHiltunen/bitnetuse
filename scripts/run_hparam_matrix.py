#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = SCRIPT_DIR / "classify_with_bitnet.py"


def load_classifier_module() -> Any:
    spec = importlib.util.spec_from_file_location("bitnet_classifier", CLASSIFIER_PATH)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Unable to import classifier module from {CLASSIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a small hyperparameter matrix for one BitNet classification case."
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        required=True,
        help="JSON config describing the target case and parameter grid.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Where to write the matrix results JSON.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def expand_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = [
        "max_tokens",
        "temperature",
        "top_p",
        "min_p",
        "min_tokens_to_keep",
        "top_k",
        "xtc_probability",
        "xtc_threshold",
    ]
    value_lists = [grid.get(key, [default_value(key)]) for key in keys]
    combinations = []
    for values in itertools.product(*value_lists):
        combinations.append(dict(zip(keys, values)))
    return combinations


def expand_param_sets(param_sets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    combinations = []
    for raw_params in param_sets:
        params = {key: default_value(key) for key in default_keys()}
        params.update(raw_params)
        combinations.append(params)
    return combinations


def default_keys() -> list[str]:
    return [
        "max_tokens",
        "temperature",
        "top_p",
        "min_p",
        "min_tokens_to_keep",
        "top_k",
        "xtc_probability",
        "xtc_threshold",
    ]


def default_value(key: str) -> Any:
    defaults = {
        "max_tokens": 256,
        "temperature": 0.0,
        "top_p": 0.0,
        "min_p": 0.0,
        "min_tokens_to_keep": 1,
        "top_k": 0,
        "xtc_probability": 0.0,
        "xtc_threshold": 0.0,
    }
    return defaults[key]


def load_target_item(module: Any, config: dict[str, Any]) -> dict[str, str]:
    items = module.load_batch_items(Path(config["batch_file"]))
    target_id = config["item_id"]
    for item in items:
        if item["id"] == target_id:
            return item
    raise SystemExit(f"Target item id not found in batch file: {target_id}")


def make_run_args(params: dict[str, Any], seed: int) -> SimpleNamespace:
    return SimpleNamespace(
        max_tokens=int(params["max_tokens"]),
        max_keywords=6,
        seed=seed,
        seed_step=1,
        num_samples=1,
        sample_seeds=[seed],
        aggregation="first",
        temperature=float(params["temperature"]),
        top_p=float(params["top_p"]),
        min_p=float(params["min_p"]),
        min_tokens_to_keep=int(params["min_tokens_to_keep"]),
        top_k=int(params["top_k"]),
        xtc_probability=float(params["xtc_probability"]),
        xtc_threshold=float(params["xtc_threshold"]),
        include_raw_response=True,
        verbose=False,
    )


def score_result(
    result: dict[str, Any],
    expected_labels: list[str],
    expected_tags: list[str],
    expected_keywords: list[str],
) -> dict[str, Any]:
    matched_labels = sorted(set(result["labels"]).intersection(expected_labels))
    matched_tags = sorted(set(result["tags"]).intersection(expected_tags))
    lowered_keywords = [keyword.lower() for keyword in result["keywords"]]
    matched_keywords = []
    for keyword in expected_keywords:
        keyword_lower = keyword.lower()
        if any(keyword_lower in candidate or candidate in keyword_lower for candidate in lowered_keywords):
            matched_keywords.append(keyword)
    label_score = 50.0 * (len(matched_labels) / max(len(expected_labels), 1))
    tag_score = 40.0 * (len(matched_tags) / max(len(expected_tags), 1))
    keyword_score = 10.0 * (len(matched_keywords) / max(len(expected_keywords), 1))
    total_score = round(label_score + tag_score + keyword_score, 2)
    return {
        "total_score": total_score,
        "matched_labels": matched_labels,
        "matched_tags": matched_tags,
        "matched_keywords": matched_keywords,
    }


def failed_run_payload(
    item_id: str,
    error: Exception,
    raw_response: str = "",
) -> dict[str, Any]:
    return {
        "id": item_id,
        "labels": [],
        "tags": [],
        "confidence": "low",
        "keywords": [],
        "summary": "",
        "rationale": "",
        "evidence": [],
        "error": str(error),
        "raw_response": raw_response,
    }


def main() -> None:
    args = parse_args()
    config = read_json(args.config_file)
    module = load_classifier_module()
    criteria = module.load_criteria(Path(config["criteria_file"]))
    item = load_target_item(module, config)
    model, tokenizer = module.load(config.get("model", module.DEFAULT_MODEL))

    if "param_sets" in config:
        combos = expand_param_sets(config["param_sets"])
    else:
        combos = expand_grid(config["grid"])
    seeds = [int(seed) for seed in config.get("seeds", [7])]
    expected_labels = [str(label) for label in config.get("expected_labels", [])]
    expected_tags = [str(tag) for tag in config.get("expected_tags", [])]
    expected_keywords = [str(keyword) for keyword in config.get("expected_keywords", [])]

    runs = []
    for combo_index, params in enumerate(combos, start=1):
        combo_seeds = [0] if float(params["temperature"]) == 0.0 else seeds
        for seed in combo_seeds:
            run_args = make_run_args(params, seed)
            started = time.perf_counter()
            raw_response = ""
            error_text = None
            try:
                result = module.classify_item(
                    item=item,
                    criteria=criteria,
                    model=model,
                    tokenizer=tokenizer,
                    args=run_args,
                )
            except Exception as exc:
                raw_response = getattr(exc, "raw_response", "")
                error_text = str(exc)
                result = failed_run_payload(
                    item_id=item["id"],
                    error=exc,
                    raw_response=raw_response,
                )
            elapsed = round(time.perf_counter() - started, 3)
            score = score_result(
                result=result,
                expected_labels=expected_labels,
                expected_tags=expected_tags,
                expected_keywords=expected_keywords,
            )
            runs.append(
                {
                    "combo_index": combo_index,
                    "seed": seed,
                    "params": params,
                    "elapsed_seconds": elapsed,
                    "score": score,
                    "error": error_text,
                    "result": {
                        key: value
                        for key, value in result.items()
                        if key not in {"raw_response", "error"}
                    },
                    "raw_response": result.get("raw_response", ""),
                }
            )

    runs.sort(
        key=lambda run: (
            -run["score"]["total_score"],
            run["params"]["temperature"],
            run["params"]["top_p"],
            run["params"]["min_p"],
            run["params"]["top_k"],
            run["params"]["max_tokens"],
            run["elapsed_seconds"],
        )
    )
    payload = {
        "target": {
            "name": config.get("name", "unnamed-matrix"),
            "item_id": config["item_id"],
            "criteria_file": config["criteria_file"],
            "batch_file": config["batch_file"],
            "expected_labels": expected_labels,
            "expected_tags": expected_tags,
            "expected_keywords": expected_keywords,
        },
        "summary": {
            "num_param_combos": len(combos),
            "num_runs": len(runs),
            "best_score": runs[0]["score"]["total_score"] if runs else 0.0,
            "best_params": runs[0]["params"] if runs else {},
            "best_result": runs[0]["result"] if runs else {},
        },
        "runs": runs,
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=True)
    print(rendered)
    args.output_file.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
