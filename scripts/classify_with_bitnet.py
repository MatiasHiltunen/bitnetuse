#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler


DEFAULT_MODEL = "mlx-community/bitnet-b1.58-2B-4T-4bit"
CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class Choice:
    name: str
    description: str


class ModelOutputError(ValueError):
    def __init__(self, message: str, raw_response: str):
        super().__init__(message)
        self.raw_response = raw_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify and tag content with a local MLX BitNet model."
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--content", help="Inline content to classify.")
    input_group.add_argument("--content-file", type=Path, help="Text file to classify.")
    input_group.add_argument(
        "--batch-file",
        type=Path,
        help="JSON array or JSONL file with string items or {id, content} objects.",
    )
    parser.add_argument("--criteria-file", type=Path, required=True)
    parser.add_argument("--item-id", default="input-1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-keywords", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--sample-seeds",
        help="Comma-separated explicit seeds. Overrides --seed/--seed-step.",
    )
    parser.add_argument(
        "--aggregation",
        choices=["first", "union", "majority"],
        default="first",
        help="How to combine multi-sample outputs.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--min-tokens-to-keep", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--xtc-probability", type=float, default=0.0)
    parser.add_argument("--xtc-threshold", type=float, default=0.0)
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--include-raw-response", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if not any([args.content, args.content_file, args.batch_file]):
        parser.error("Provide --content, --content-file, or --batch-file.")
    args.sample_seeds = parse_sample_seeds(args.sample_seeds)
    if args.sample_seeds:
        if args.num_samples is None:
            args.num_samples = len(args.sample_seeds)
        elif args.num_samples != len(args.sample_seeds):
            parser.error("--num-samples must match the number of --sample-seeds.")
    if args.num_samples is None:
        args.num_samples = 1
    if args.num_samples < 1:
        parser.error("--num-samples must be at least 1.")
    return args


def parse_sample_seeds(raw_value: str | None) -> list[int] | None:
    if not raw_value:
        return None
    seeds = []
    for part in raw_value.split(","):
        text = part.strip()
        if text:
            seeds.append(int(text))
    return seeds or None


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc


def normalize_choices(raw_items: Any, field_name: str) -> list[Choice]:
    if not isinstance(raw_items, list) or not raw_items:
        raise SystemExit(f"Criteria field '{field_name}' must be a non-empty list.")
    choices: list[Choice] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        if isinstance(raw_item, str):
            name = raw_item.strip()
            description = ""
        elif isinstance(raw_item, dict):
            name = str(raw_item.get("name", "")).strip()
            description = str(raw_item.get("description", "")).strip()
        else:
            raise SystemExit(
                f"Criteria field '{field_name}' items must be strings or objects."
            )
        if not name:
            raise SystemExit(f"Criteria field '{field_name}' contains an empty name.")
        if name not in seen:
            choices.append(Choice(name=name, description=description))
            seen.add(name)
    return choices


def normalize_instructions(raw_items: Any) -> list[str]:
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        raise SystemExit("Criteria field 'instructions' must be a list when present.")
    instructions = []
    for raw_item in raw_items:
        text = str(raw_item).strip()
        if text:
            instructions.append(text)
    return instructions


def load_criteria(path: Path) -> dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, dict):
        raise SystemExit("Criteria file must contain a JSON object.")
    data["labels"] = normalize_choices(data.get("labels"), "labels")
    data["tags"] = normalize_choices(data.get("tags"), "tags")
    data["instructions"] = normalize_instructions(data.get("instructions", []))
    data["max_labels"] = int(data.get("max_labels", 3))
    data["max_tags"] = int(data.get("max_tags", 6))
    data["max_keywords"] = int(data.get("max_keywords", 6))
    fallback_label = data.get("fallback_label")
    data["fallback_label"] = str(fallback_label).strip() if fallback_label else None
    return data


def load_items(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.batch_file:
        return load_batch_items(args.batch_file)
    if args.content is not None:
        return [{"id": args.item_id, "content": args.content}]
    return [
        {
            "id": args.item_id,
            "content": args.content_file.read_text(encoding="utf-8"),
        }
    ]


def load_batch_items(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit(f"Batch file is empty: {path}")
    if path.suffix.lower() == ".json":
        raw_items = json.loads(text)
    else:
        raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(raw_items, list):
        raise SystemExit("Batch file must contain a JSON array or JSONL records.")
    items: list[dict[str, str]] = []
    for index, raw_item in enumerate(raw_items, start=1):
        if isinstance(raw_item, str):
            items.append({"id": f"item-{index}", "content": raw_item})
            continue
        if not isinstance(raw_item, dict):
            raise SystemExit("Batch items must be strings or objects.")
        item_id = str(raw_item.get("id") or f"item-{index}")
        content = str(raw_item.get("content", "")).strip()
        if not content:
            raise SystemExit(f"Batch item {item_id} is missing content.")
        items.append({"id": item_id, "content": content})
    return items


def format_choices(title: str, choices: list[Choice]) -> str:
    lines = [title]
    for choice in choices:
        if choice.description:
            lines.append(f"- {choice.name}: {choice.description}")
        else:
            lines.append(f"- {choice.name}")
    return "\n".join(lines)


def build_messages(item: dict[str, str], criteria: dict[str, Any]) -> list[dict[str, str]]:
    label_names = [choice.name for choice in criteria["labels"]]
    tag_names = [choice.name for choice in criteria["tags"]]
    rules = [
        "Use only names from the valid label names and valid tag names lists.",
        f"Return at most {criteria['max_labels']} labels.",
        f"Return at most {criteria['max_tags']} tags.",
        f"Return at most {criteria['max_keywords']} keywords.",
        "Each label item must contain only the bare allowed label name.",
        "Each tag item must contain only the bare allowed tag name.",
        "Each keyword must be a short phrase grounded in the content.",
        "Do not include descriptions or explanations inside labels or tags.",
        "Prefer precision over recall.",
        "Return JSON only.",
    ]
    if criteria.get("fallback_label"):
        rules.append(
            f"If no label clearly matches, return the fallback label '{criteria['fallback_label']}'."
        )
    rules.extend(criteria["instructions"])
    schema = {
        "labels": ["allowed-label-name"],
        "tags": ["allowed-tag-name"],
        "confidence": "low|medium|high",
        "keywords": ["short lowercase phrase"],
        "summary": "one sentence",
        "rationale": "brief explanation grounded in the content",
        "evidence": ["short snippet from the content"],
    }
    user_prompt = "\n\n".join(
        [
            f"Task: {criteria.get('task', 'Classify the content and assign tags.')}",
            "\n".join(f"- {rule}" for rule in rules),
            f"Valid label names:\n{json.dumps(label_names)}",
            f"Valid tag names:\n{json.dumps(tag_names)}",
            format_choices("Allowed labels:", criteria["labels"]),
            format_choices("Allowed tags:", criteria["tags"]),
            f"Output schema:\n{json.dumps(schema, indent=2)}",
            f"Item id: {item['id']}",
            f"Content:\n\"\"\"\n{item['content']}\n\"\"\"",
        ]
    )
    return [
        {
            "role": "system",
            "content": "You are a careful classification engine. Return only valid JSON.",
        },
        {"role": "user", "content": user_prompt},
    ]


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    decoder = json.JSONDecoder()
    for start_index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(cleaned[start_index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("Model did not return a JSON object.")


def recover_allowed_names(candidate_name: str, allowed_names: list[str]) -> list[str]:
    lowered = candidate_name.lower()
    recovered = []
    for allowed_name in allowed_names:
        pattern = rf"(?<![a-z0-9]){re.escape(allowed_name.lower())}(?![a-z0-9])"
        if re.search(pattern, lowered):
            recovered.append(allowed_name)
    return recovered


def normalize_names(raw_names: Any, allowed_names: list[str], limit: int) -> list[str]:
    allowed_lookup = {name.lower(): name for name in allowed_names}
    names: list[str] = []
    if isinstance(raw_names, list):
        candidates = raw_names
    elif isinstance(raw_names, str):
        candidates = [raw_names]
    else:
        candidates = []
    for candidate in candidates:
        if isinstance(candidate, dict):
            candidate_name = str(candidate.get("name", "")).strip()
        else:
            candidate_name = str(candidate).strip()
        canonical = allowed_lookup.get(candidate_name.lower())
        if canonical and canonical not in names:
            names.append(canonical)
        if canonical is None:
            for recovered_name in recover_allowed_names(candidate_name, allowed_names):
                if recovered_name not in names:
                    names.append(recovered_name)
                if len(names) >= limit:
                    break
        if len(names) >= limit:
            break
    return names


def normalize_confidence(raw_confidence: Any) -> str:
    value = str(raw_confidence or "medium").strip().lower()
    if value in {"low", "medium", "high"}:
        return value
    return "medium"


def normalize_keywords(raw_keywords: Any, limit: int) -> list[str]:
    if isinstance(raw_keywords, list):
        candidates = raw_keywords
    elif isinstance(raw_keywords, str):
        candidates = [part.strip() for part in raw_keywords.split(",")]
    else:
        candidates = []
    keywords = []
    seen: set[str] = set()
    for candidate in candidates:
        keyword = re.sub(r"\s+", " ", str(candidate).strip().strip("\"'")).lower()
        keyword = keyword.strip(" .,;:()[]{}")
        if not keyword:
            continue
        if keyword not in seen:
            keywords.append(keyword)
            seen.add(keyword)
        if len(keywords) >= limit:
            break
    return keywords


def normalize_evidence(raw_evidence: Any) -> list[str]:
    if not isinstance(raw_evidence, list):
        return []
    evidence = []
    for item in raw_evidence:
        text = str(item).strip()
        if text and text not in evidence:
            evidence.append(text)
    return evidence[:4]


def normalize_result(
    item_id: str,
    payload: dict[str, Any],
    criteria: dict[str, Any],
    raw_response: str,
    include_raw_response: bool,
) -> dict[str, Any]:
    label_names = [choice.name for choice in criteria["labels"]]
    tag_names = [choice.name for choice in criteria["tags"]]
    labels = normalize_names(payload.get("labels"), label_names, criteria["max_labels"])
    tags = normalize_names(payload.get("tags"), tag_names, criteria["max_tags"])
    if not labels and criteria.get("fallback_label") in label_names:
        labels = [criteria["fallback_label"]]
    if criteria.get("fallback_label") in labels and len(labels) > 1:
        labels = [label for label in labels if label != criteria["fallback_label"]]
    result = {
        "id": item_id,
        "labels": labels,
        "tags": tags,
        "confidence": normalize_confidence(payload.get("confidence")),
        "keywords": normalize_keywords(
            payload.get("keywords"),
            criteria["max_keywords"],
        ),
        "summary": str(payload.get("summary", "")).strip(),
        "rationale": str(payload.get("rationale", "")).strip(),
        "evidence": normalize_evidence(payload.get("evidence")),
    }
    if include_raw_response:
        result["raw_response"] = raw_response
    return result


def build_sampler(args: argparse.Namespace) -> Any:
    return make_sampler(
        temp=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        min_tokens_to_keep=args.min_tokens_to_keep,
        top_k=args.top_k,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
    )


def build_run_seeds(args: argparse.Namespace) -> list[int]:
    if args.sample_seeds:
        return list(args.sample_seeds)
    return [args.seed + index * args.seed_step for index in range(args.num_samples)]


def count_values(
    sample_results: list[dict[str, Any]],
    field_name: str,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sample in sample_results:
        counts.update(sample[field_name])
    return counts


def vote_threshold(sample_count: int, aggregation: str) -> int:
    if aggregation == "majority":
        return sample_count // 2 + 1
    return 1


def select_ranked_values(
    counts: Counter[str],
    allowed_order: list[str],
    limit: int,
    threshold: int,
) -> list[str]:
    order_lookup = {name: index for index, name in enumerate(allowed_order)}
    selected = [
        name
        for name, count in counts.items()
        if count >= threshold and name in order_lookup
    ]
    selected.sort(key=lambda name: (-counts[name], order_lookup[name], name))
    return selected[:limit]


def select_ranked_keywords(
    counts: Counter[str],
    limit: int,
    threshold: int,
) -> list[str]:
    selected = [keyword for keyword, count in counts.items() if count >= threshold]
    selected.sort(key=lambda keyword: (-counts[keyword], len(keyword), keyword))
    return selected[:limit]


def choose_representative_sample(
    sample_results: list[dict[str, Any]],
    labels: list[str],
    tags: list[str],
) -> dict[str, Any]:
    target_labels = set(labels)
    target_tags = set(tags)

    def sort_key(sample: dict[str, Any]) -> tuple[int, int, int, int]:
        overlap = len(target_labels.intersection(sample["labels"])) + len(
            target_tags.intersection(sample["tags"])
        )
        confidence = CONFIDENCE_RANK.get(sample["confidence"], 1)
        return (
            overlap,
            confidence,
            len(sample["evidence"]),
            len(sample["keywords"]),
        )

    return max(sample_results, key=sort_key)


def aggregate_samples(
    item_id: str,
    criteria: dict[str, Any],
    sample_results: list[dict[str, Any]],
    sample_seeds: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if len(sample_results) == 1 or args.aggregation == "first":
        result = dict(sample_results[0])
        if len(sample_results) > 1:
            result["sample_count"] = len(sample_results)
            result["sample_seeds"] = sample_seeds
            result["aggregation"] = args.aggregation
            if args.include_raw_response:
                result["samples"] = sample_results
        return result

    label_names = [choice.name for choice in criteria["labels"]]
    tag_names = [choice.name for choice in criteria["tags"]]
    threshold = vote_threshold(len(sample_results), args.aggregation)

    label_votes = count_values(sample_results, "labels")
    tag_votes = count_values(sample_results, "tags")
    keyword_votes = count_values(sample_results, "keywords")

    labels = select_ranked_values(
        label_votes,
        label_names,
        criteria["max_labels"],
        threshold,
    )
    if not labels and criteria.get("fallback_label") in label_names:
        labels = [criteria["fallback_label"]]
    if criteria.get("fallback_label") in labels and len(labels) > 1:
        labels = [label for label in labels if label != criteria["fallback_label"]]

    tags = select_ranked_values(
        tag_votes,
        tag_names,
        criteria["max_tags"],
        threshold,
    )
    keywords = select_ranked_keywords(
        keyword_votes,
        criteria["max_keywords"],
        threshold,
    )

    representative = choose_representative_sample(sample_results, labels, tags)
    result = {
        "id": item_id,
        "labels": labels,
        "tags": tags,
        "confidence": representative["confidence"],
        "keywords": keywords,
        "summary": representative["summary"],
        "rationale": representative["rationale"],
        "evidence": representative["evidence"],
        "sample_count": len(sample_results),
        "sample_seeds": sample_seeds,
        "aggregation": args.aggregation,
        "label_votes": dict(sorted(label_votes.items())),
        "tag_votes": dict(sorted(tag_votes.items())),
        "keyword_votes": dict(sorted(keyword_votes.items())),
    }
    if args.include_raw_response:
        result["samples"] = sample_results
    return result


def classify_item_once(
    item: dict[str, str],
    criteria: dict[str, Any],
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    prompt = tokenizer.apply_chat_template(
        build_messages(item, criteria),
        tokenize=False,
        add_generation_prompt=True,
    )
    raw_response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=args.max_tokens,
        sampler=build_sampler(args),
        verbose=args.verbose,
    )
    try:
        payload = extract_json_object(raw_response)
    except ValueError as exc:
        raise ModelOutputError(str(exc), raw_response) from exc
    return normalize_result(
        item_id=item["id"],
        payload=payload,
        criteria=criteria,
        raw_response=raw_response,
        include_raw_response=args.include_raw_response,
    )


def classify_item(
    item: dict[str, str],
    criteria: dict[str, Any],
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    sample_results = []
    sample_seeds = build_run_seeds(args)
    for sample_seed in sample_seeds:
        mx.random.seed(sample_seed)
        sample_results.append(
            classify_item_once(
                item=item,
                criteria=criteria,
                model=model,
                tokenizer=tokenizer,
                args=args,
            )
        )
    return aggregate_samples(
        item_id=item["id"],
        criteria=criteria,
        sample_results=sample_results,
        sample_seeds=sample_seeds,
        args=args,
    )


def main() -> None:
    args = parse_args()
    criteria = load_criteria(args.criteria_file)
    items = load_items(args)
    model, tokenizer = load(args.model)
    try:
        results = [
            classify_item(item, criteria, model, tokenizer, args) for item in items
        ]
    except ValueError as exc:
        raise SystemExit(f"Unable to parse model output as JSON: {exc}") from exc
    payload: Any = results if args.batch_file else results[0]
    rendered = json.dumps(payload, indent=2, ensure_ascii=True)
    print(rendered)
    if args.output_file:
        args.output_file.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
