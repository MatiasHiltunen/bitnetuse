# BitNet Usecase

Repo-local setup for running an MLX BitNet model on Apple Silicon and using it to classify content against explicit criteria and allowed tags.

## Model

- Runtime: `mlx` + `mlx-lm`
- Tested model: `mlx-community/bitnet-b1.58-2B-4T-4bit`
- Tested on: Apple Silicon (`arm64`)

## Quick Run

Single item:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/classify_with_bitnet.py \
  --criteria-file testdata/criteria.json \
  --content "Acme raised its full-year guidance after quarterly revenue grew 18%."
```

Batch:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/classify_with_bitnet.py \
  --criteria-file testdata/criteria.json \
  --batch-file testdata/content-items.jsonl \
  --output-file output/batch-results.json
```

Multi-sample recall mode for harder synonym cases:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/classify_with_bitnet.py \
  --criteria-file testdata/criteria-multilabel.json \
  --content "Engineers shipped an emergency update after researchers found a zero-day flaw." \
  --temperature 0.2 \
  --top-p 0.9 \
  --xtc-probability 0.25 \
  --xtc-threshold 0.1 \
  --sample-seeds 7,17,29 \
  --aggregation union
```

Limit probe with multi-label output and keywords:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/classify_with_bitnet.py \
  --criteria-file testdata/criteria-multilabel.json \
  --batch-file testdata/limit-cases.jsonl \
  --output-file output/limit-results.json
```

Hyperparameter matrix for a hard case:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/run_hparam_matrix.py \
  --config-file testdata/hparam-matrix-security-synonym.json \
  --output-file output/hparam-matrix-security-synonym.json
```

Expanded coverage sweep with additional sampler knobs:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/run_hparam_matrix.py \
  --config-file testdata/hparam-matrix-security-synonym-expanded.json \
  --output-file output/hparam-matrix-security-synonym-expanded.json
```

Focused neighborhood sweep around the only winning family:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/run_hparam_matrix.py \
  --config-file testdata/hparam-matrix-security-synonym-focused.json \
  --output-file output/hparam-matrix-security-synonym-focused.json
```

Seed sweep for the best-performing family:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/run_hparam_matrix.py \
  --config-file testdata/hparam-seed-sweep-security-synonym.json \
  --output-file output/hparam-seed-sweep-security-synonym.json
```

## Local Skill

The repo-local skill instructions are in `skills/bitnet-content-tagger/SKILL.md`.

## Notes

- The upstream `mlx-bitnet-gf3` marketplace entry was not installed as a Codex skill.
- The BitNet tokenizer currently emits a warning in this environment, but the model still loaded and generated successfully in testing.
- `union` aggregation improves tag recall on some hard cases, but it relies on at least one sample emitting the exact allowed tag.
