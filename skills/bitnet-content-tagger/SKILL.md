# BitNet Content Tagger

Use this local skill when you want BitNet on Apple Silicon to classify content against user-supplied criteria and return only approved labels and tags.

## Workflow

1. Define the allowed labels and tags in a JSON criteria file.
2. Run `scripts/classify_with_bitnet.py` with either a single content input or a batch JSONL file.
3. For harder cases, use multi-sample decoding with explicit seeds and `--aggregation union`.
4. Review the normalized JSON output and vote counts.

## Commands

Single-item classification:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/classify_with_bitnet.py \
  --criteria-file testdata/criteria.json \
  --content-file /abs/path/to/content.txt
```

Batch classification:

```bash
uv run --python 3.12 --with mlx --with mlx-lm \
  python scripts/classify_with_bitnet.py \
  --criteria-file testdata/criteria.json \
  --batch-file /abs/path/to/items.jsonl \
  --output-file /abs/path/to/results.json
```

Multi-sample recall mode:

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

## Output Contract

The classifier returns JSON with:

- `id`
- `labels`
- `tags`
- `confidence`
- `keywords`
- `summary`
- `rationale`
- `evidence`
- `sample_count`, `sample_seeds`, and vote maps when multi-sample aggregation is used

Labels and tags are filtered against the allowed vocabulary from the criteria file. If no label matches and `fallback_label` exists, the fallback is used.
