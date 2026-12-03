# Farmer Query Understanding with a Small Language Model (SLM)

Assignment: *Small Language Models - Agriculture* (Task 1: understand the question).

A farmer types a raw question (Hindi, Gujarati, Roman script, or mixed). A small model
(Qwen2.5-0.5B + LoRA) returns structured JSON:

```json
{"crop": "Wheat", "query_category": "Plant Protection"}
```

## Status (honest summary)

| Part | Status |
|---|---|
| Task 1: crop + query_category | Code written. **Results: fill in after running** (see `docs/REPORT.md`) |
| Task 1: `specific_entity` | **Not done.** KCC has no such column, so there is no label to train on |
| Task 2: grounded answers + abstention | **Not done** (time) |
| Tokeniser / continued pretraining / Android GGUF | **Not done** |
| 4-bit quantisation + memory measurement | Supported by `predict.py` flags; numbers to be filled after running |

## AI tool disclosure

> EDIT THIS BEFORE SUBMITTING so that it is true for you.
> The first version of the scripts in `src/` was drafted with Claude (Anthropic's AI assistant).
> I then read, ran and tested them myself. Lines I changed: ______.
> The report and my 100-item test set were written by me.

## Setup

```bash
pip install -r requirements.txt     # Colab/Kaggle: a free T4 GPU is enough
```

## Reproduce

```bash
# 1. Data: download KCC from data.gov.in / AIKosh / Kaggle into data/raw/kcc.csv
#    (record the date and licence in docs/DATA_SOURCES.md)
python src/prepare_data.py --input data/raw/kcc.csv --out data/processed --own-test data/my_test_set.csv
#    -> train/val/test.jsonl + stats.json (duplicates removed, leakage removed)

# 2. Baselines
python src/baseline_retrieval.py --train data/processed/train.jsonl --test data/processed/test.jsonl --out outputs/pred_retrieval.jsonl
python src/predict.py --test data/processed/test.jsonl --out outputs/pred_base.jsonl --fewshot 3
python src/predict.py --model Qwen/Qwen2.5-7B-Instruct --load-4bit --fewshot 3 --test data/processed/test.jsonl --out outputs/pred_7b.jsonl

# 3. Train (about 15-30 min on a Colab T4 for a few thousand examples)
python src/finetune_lora.py --train data/processed/train.jsonl --val data/processed/val.jsonl --out outputs/adapter

# 4. Fine-tuned model, 4-bit to measure memory
python src/predict.py --adapter outputs/adapter --test data/processed/test.jsonl --out outputs/pred_finetuned.jsonl
python src/predict.py --adapter outputs/adapter --load-4bit --test data/processed/test.jsonl --out outputs/pred_finetuned_4bit.jsonl

# 5. Score (native script vs Roman script reported separately)
python src/evaluate.py outputs/pred_*.jsonl

# 6. Demo
python demo.py --adapter outputs/adapter
```

`data/sample_kcc.csv` is **synthetic** (made from templates). It only checks that the pipeline runs
end to end. Never report numbers from it.

## Repository map

| File | What it does |
|---|---|
| `src/prepare_data.py` | cleaning, banned-chemical filter, duplicate removal, split, contamination check |
| `src/utils.py` | text normalisation, script detection, similarity (character n-gram TF-IDF) |
| `src/baseline_retrieval.py` | no-model baseline: copy labels of the nearest training question |
| `src/finetune_lora.py` | LoRA fine-tuning, saves loss curve |
| `src/predict.py` | runs any model, saves predictions, speed and GPU memory |
| `src/evaluate.py` | crop accuracy and category macro-F1 per script |
| `demo.py` | type a question, get JSON |
| `docs/` | report, model card, data sources, test-set notes |

## Scope and safety

This model only classifies. It never generates an advisory answer, a chemical dose or a pre-harvest
interval. Rows mentioning banned/restricted chemicals are removed during data preparation (starter list
in `data/banned_chemicals.txt`, to be checked against the CIB&RC list). The demo prints where to get
human help (Kisan Call Centre / KVK) with every output.
