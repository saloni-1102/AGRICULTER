# Kisan-SLM: offline farmer-query understanding + grounded answers (Indian languages)

STATUS (fill honestly): Task 1 [ ]  Task 2 [ ]  GGUF/phone [ ]

## Reproduce (Colab/Kaggle T4)
```
pip install -r requirements.txt
# 1 data: download KCC csv (data.gov.in / AIKosh); record date+licence in docs/DATA_SOURCES.md
python src/clean_kcc.py --csv kcc.csv --states "GUJARAT,MAHARASHTRA" --c_state StateName --c_crop Crop --c_cat QueryType --c_q QueryText --c_ans KccAns   # CHECK real column names
python src/make_splits.py                       # -> results/contamination_check.json
python src/romanize.py data/train.jsonl data/train_aug.jsonl
# 2 baselines (all three required)
python src/eval_task1.py --system baseline --test data/test_100_hand.jsonl --name nn_baseline
python src/eval_task1.py --system hf --model Qwen/Qwen2.5-1.5B-Instruct --test data/test_100_hand.jsonl --name base_zero
python src/eval_task1.py --system hf --model Qwen/Qwen2.5-7B-Instruct --load4bit --test data/test_100_hand.jsonl --name 7b_zero
# 3 train + eval
python src/train_sft.py --base Qwen/Qwen2.5-1.5B-Instruct
python src/eval_task1.py --system hf --model Qwen/Qwen2.5-1.5B-Instruct --adapter results/adapter --test data/test_100_hand.jsonl --name sft
# 4 task 2
python src/make_task2_data.py && python src/train_sft.py --task2 data/task2_sft.jsonl
python src/eval_task2.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter results/adapter --name sft
# 5 export: merge adapter -> llama.cpp convert_hf_to_gguf.py -> llama-quantize Q4_K_M -> src/demo.py
```
`data/test_100_hand.jsonl`: 100 items YOU label by hand (>=40 real Roman/mixed, with typos). Fields: query, crop, query_category, specific_entity, script. Notes in docs/LABEL_NOTES.md.

## Measured (replace with real numbers; leave blank if not measured)
GPU mem (GB): __   CPU tok/s (machine: __): __   GGUF size: __   Quantisation quality loss: __

## AI tool disclosure
Initial scaffold generated with Claude (Anthropic). I changed/reviewed: __ . I can explain every line.
