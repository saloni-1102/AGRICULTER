# Report (<=4 pages)
1 Task & scope limits
2 Data: sources, licences, cleaning (raw->exact->near-dup counts from results/cleaning_log.json; MinHash 5-char shingles J>=0.85), contamination (results/contamination_check.json)
3 Method: base model & why, QLoRA params, loss curve (results/loss_log.json), one bug you debugged
4 Results: rows = NN baseline | 1.5B zero-shot | 7B zero-shot | fine-tuned; cols = category macro-F1 / crop acc, native vs Roman. ABSTENTION first, per language.
5 Error analysis (20 real errors) | 6 Efficiency (measured) | 7 Limitations + what is missing | Appendix: data sources
