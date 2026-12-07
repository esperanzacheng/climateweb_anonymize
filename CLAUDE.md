# CLAUDE.md — AAAI Tweet Dataset Anonymization Project

## Goal
Anonymize sensitive identifiers (PII, Personally Identifiable Information) in the tweet dataset.

## Files
| File | Description |
|---|---|
| tweets_proactive_merged_with_comm_type.parquet | Main tweet dataset (2,107,128 rows; created_at spans 2019–2022; NO raw tweet text column) |
| user_communities_leiden.csv | User-level communities (Leiden clustering); no date column |
| climateweb.dump | Neo4j dump (block format, Enterprise only). Labels User/Tweet/Reply; Tweet.conversation_id and Reply.reply_id are unique; both have a text property |
| add_text_from_neo4j.py | Queries a running Neo4j loaded from climateweb.dump and adds the text column to the sample CSV |
| main_submitted.tex | Submitted paper source |
| Text_Anonymization.pptx.pdf | Text anonymization slides |
| sample_by_year.py | Stratified sample: 300 unique tweets (one row per tweet_id) per year, all years, SEED = 42 |
| anonymize_presidio.py | Anonymization pipeline per paper Appendix. --version v1 = ids, time, text (spaCy+Presidio+regex); v2 = llm_filter, paraphrase (local Gemma4-31B) on the v1 output |
| anonymize_hpc.py | Self-contained copy of the pipeline for bwUniCluster 3.0 (no import from anonymize_presidio.py; keep both in sync when changing stage logic). LLM stages via vLLM offline on H100, resumable llm_cache/ |
| sentiment_compare.py | Re-runs sentiment with the model the original code used (cardiffnlp/twitter-roberta-base-sentiment-latest, per UMA_TP_ClimateWeb Sen_TM.ipynb; the paper text says XLM-T) on original vs anonymized CSVs; writes sentiment_comparison.csv + _summary.txt |
| hpc/ | config.sh, setup_env.sh (login node), submit_v1.sh (cpu), submit_v2.sh (GPU stages on the v1 output); both accept --test and --input, README.md |
| prompts/ | LLM filter prompts; *_v1 extracted verbatim from main_submitted.tex, *_v2/_v3 generated paraphrases (prompt versions, unrelated to pipeline v1/v2) |

## Decisions
- Naming: v1 = ids, time, text (CPU); v2 = llm_filter, paraphrase on the v1 output (GPU). The v2 file is the fully anonymized dataset. There is no v3.
- Where the slides and the paper disagree, follow the paper (main_submitted.tex).
- Timestamp: only remove minutes and seconds (no extra hour removal).
- Embedding-based validation is out of scope for now.
- Text stage backfill (not in paper): leftover precomputed ner_person/norp/org/loc/fac/date values are replaced by tags in text; those ner_* columns are turned into tag lists. Other ner_* columns unchanged.
- Output of anonymize_presidio.py is CSV.
- Keep GPE (city / country) in text; no public-figure allow-list.
- id_mappings/ holds the original-to-pseudonym maps: internal only, never release.

## Rules
- **All generated files (.py, .tex, .md, etc.) must be written entirely in English** — code, comments, docstrings, printed messages, and document text.
- Chat replies to the user: Taiwan Traditional Chinese, concise, prefer tables.
- Never overwrite original data files; save processed results as new files (e.g. `_anonymized` suffix).
- Explain an abbreviation's full name the first time it is used.
