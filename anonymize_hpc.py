"""
HPC version of anonymize_presidio.py for bwUniCluster 3.0 (Slurm).

Self-contained: no import from anonymize_presidio.py. The ids, time and text
stages (incl. the ner_* backfill) are copies of the local pipeline, so both give
the same results. What differs from the local version:

  * LLM stages run in-process with vLLM offline batched inference on the job's
    GPUs (no HTTP server, no open ports, no data leaves the node).
  * Model weights are read from a local directory in your workspace; the job
    runs with HF_HUB_OFFLINE=1, so compute nodes never need internet access.
  * spaCy uses all CPU cores Slurm gives the job (SLURM_CPUS_PER_TASK).
  * LLM results are cached per text in --cache-dir (JSONL). If a job hits the
    wall-time limit, resubmit it and it continues where it stopped.

Submit jobs with hpc/submit_v1.sh (CPU) and hpc/submit_v2.sh (GPU); one-time setup: see hpc/README.md

Versions:
  v1  ids, time, text            (CPU)
  v2  llm_filter, paraphrase     (GPU, reads the v1 output)
  Run v1 first, then v2 on its output: the v2 file is the fully anonymized dataset.
  The whole pipeline in one job is still possible with
  --stages ids,time,text,llm_filter,paraphrase

Usage (inside a Slurm job, as started by hpc/submit_v1.sh / hpc/submit_v2.sh):
  python anonymize_hpc.py --input data.csv --version v1
  python anonymize_hpc.py --input data_anonymized_v1.csv --version v2 --model-dir "$WS/models/gemma"

Outputs (original files are never modified):
  <output-dir>/<input>_anonymized_<version>.csv
  for v2 the "_anonymized_v1" part of the input name is replaced:
  data_anonymized_v1.csv -> data_anonymized_v2.csv
"""
import argparse
import hashlib
import json
import os
import random
import re
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SPACY_MODEL = "en_core_web_lg"
TEXT_COL = "text"   # every input file is expected to have this column
LANGUAGE = "en"

# Text stage, step 1: spaCy labels -> tag (GPE intentionally not listed: cities are kept)
SPACY_TAGS = {
    "PERSON": "<Person>",
    "NORP": "<Norp>",
    "ORG": "<Org>",
    "LOC": "<Loc>",
    "FAC": "<Fac>",
    "DATE": "<Date>",
}
# Text stage, step 2: Presidio built-ins -> tag
PRESIDIO_TAGS = {
    "EMAIL_ADDRESS": "<E-MAIL>",
    "PHONE_NUMBER": "<PHONE_NUMBER>",
    "URL": "<URL>",
    "IP_ADDRESS": "<IP_ADDRESS>",
    "US_SSN": "<US_SSN>",
    "US_PASSPORT": "<US_PASSPORT>",
    "CREDIT_CARD": "<CREDIT_CARD>",
    "IBAN_CODE": "<IBAN_CODE>",
    "CRYPTO": "<CRYPTO>",
}
# Text stage, step 3: regex pass, applied in this order (patterns from the paper)
REGEX_PASS = [
    ("<E-MAIL>", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("<MENTION>", r"(?<![A-Za-z0-9._%+-])@[A-Za-z0-9_.-]+[A-Za-z0-9_]"),
    ("<URL>", r"\b(?:https?://|www\.)[-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}"
              r"(?:[-a-zA-Z0-9()@:%_+.~#?&/=]*)"),
    ("<HASHTAG>", r"(?<!\w)#[A-Za-z0-9_-]+"),
]

# Text stage, step 4: precomputed ner_* columns -> tag (backfill + column anonymization)
NER_COL_TAGS = {
    "ner_person": "<Person>",
    "ner_norp": "<Norp>",
    "ner_org": "<Org>",
    "ner_loc": "<Loc>",
    "ner_fac": "<Fac>",
    "ner_date": "<Date>",
}
NER_SEPARATOR = ", "
NER_MIN_LEN = 2   # ignore one-character fragments when backfilling

# LLM stages
REDACTED_TEXT = "<TEXT>"
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
FILTER_CATEGORIES = ["crime", "minors", "self_harm"]   # prompts/<category>_v1.txt (from the paper)
PROMPT_VERSIONS = 3                                     # v1 original + 2 paraphrased versions

PROMPT_PARAPHRASE_INSTRUCTION = """Rewrite the following classifier prompt in different wording.
Strict rules:
- Keep exactly the same meaning, categories, category names and decision rules.
- Keep the "SYSTEM:" and "USER:" section markers.
- Keep the JSON output format exactly as it is.
- Keep the placeholder {text} exactly once, unchanged.
Output only the rewritten prompt, nothing else.

PROMPT:
"""

TEXT_PARAPHRASE_SYSTEM = """You paraphrase social media posts for a privacy-preserving research dataset.
Rules:
- Preserve the meaning, stance, sentiment and tone of the post.
- Keep every placeholder tag (for example <Person>, <Org>, <URL>, <MENTION>, <HASHTAG>) exactly as written.
- Do not add names, places, dates, numbers or facts that are not in the post.
- Output only the paraphrased post, nothing else."""

# HPC-specific settings
FILTER_MAX_TOKENS = 256
PARAPHRASE_MAX_TOKENS = 512
FILTER_RETRIES = 3          # unparseable answers are re-asked; still unparseable -> redact (fail safe)
LLM_CHUNK = 20_000          # conversations per vLLM call; results are cached after each chunk


# ---------------------------------------------------------------------------
# Stage: ids
# ---------------------------------------------------------------------------
def load_or_extend_mapping(values: pd.Series, path: Path, prefix: str) -> dict:
    """Map every original ID to a random unique pseudonym; reuse an existing mapping file."""
    mapping = {}
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        mapping = dict(zip(old["original"], old["pseudonym"]))
    new_values = [v for v in pd.unique(values.dropna().astype(str)) if v not in mapping]
    if new_values:
        start = len(mapping)
        new_ids = list(range(start, start + len(new_values)))
        random.SystemRandom().shuffle(new_ids)   # not seeded: must not be reproducible
        mapping.update({v: f"{prefix}{i:09d}" for v, i in zip(new_values, new_ids)})
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"original": list(mapping), "pseudonym": list(mapping.values())}).to_csv(path, index=False)
    return mapping


def stage_ids(df, tweet_cols, user_cols, mapping_dir: Path):
    for cols, name, prefix in [(tweet_cols, "tweet_id_map.csv", "T"), (user_cols, "user_id_map.csv", "U")]:
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        mapping = load_or_extend_mapping(pd.concat([df[c] for c in cols]), mapping_dir / name, prefix)
        for c in cols:
            df[c] = df[c].astype("string").map(mapping)
        print(f"[ids] pseudonymized {cols} ({len(mapping):,} IDs in {name})")
    return df


# ---------------------------------------------------------------------------
# Stage: time
# ---------------------------------------------------------------------------
def stage_time(df, time_col):
    ts = pd.to_datetime(df[time_col], utc=True)
    # Keep the original ISO 8601 UTC format, with minutes and seconds zeroed:
    # 2019-01-03T17:05:27Z -> 2019-01-03T17:00:00Z
    df[time_col] = ts.dt.strftime("%Y-%m-%dT%H:00:00Z")
    print(f"[time] minutes and seconds set to 00 in '{time_col}'")
    return df


# ---------------------------------------------------------------------------
# Stage: text (spaCy + Presidio + regex)
# ---------------------------------------------------------------------------
def build_presidio():
    from presidio_analyzer import AnalyzerEngine, BatchAnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import SpacyRecognizer
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig

    nlp_engine = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": LANGUAGE, "model_name": SPACY_MODEL}],
        "ner_model_configuration": {
            # Keep raw spaCy labels instead of Presidio's merged ones
            "model_to_presidio_entity_mapping": {e: e for e in SPACY_TAGS},
            "low_confidence_score_multiplier": 1.0,
            "low_score_entity_names": [],
        },
    }).create_engine()

    registry = RecognizerRegistry()
    registry.load_predefined_recognizers(languages=[LANGUAGE], nlp_engine=nlp_engine)
    registry.remove_recognizer("SpacyRecognizer")
    registry.add_recognizer(SpacyRecognizer(supported_entities=list(SPACY_TAGS)))

    analyzer = AnalyzerEngine(registry=registry, nlp_engine=nlp_engine, supported_languages=[LANGUAGE])
    operators = {e: OperatorConfig("replace", {"new_value": t}) for e, t in {**SPACY_TAGS, **PRESIDIO_TAGS}.items()}
    return BatchAnalyzerEngine(analyzer_engine=analyzer), AnonymizerEngine(), operators


def regex_pass(text: str) -> str:
    for tag, pattern in REGEX_PASS:
        text = re.sub(pattern, tag, text)
    return text


def stage_text(texts: list[str], batch_size: int, n_process: int) -> list[str]:
    batch, anonymizer, operators = build_presidio()
    entities = list(SPACY_TAGS) + list(PRESIDIO_TAGS)
    results_iter = batch.analyze_iterator(texts, language=LANGUAGE, entities=entities,
                                          batch_size=batch_size, n_process=n_process)
    out = []
    for i, (text, results) in enumerate(zip(texts, results_iter), 1):
        anon = anonymizer.anonymize(text=text, analyzer_results=results, operators=operators).text
        out.append(regex_pass(anon))
        if i % 10_000 == 0:
            print(f"[text] {i:,} / {len(texts):,}")
    return out


def split_entities(value) -> list[str]:
    if pd.isna(value):
        return []
    return [e.strip() for e in str(value).split(NER_SEPARATOR) if e.strip()]


def backfill_ner(df: pd.DataFrame) -> pd.DataFrame:
    """Replace leftover precomputed entities in the text, then tag the ner_* columns."""
    cols = {c: t for c, t in NER_COL_TAGS.items() if c in df.columns}

    def fix_row(row) -> str:
        text = row[TEXT_COL]
        pairs = [(e, tag) for col, tag in cols.items() for e in split_entities(row[col])]
        for entity, tag in sorted(pairs, key=lambda p: -len(p[0])):   # longest first
            if len(entity) >= NER_MIN_LEN:
                text = re.sub(rf"(?<!\w){re.escape(entity)}(?!\w)", tag, text)
        return text

    before = df[TEXT_COL].copy()
    df[TEXT_COL] = df.apply(fix_row, axis=1)
    print(f"[text] backfill changed {(before != df[TEXT_COL]).sum():,} rows")

    for col, tag in cols.items():
        df[col] = df[col].map(lambda v, t=tag: NER_SEPARATOR.join([t] * len(split_entities(v))) if not pd.isna(v) else v)
    print(f"[text] tagged ner columns: {list(cols)}")
    return df


# ---------------------------------------------------------------------------
# vLLM wrapper
# ---------------------------------------------------------------------------
class OfflineLLM:
    def __init__(self, model_dir: str, tensor_parallel: int, max_model_len: int):
        from vllm import LLM  # imported here so v1 jobs do not need vLLM / a GPU
        self.llm = LLM(model=model_dir, tensor_parallel_size=tensor_parallel,
                       max_model_len=max_model_len, gpu_memory_utilization=0.90)

    @staticmethod
    def _conversation(system: str, user: str) -> list[dict]:
        # Gemma chat templates have no separate system role: put it in the user turn
        content = f"{system}\n\n{user}" if system else user
        return [{"role": "user", "content": content}]

    def generate(self, pairs: list[tuple[str, str]], temperature: float, max_tokens: int) -> list[str]:
        from vllm import SamplingParams
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.chat([self._conversation(s, u) for s, u in pairs], params, use_tqdm=True)
        return [o.outputs[0].text.strip() for o in outputs]


# ---------------------------------------------------------------------------
# Resumable cache: sha256(text) -> result
# ---------------------------------------------------------------------------
def key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict:
    cache = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                cache[rec["k"]] = rec["v"]
    return cache


def append_cache(path: Path, items: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        for k, v in items.items():
            f.write(json.dumps({"k": k, "v": v}) + "\n")


# ---------------------------------------------------------------------------
# LLM stages (batched)
# ---------------------------------------------------------------------------
def load_filter_prompts(llm: OfflineLLM) -> dict:
    """v1 prompts come from the paper; paraphrased versions are generated once and saved."""
    prompts = {}
    for cat in FILTER_CATEGORIES:
        original = (PROMPT_DIR / f"{cat}_v1.txt").read_text()
        for v in range(2, PROMPT_VERSIONS + 1):
            path = PROMPT_DIR / f"{cat}_v{v}.txt"
            for _ in range(5):
                if path.exists():
                    break
                candidate = llm.generate([("", PROMPT_PARAPHRASE_INSTRUCTION + original)], 0.7, 2048)[0]
                if candidate.count("{text}") == 1 and "\nUSER:\n" in candidate and "SYSTEM:" in candidate:
                    path.write_text(candidate.strip() + "\n")
                    print(f"[llm_filter] created {path} -- please review it manually")
            if not path.exists():
                raise RuntimeError(f"Could not create a valid paraphrase for {path}")
        prompts[cat] = [split_prompt((PROMPT_DIR / f"{cat}_v{v}.txt").read_text())
                        for v in range(1, PROMPT_VERSIONS + 1)]
    return prompts


def stage_llm_filter(texts: list[str], llm: OfflineLLM, cache_path: Path) -> list[str]:
    prompts = load_filter_prompts(llm)
    versions = [p for cat in FILTER_CATEGORIES for p in prompts[cat]]   # 3 categories x 3 versions
    cache = load_cache(cache_path)
    unique = [t for t in dict.fromkeys(texts) if t.strip()]
    todo = [t for t in unique if key(t) not in cache]
    print(f"[llm_filter] {len(unique) - len(todo):,} cached, {len(todo):,} to classify")

    texts_per_chunk = max(1, LLM_CHUNK // len(versions))
    for start in range(0, len(todo), texts_per_chunk):
        chunk = todo[start:start + texts_per_chunk]
        verdicts = {t: [None] * len(versions) for t in chunk}
        for _ in range(FILTER_RETRIES):
            jobs = [(t, i) for t in chunk for i in range(len(versions)) if verdicts[t][i] is None]
            if not jobs:
                break
            answers = llm.generate(
                [(versions[i][0], versions[i][1].replace("{text}", t)) for t, i in jobs], 0.0, FILTER_MAX_TOKENS)
            for (t, i), a in zip(jobs, answers):
                verdicts[t][i] = parse_redact(a)
        # redact if any version says so, or if an answer stayed unparseable
        result = {key(t): any(v is None or v for v in verdicts[t]) for t in chunk}
        append_cache(cache_path, result)
        cache.update(result)
        print(f"[llm_filter] {min(start + texts_per_chunk, len(todo)):,} / {len(todo):,}")

    out = [REDACTED_TEXT if t.strip() and cache[key(t)] else t for t in texts]
    print(f"[llm_filter] replaced {sum(o == REDACTED_TEXT for o in out):,} / {len(texts):,} texts with {REDACTED_TEXT}")
    return out


def stage_paraphrase(texts: list[str], llm: OfflineLLM, cache_path: Path) -> list[str]:
    cache = load_cache(cache_path)
    todo = [t for t in dict.fromkeys(texts) if t.strip() not in ("", REDACTED_TEXT) and key(t) not in cache]
    print(f"[paraphrase] {len(todo):,} texts to paraphrase")
    for start in range(0, len(todo), LLM_CHUNK):
        chunk = todo[start:start + LLM_CHUNK]
        answers = llm.generate([(TEXT_PARAPHRASE_SYSTEM, t) for t in chunk], 0.7, PARAPHRASE_MAX_TOKENS)
        result = {key(t): a for t, a in zip(chunk, answers)}
        append_cache(cache_path, result)
        cache.update(result)
        print(f"[paraphrase] {min(start + LLM_CHUNK, len(todo)):,} / {len(todo):,}")
    return [cache.get(key(t), t) for t in texts]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
ALL_STAGES = ["ids", "time", "text", "llm_filter", "paraphrase"]
VERSIONS = {
    "v1": ["ids", "time", "text"],
    "v2": ["llm_filter", "paraphrase"],   # GPU part only; input = the v1 output
}


# Helpers
def split_prompt(prompt: str) -> tuple[str, str]:
    """Split a prompt file into its SYSTEM and USER parts."""
    system, user = prompt.split("\nUSER:\n", 1)
    return system.replace("SYSTEM:\n", "", 1).strip(), user.strip()


def parse_redact(answer: str):
    m = re.search(r"\{.*\}", answer, flags=re.S)
    if not m:
        return None
    try:
        return bool(json.loads(m.group(0))["redact"])
    except (ValueError, KeyError):
        return None


def split_cols(s: str) -> list[str]:
    return [c.strip() for c in s.split(",") if c.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help=".parquet or .csv")
    ap.add_argument("--output-dir", help="default: folder of --input")
    ap.add_argument("--version", choices=list(VERSIONS), default="v1")
    ap.add_argument("--stages", help=f"comma-separated subset of {ALL_STAGES}; overrides --version")
    ap.add_argument("--time-col", default="created_at")
    ap.add_argument("--tweet-id-cols", default="tweet_id,reply_id")
    ap.add_argument("--user-id-cols", default="username,user_id")
    ap.add_argument("--mapping-dir", default="id_mappings")
    ap.add_argument("--cache-dir", default="llm_cache")
    ap.add_argument("--model-dir", help="local folder with the Gemma weights (required for LLM stages)")
    ap.add_argument("--tensor-parallel", type=int,
                    default=int(os.environ.get("SLURM_GPUS_ON_NODE", "1") or 1))
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-process", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="spaCy worker processes (default: SLURM_CPUS_PER_TASK)")
    args = ap.parse_args()

    stages = split_cols(args.stages) if args.stages else VERSIONS[args.version]
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"Unknown stages: {sorted(unknown)}")
    print(f"Running stages: {stages} | spaCy processes: {args.n_process}")

    needs_llm = "llm_filter" in stages or "paraphrase" in stages
    if args.version == "v2" and not args.stages and not Path(args.input).stem.endswith("_anonymized_v1"):
        print(f"Warning: v2 expects the v1 output (*_anonymized_v1.csv) as input, got {args.input}")
    if needs_llm and not (args.model_dir and Path(args.model_dir).is_dir()):
        raise SystemExit("LLM stages need --model-dir pointing to the downloaded model (see hpc/README.md)")

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path, dtype=str)

    if "ids" in stages:
        df = stage_ids(df, split_cols(args.tweet_id_cols), split_cols(args.user_id_cols), Path(args.mapping_dir))
    if "time" in stages:
        df = stage_time(df, args.time_col)

    if any(s in stages for s in ("text", "llm_filter", "paraphrase")):
        if TEXT_COL not in df.columns:
            raise SystemExit(f"Column '{TEXT_COL}' not found. Available columns: {list(df.columns)}")
        df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)

        if "text" in stages:
            texts = list(pd.unique(df[TEXT_COL]))
            print(f"[text] {len(texts):,} distinct texts in {len(df):,} rows")
            df[TEXT_COL] = df[TEXT_COL].map(dict(zip(texts, stage_text(texts, args.batch_size, args.n_process))))
            df = backfill_ner(df)

        if needs_llm:
            cache_dir = Path(args.cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            llm = OfflineLLM(args.model_dir, args.tensor_parallel, args.max_model_len)
            texts = list(pd.unique(df[TEXT_COL]))
            out = texts
            if "llm_filter" in stages:
                out = stage_llm_filter(out, llm, cache_dir / "llm_filter.jsonl")
            if "paraphrase" in stages:
                out = stage_paraphrase(out, llm, cache_dir / "paraphrase.jsonl")
            df[TEXT_COL] = df[TEXT_COL].map(dict(zip(texts, out)))

    out_dir = Path(args.output_dir) if args.output_dir else in_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "-".join(stages) if args.stages else args.version
    stem = in_path.stem
    if stem.endswith("_anonymized_v1"):          # v2 continues a v1 output
        stem = stem[: -len("_anonymized_v1")]
    out_path = out_dir / f"{stem}_anonymized_{suffix}.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
