"""
Dataset anonymization pipeline, following main_submitted.tex,
Appendix "Dataset Anonymization" (where the slides and the paper differ, the paper wins).

Versions (select with --version):
  v1  ids, time, text
  v2  llm_filter, paraphrase   (reads the v1 output; v1 + v2 = fully anonymized)
  The whole pipeline in one run: --stages ids,time,text,llm_filter,paraphrase
Individual stages can still be chosen with --stages, which overrides --version.

Stages (executed in this order):
  ids         Replace tweet / reply / user identifiers with random unique IDs.
              The mapping is persisted in --mapping-dir so that every file
              (tweets, replies, user tables) receives the same pseudonyms.
  time        Remove minutes and seconds from the timestamp (set to 00, ISO 8601 UTC format kept).
  text        spaCy NER (PERSON, NORP, ORG, LOC, FAC, DATE; GPE is kept so
              that city / country level survives) and Presidio built-ins
              (EMAIL_ADDRESS, PHONE_NUMBER, URL, IP_ADDRESS, US_SSN,
              US_PASSPORT, CREDIT_CARD, IBAN_CODE, CRYPTO) -> replaced by tags.
              Then a regex pass: e-mails first, then mentions, URLs, hashtags.
              Backfill (not in the paper): the precomputed ner_person / norp /
              org / loc / fac / date values of each row that are still found
              verbatim in the text are replaced by the same tags.
              The ner_* columns of those types are also anonymized: every
              entity in the list is replaced by its tag ("A, B" -> "<Person>, <Person>").
              Other ner_* columns (gpe, money, event, ...) are left unchanged.
  llm_filter  Gemma4-31B classifies criminal, minor-identifying and self-harm
              content. One prompt per category plus 2 paraphrased versions of
              it (3 per category). If any version returns redact=true, the
              whole text is replaced by <TEXT>.
  paraphrase  Gemma4-31B paraphrases every remaining text.

The LLM must run locally (no data shared with third parties). Any
OpenAI-compatible server works, e.g. vLLM or Ollama:
  vllm serve google/gemma-4-31b-it --port 8000

Install:
  pip install presidio-analyzer presidio-anonymizer pandas pyarrow requests
  python -m spacy download en_core_web_lg

Usage:
  # Tweets: first version (ids, time, text)
  python anonymize_presidio.py --input tweets.parquet --version v1

  # Tweets: second version on the v1 output (needs the local LLM)
  python anonymize_presidio.py --input tweets_anonymized_v1.csv --version v2

  # User table: only pseudonymize the user identifier with the same mapping
  python anonymize_presidio.py --input user_communities_leiden.csv \
      --stages ids --tweet-id-cols "" --user-id-cols username

Outputs (original files are never modified):
  <input>_anonymized_<version>.csv   e.g. _anonymized_v1.csv, _anonymized_v2.csv
  <input>_anonymized_<stages>.csv    when --stages is used, e.g. _anonymized_ids.csv
  <mapping-dir>/tweet_id_map.csv, user_id_map.csv   -> internal only, NEVER release
"""
import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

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
PROMPT_DIR = Path("prompts")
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
# Local LLM client (OpenAI-compatible chat endpoint)
# ---------------------------------------------------------------------------
class LocalLLM:
    def __init__(self, base_url: str, model: str, timeout: int = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout

    def check(self) -> None:
        """Fail fast, before the slow stages, if the LLM server is not reachable."""
        base = self.url.rsplit("/chat/completions", 1)[0]
        try:
            r = requests.get(base + "/models", timeout=10)
            r.raise_for_status()
        except requests.RequestException as e:
            raise SystemExit(
                f"Cannot reach the local LLM server at {base} ({e.__class__.__name__}).\n"
                "Start an OpenAI-compatible server (e.g. vLLM or Ollama) and pass --llm-url / --llm-model,\n"
                "or run --version v1 to skip the LLM stages."
            )
        models = [m.get("id") for m in r.json().get("data", [])]
        if models and self.model not in models:
            raise SystemExit(f"Model '{self.model}' not served at {base}. Available: {models}")

    def chat(self, system: str, user: str, temperature: float) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        r = requests.post(self.url, timeout=self.timeout, json={
            "model": self.model, "messages": messages, "temperature": temperature})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def split_prompt(prompt: str) -> tuple[str, str]:
    """Split a prompt file into its SYSTEM and USER parts."""
    system, user = prompt.split("\nUSER:\n", 1)
    return system.replace("SYSTEM:\n", "", 1).strip(), user.strip()


def load_filter_prompts(llm: LocalLLM) -> dict:
    """Load v1 prompts from the paper; create the paraphrased versions once and cache them."""
    prompts = {}
    for cat in FILTER_CATEGORIES:
        original = (PROMPT_DIR / f"{cat}_v1.txt").read_text()
        versions = [original]
        for v in range(2, PROMPT_VERSIONS + 1):
            path = PROMPT_DIR / f"{cat}_v{v}.txt"
            if not path.exists():
                for _ in range(5):
                    candidate = llm.chat("", PROMPT_PARAPHRASE_INSTRUCTION + original, temperature=0.7)
                    if candidate.count("{text}") == 1 and "\nUSER:\n" in candidate and "SYSTEM:" in candidate:
                        break
                else:
                    raise RuntimeError(f"Could not create a valid paraphrase for {path}")
                path.write_text(candidate.strip() + "\n")
                print(f"[llm_filter] created {path} -- please review it manually")
            versions.append(path.read_text())
        prompts[cat] = [split_prompt(p) for p in versions]
    return prompts


def parse_redact(answer: str):
    m = re.search(r"\{.*\}", answer, flags=re.S)
    if not m:
        return None
    try:
        return bool(json.loads(m.group(0))["redact"])
    except (ValueError, KeyError):
        return None


def should_redact(text: str, llm: LocalLLM, prompts: dict, retries: int = 3) -> bool:
    for versions in prompts.values():
        for system, user in versions:
            verdict = None
            for _ in range(retries):
                verdict = parse_redact(llm.chat(system, user.replace("{text}", text), temperature=0.0))
                if verdict is not None:
                    break
            if verdict is None or verdict:   # unparseable answer -> redact (fail safe)
                return True
    return False


def stage_llm_filter(texts, llm, workers):
    prompts = load_filter_prompts(llm)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        flags = list(pool.map(lambda t: t.strip() != "" and should_redact(t, llm, prompts), texts))
    print(f"[llm_filter] replaced {sum(flags):,} / {len(texts):,} texts with {REDACTED_TEXT}")
    return [REDACTED_TEXT if f else t for t, f in zip(texts, flags)]


def stage_paraphrase(texts, llm, workers):
    def para(t):
        if t.strip() in ("", REDACTED_TEXT):
            return t
        return llm.chat(TEXT_PARAPHRASE_SYSTEM, t, temperature=0.7)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(para, texts))
    print(f"[paraphrase] paraphrased {len(texts):,} texts")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
ALL_STAGES = ["ids", "time", "text", "llm_filter", "paraphrase"]
VERSIONS = {
    "v1": ["ids", "time", "text"],
    "v2": ["llm_filter", "paraphrase"],   # input = the v1 output
}


def split_cols(s: str) -> list[str]:
    return [c.strip() for c in s.split(",") if c.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help=".parquet or .csv")
    ap.add_argument("--version", choices=list(VERSIONS), default="v1",
                    help="v1 = ids,time,text; v2 = llm_filter,paraphrase on the v1 output")
    ap.add_argument("--stages", help=f"comma-separated subset of {ALL_STAGES}; overrides --version")
    ap.add_argument("--time-col", default="created_at")
    ap.add_argument("--tweet-id-cols", default="tweet_id,reply_id", help="tweet/reply ID columns (shared mapping)")
    ap.add_argument("--user-id-cols", default="username,user_id", help="user ID columns (shared mapping)")
    ap.add_argument("--mapping-dir", default="id_mappings")
    ap.add_argument("--llm-url", default="http://localhost:8000/v1")
    ap.add_argument("--llm-model", default="google/gemma-4-31b-it")
    ap.add_argument("--llm-workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-process", type=int, default=1, help="spaCy worker processes")
    args = ap.parse_args()

    stages = split_cols(args.stages) if args.stages else VERSIONS[args.version]
    print(f"Running stages: {stages}")
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"Unknown stages: {sorted(unknown)}")

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path, dtype=str)
    tweet_cols, user_cols = split_cols(args.tweet_id_cols), split_cols(args.user_id_cols)

    llm = None
    if "llm_filter" in stages or "paraphrase" in stages:
        llm = LocalLLM(args.llm_url, args.llm_model)
        llm.check()

    if "ids" in stages:
        df = stage_ids(df, tweet_cols, user_cols, Path(args.mapping_dir))
    if "time" in stages:
        df = stage_time(df, args.time_col)

    text_stages = [s for s in stages if s in ("text", "llm_filter", "paraphrase")]
    if text_stages:
        if TEXT_COL not in df.columns:
            raise SystemExit(f"Column '{TEXT_COL}' not found. Available columns: {list(df.columns)}")
        df[TEXT_COL] = df[TEXT_COL].fillna("").astype(str)

        if "text" in stages:
            # Process each distinct text only once (the same tweet can appear in several rows)
            originals = df[TEXT_COL]
            texts = list(pd.unique(originals))
            print(f"[text] {len(texts):,} distinct texts in {len(df):,} rows")
            df[TEXT_COL] = originals.map(dict(zip(texts, stage_text(texts, args.batch_size, args.n_process))))
            df = backfill_ner(df)   # per row, because it uses that row's ner_* values

        if "llm_filter" in stages or "paraphrase" in stages:
            current = df[TEXT_COL]
            texts = list(pd.unique(current))
            texts_out = texts
            if "llm_filter" in stages:
                texts_out = stage_llm_filter(texts_out, llm, args.llm_workers)
            if "paraphrase" in stages:
                texts_out = stage_paraphrase(texts_out, llm, args.llm_workers)
            df[TEXT_COL] = current.map(dict(zip(texts, texts_out)))

    # Output name follows the run: _v1 / _v2, or the stage list when --stages is used
    suffix = "-".join(stages) if args.stages else args.version
    stem = str(in_path.with_suffix(""))
    if stem.endswith("_anonymized_v1"):          # v2 continues a v1 output
        stem = stem[: -len("_anonymized_v1")]
    out_path = Path(f"{stem}_anonymized_{suffix}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
