"""
Re-run the paper's sentiment attribute extension on original and anonymized
texts and measure whether anonymization changes the predicted sentiment.

Model: the one the original enrichment actually used
(UMA_TP_ClimateWeb/Tweet_Node_Extension/Sentiment_Topic_Modeling/archived/Sen_TM.ipynb):
  cardiffnlp/twitter-roberta-base-sentiment-latest  -> negative / neutral / positive
Note: main_submitted.tex names XLM-T, but the code used the English TweetNLP model above.
Preprocessing, truncation and softmax follow that notebook exactly.

The anonymized files are expected to be outputs of anonymize_presidio.py or
anonymize_hpc.py for the same input (row order is preserved by both scripts),
e.g. *_anonymized_v1.csv and *_anonymized_v2.csv.

Install:
  pip install torch transformers pandas

Usage:
  python sentiment_compare.py \
      --original sample_1200_seed42_with_text.csv \
      --anonymized sample_1200_seed42_with_text_anonymized_v1.csv \
                   sample_1200_seed42_with_text_anonymized_v2.csv

Outputs (no tweet text is written):
  sentiment_comparison.csv          one row per tweet: labels and probabilities per version
  sentiment_comparison_summary.txt  agreement, Cohen's kappa, confusion matrices, label flips
"""
import argparse
import re
from pathlib import Path

import pandas as pd

MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"
TEXT_COL = "text"
TIME_COL = "created_at"
DATASET_LABEL_COL = "sentiment"   # label stored in the dataset by the original enrichment
REDACTED_TEXT = "<TEXT>"

# Anonymization tags that stand for exactly what the model's own preprocessing
# already normalizes (@user, http). Mapping them avoids artificial differences.
TAG_TO_MODEL_TOKEN = {"<MENTION>": "@user", "<URL>": "http"}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def preprocess(text: str, map_tags: bool) -> str:
    """Same preprocessing as Sen_TM.ipynb: mentions -> @user, links -> http (split on single spaces)."""
    if map_tags:
        for tag, token in TAG_TO_MODEL_TOKEN.items():
            text = text.replace(tag, token)
    tokens = []
    for t in text.split(" "):
        t = "@user" if t.startswith("@") and len(t) > 1 else t
        t = "http" if t.startswith("http") else t
        tokens.append(t)
    return " ".join(tokens)


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SentimentModel:
    def __init__(self, model_id: str, batch_size: int):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        self.batch_size = batch_size
        print(f"Model {model_id} on {self.device}, labels {self.labels}")

    def predict(self, texts: list[str]) -> pd.DataFrame:
        probs = []
        with self.torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     return_tensors="pt").to(self.device)
                p = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
                probs.extend(p)
        df = pd.DataFrame(probs, columns=[f"p_{l}" for l in self.labels])
        df.insert(0, "label", [self.labels[max(range(len(r)), key=r.__getitem__)] for r in probs])
        return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    labels = sorted(set(a) | set(b))
    n = len(a)
    p_o = (a.values == b.values).mean()
    p_e = sum((a == l).sum() / n * (b == l).sum() / n for l in labels)
    return float("nan") if p_e == 1 else (p_o - p_e) / (1 - p_e)


def compare_block(name: str, ref: pd.Series, other: pd.Series, labels: list[str]) -> str:
    agree = (ref.values == other.values).mean()
    cm = pd.crosstab(ref.rename("reference"), other.rename(name)).reindex(index=labels, columns=labels, fill_value=0)
    flips = pd.Series([f"{r} -> {o}" for r, o in zip(ref, other) if r != o]).value_counts()
    lines = [
        f"### reference vs {name}",
        f"rows: {len(ref)} | agreement: {agree:.2%} | changed: {(ref.values != other.values).sum()} | "
        f"Cohen's kappa: {cohen_kappa(ref, other):.3f}",
        "confusion matrix (rows = reference, columns = compared):",
        cm.to_string(),
    ]
    if len(flips):
        lines += ["label flips:", flips.to_string()]
    return "\n".join(lines)


def version_tag(path: Path) -> str:
    m = re.search(r"_anonymized_(.+)$", path.stem)
    return m.group(1) if m else path.stem


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", required=True, help="CSV with the original (raw) text")
    ap.add_argument("--anonymized", required=True, nargs="+", help="one or more anonymized CSVs of the same rows")
    ap.add_argument("--output-prefix", default="sentiment_comparison")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-map-tags", action="store_true",
                    help="do not map <MENTION>/<URL> to the model's @user/http tokens")
    args = ap.parse_args()
    map_tags = not args.no_map_tags

    original = pd.read_csv(args.original, dtype=str)
    versions = {"original": original}
    for p in args.anonymized:
        df = pd.read_csv(p, dtype=str)
        if len(df) != len(original):
            raise SystemExit(f"{p}: {len(df)} rows, original has {len(original)}; files must cover the same rows")
        # Row order is preserved by the anonymization scripts; check it via the timestamp hour
        if TIME_COL in df.columns and TIME_COL in original.columns:
            same_hour = (pd.to_datetime(df[TIME_COL], utc=True).dt.floor("h")
                         == pd.to_datetime(original[TIME_COL], utc=True).dt.floor("h"))
            if not same_hour.all():
                raise SystemExit(f"{p}: rows are not aligned with the original ({(~same_hour).sum()} timestamp mismatches)")
        versions[version_tag(Path(p))] = df

    model = SentimentModel(args.model, args.batch_size)
    out = pd.DataFrame({"row": range(len(original))})
    if DATASET_LABEL_COL in original.columns:
        out["sentiment_dataset"] = original[DATASET_LABEL_COL].str.lower()

    redacted = {}
    for tag, df in versions.items():
        texts = df[TEXT_COL].fillna("").astype(str)
        redacted[tag] = (texts.str.strip() == REDACTED_TEXT)
        pred = model.predict([preprocess(t, map_tags) for t in texts])
        pred.columns = [f"{c}_{tag}" for c in pred.columns]
        out = pd.concat([out, pred], axis=1)
        print(f"[{tag}] predicted {len(texts):,} texts")

    labels = model.labels
    ref = out["label_original"]
    report = [f"Model: {args.model} | map tags: {map_tags} | rows: {len(out)}", ""]
    if "sentiment_dataset" in out:
        report += ["Sanity check: does the model reproduce the dataset's stored label on the original text?",
                   compare_block("original (re-run)", out["sentiment_dataset"], ref, labels), ""]
    for tag in versions:
        if tag == "original":
            continue
        other = out[f"label_{tag}"]
        out[f"changed_{tag}"] = ref.values != other.values
        report += [compare_block(tag, ref, other, labels)]
        mad = {l: (out[f"p_{l}_{tag}"] - out[f"p_{l}_original"]).abs().mean() for l in labels}
        report += ["mean |probability change|: " + ", ".join(f"{l} {v:.3f}" for l, v in mad.items())]
        if redacted[tag].any():
            keep = ~redacted[tag]
            report += [f"{redacted[tag].sum()} texts are fully redacted ({REDACTED_TEXT}); "
                       f"agreement without them: {(ref[keep].values == other[keep].values).mean():.2%}"]
        report += [""]

    csv_path = Path(f"{args.output_prefix}.csv")
    txt_path = Path(f"{args.output_prefix}_summary.txt")
    out.to_csv(csv_path, index=False)
    txt_path.write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Saved {csv_path} and {txt_path}")


if __name__ == "__main__":
    main()
