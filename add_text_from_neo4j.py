"""
Add the raw tweet text from the ClimateWeb Neo4j dump to the sampled CSV.

climateweb.dump is a Neo4j database dump in the "block" store format, which
only Neo4j Enterprise can open. It cannot be read directly from Python: it has
to be loaded into a Neo4j server first, then this script queries it.

Graph layout found in the dump:
  (:User)-[:tweeted]->(:Tweet)      Tweet.conversation_id is unique (tweet ID)
  (:Reply)-[:in_response_to]->(:Tweet)   Reply.reply_id is unique
  Both Tweet and Reply nodes carry a "text" property.

One-time setup with Docker (run in the folder that contains climateweb.dump):

  # 1) Load the dump into a Docker volume
  docker run --rm \
      -v "$PWD/climateweb.dump":/dumps/neo4j.dump \
      -v climateweb-data:/data \
      -e NEO4J_ACCEPT_LICENSE_AGREEMENT=eval \
      neo4j:enterprise \
      neo4j-admin database load neo4j --from-path=/dumps --overwrite-destination

  # 2) Start the server
  docker run -d --name climateweb -p 7474:7474 -p 7687:7687 \
      -v climateweb-data:/data \
      -e NEO4J_ACCEPT_LICENSE_AGREEMENT=eval \
      -e NEO4J_AUTH=neo4j/climateweb \
      neo4j:enterprise

Install:
  pip install neo4j pandas

Usage:
  python add_text_from_neo4j.py --input sample_1200_seed42.csv --password climateweb

Output (the input file is never modified):
  <input>_with_text.csv
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from neo4j import GraphDatabase

BATCH_SIZE = 500

# The ID may be stored as a string or as an integer, so both forms are tried.
QUERY = """
UNWIND $ids AS id
OPTIONAL MATCH (t:Tweet) WHERE t.conversation_id IN [id, toInteger(id)]
OPTIONAL MATCH (r:Reply) WHERE r.reply_id IN [id, toInteger(id)]
RETURN id, coalesce(t.text, r.text) AS text,
       CASE WHEN t IS NOT NULL THEN 'Tweet' WHEN r IS NOT NULL THEN 'Reply' END AS source
"""


def fetch_texts(driver, database: str, ids: list[str]) -> pd.DataFrame:
    rows = []
    with driver.session(database=database) as session:
        for start in range(0, len(ids), BATCH_SIZE):
            batch = ids[start:start + BATCH_SIZE]
            rows += [r.data() for r in session.run(QUERY, ids=batch)]
            print(f"Queried {min(start + BATCH_SIZE, len(ids)):,} / {len(ids):,} IDs")
    return pd.DataFrame(rows, columns=["id", "text", "source"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="sample_1200_seed42.csv")
    ap.add_argument("--output", help="default: <input>_with_text.csv")
    ap.add_argument("--id-col", default="tweet_id")
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD"),
                    help="or set the NEO4J_PASSWORD environment variable")
    ap.add_argument("--database", default="neo4j")
    args = ap.parse_args()

    in_path = Path(args.input)
    # Read IDs as strings: 19-digit tweet IDs lose precision as numbers
    df = pd.read_csv(in_path, dtype={args.id_col: str})
    if "text" in df.columns:
        raise SystemExit("The input already has a 'text' column.")
    ids = list(pd.unique(df[args.id_col].dropna()))

    with GraphDatabase.driver(args.uri, auth=(args.user, args.password)) as driver:
        driver.verify_connectivity()
        found = fetch_texts(driver, args.database, ids)

    found = found.drop_duplicates("id")
    df["text"] = df[args.id_col].map(dict(zip(found["id"], found["text"])))

    n_missing = df["text"].isna().sum()
    print(found["source"].fillna("not found").value_counts().to_string())
    if n_missing:
        print(f"Warning: no text found for {n_missing:,} of {len(df):,} rows")

    out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}_with_text.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df):,} rows, {df['text'].notna().sum():,} with text)")


if __name__ == "__main__":
    main()
