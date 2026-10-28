"""
Stratified random sampling by year from tweets_proactive_merged_with_comm_type.parquet.
Draws N_PER_YEAR unique tweets (one row per tweet_id) from every year in the data, using a fixed SEED so results are identical on every run.

Usage:  python sample_by_year.py
Output: sample_<total>_seed42.parquet / .csv
"""
import duckdb

INPUT = "tweets_proactive_merged_with_comm_type.parquet"
N_PER_YEAR = 300
SEED = 42

con = duckdb.connect()

# 1) Count rows per year (to check the data coverage)
print("Rows per year:")
counts = con.sql(f"""
    SELECT year(CAST(created_at AS TIMESTAMP)) AS yr, count(*) AS n,
           count(DISTINCT tweet_id) AS n_unique_tweets
    FROM '{INPUT}' WHERE created_at IS NOT NULL GROUP BY yr ORDER BY yr
""")
print(counts)

# Collect all years present in the data (sample every year)
YEARS = [r[0] for r in counts.fetchall()]  # first column = year
OUT = f"sample_{N_PER_YEAR * len(YEARS)}_seed{SEED}"

# 2) De-duplicate: the same tweet can appear in several rows (authored / received
#    instances). Keep exactly one row per tweet_id, chosen deterministically.
# 3) Stratified sampling: within each year, order the unique tweets by
#    hash(tweet_id, SEED) and take the first N
#    -> independent of thread count; same data + same SEED gives the same result
years_sql = ", ".join(map(str, YEARS))
con.sql(f"""
    CREATE TABLE sample AS
    WITH unique_tweets AS (
        SELECT * FROM '{INPUT}'
        QUALIFY row_number() OVER (
            PARTITION BY tweet_id ORDER BY username, user_type, community_id
        ) = 1
    )
    SELECT * EXCLUDE (yr, rn) FROM (
        SELECT *,
               year(CAST(created_at AS TIMESTAMP)) AS yr,
               row_number() OVER (
                   PARTITION BY year(CAST(created_at AS TIMESTAMP))
                   ORDER BY hash(CAST(tweet_id AS VARCHAR), {SEED}), tweet_id
               ) AS rn
        FROM unique_tweets
    )
    WHERE yr IN ({years_sql}) AND rn <= {N_PER_YEAR}
    ORDER BY created_at
""")

print("Sample result:")
print(con.sql("""
    SELECT year(CAST(created_at AS TIMESTAMP)) AS yr, count(*) AS n,
           count(DISTINCT tweet_id) AS n_unique_tweets
    FROM sample GROUP BY yr ORDER BY yr
"""))

con.sql(f"COPY sample TO '{OUT}.parquet' (FORMAT parquet)")
con.sql(f"COPY sample TO '{OUT}.csv' (HEADER)")
print(f"Saved {OUT}.parquet and {OUT}.csv")
