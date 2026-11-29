
import os
import sys
import json
import csv
import math
import re
from pathlib import Path

from pyspark.sql import SparkSession

# Configure Python for Spark workers
python_executable = sys.executable
os.environ["PYSPARK_PYTHON"] = python_executable
os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = Path(
    os.environ.get("IR_DATA_DIR", str(BASE_DIR / "data"))
)

OUTPUT_DIR = Path(
    os.environ.get("IR_OUTPUT_DIR", str(BASE_DIR / "output"))
)

INPUT_FILE = OUTPUT_DIR / "positional_index.json"

# Detect documents automatically
def document_sort_key(name):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]

DOCS = sorted(
    [file.stem for file in DATA_DIR.glob("*.txt")],
    key=document_sort_key
)

N = len(DOCS)

if N == 0:
    raise ValueError(f"No TXT documents found in: {DATA_DIR}")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Positional index not found: {INPUT_FILE}"
    )

# Create Spark Session
spark = SparkSession.builder \
    .appName("InformationRetrieval_Retrieval") \
    .config("spark.pyspark.python", python_executable) \
    .config("spark.pyspark.driver.python", python_executable) \
    .getOrCreate()

sc = spark.sparkContext
sc.setLogLevel("ERROR")

# Load Positional Index
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    positional_index = json.load(file)

terms = sorted(positional_index.keys())

# Convert index into RDD
positional_rdd = sc.parallelize(
    list(positional_index.items()), 4
)

# Calculate Raw TF
def calculate_tf(record):
    term, documents = record
    tf_values = {
        doc_id: len(positions)
        for doc_id, positions in documents.items()
    }
    return term, tf_values

tf_rdd = positional_rdd.map(calculate_tf)

# Calculate Weighted TF
def calculate_weighted_tf(record):
    term, doc_tf = record

    weighted_values = {
        doc_id: (
            1 + math.log10(tf)
            if tf > 0 else 0.0
        )
        for doc_id, tf in doc_tf.items()
    }

    return term, weighted_values

weighted_tf_rdd = tf_rdd.map(calculate_weighted_tf)

# Calculate DF and IDF
def calculate_df_idf(record):
    term, documents = record

    df = len(documents)
    idf = math.log10(N / df)

    return term, (df, idf)

stats_rdd = positional_rdd.map(calculate_df_idf)

# Collect results
tf_results = tf_rdd.collect()
weighted_results = weighted_tf_rdd.collect()
stats_results = stats_rdd.collect()

# Build complete matrices
tf_matrix = {}
weighted_matrix = {}
term_statistics = {}

for term, doc_tf in tf_results:
    tf_matrix[term] = {
        doc: doc_tf.get(doc, 0)
        for doc in DOCS
    }

for term, doc_wtf in weighted_results:
    weighted_matrix[term] = {
        doc: doc_wtf.get(doc, 0.0)
        for doc in DOCS
    }

for term, (df, idf) in stats_results:
    term_statistics[term] = {
        "DF": df,
        "IDF": idf
    }

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Write TF Matrix
with open(OUTPUT_DIR / "tf_matrix.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["term"] + DOCS)

    for term in terms:
        writer.writerow(
            [term] + [tf_matrix[term][doc] for doc in DOCS]
        )

# Write Weighted TF Matrix
with open(OUTPUT_DIR / "weighted_tf.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["term"] + DOCS)

    for term in terms:
        writer.writerow(
            [term] + [
                f"{weighted_matrix[term][doc]:.4f}"
                if weighted_matrix[term][doc] else "0"
                for doc in DOCS
            ]
        )

# Write DF and IDF
with open(OUTPUT_DIR / "term_statistics.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["term", "DF", "IDF"])

    for term in terms:
        writer.writerow([
            term,
            term_statistics[term]["DF"],
            f'{term_statistics[term]["IDF"]:.4f}'
        ])


# =====================================================================
# MEMBER 3: TF-IDF, Document Vector Lengths, L2 Normalization
# =====================================================================

# TF-IDF = Weighted TF x IDF
tfidf_matrix = {
    term: {
        doc: weighted_matrix[term][doc] * term_statistics[term]["IDF"]
        for doc in DOCS
    }
    for term in terms
}

# Document vector length
doc_lengths = {
    doc: math.sqrt(sum(tfidf_matrix[term][doc] ** 2 for term in terms))
    for doc in DOCS
}

# Normalized TF-IDF = TF-IDF / document length
normalized_matrix = {
    term: {
        doc: (
            tfidf_matrix[term][doc] / doc_lengths[doc]
            if doc_lengths[doc] > 0 else 0.0
        )
        for doc in DOCS
    }
    for term in terms
}

# Write TF-IDF
with open(OUTPUT_DIR / "tfidf.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["term"] + DOCS)

    for term in terms:
        writer.writerow(
            [term] + [
                f"{tfidf_matrix[term][doc]:.4f}"
                if tfidf_matrix[term][doc] else "0"
                for doc in DOCS
            ]
        )

# Write Document Vector Lengths
with open(OUTPUT_DIR / "vector_lengths.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["doc", "length"])

    for doc in DOCS:
        writer.writerow([doc, f"{doc_lengths[doc]:.4f}"])

# Write Normalized TF-IDF
with open(OUTPUT_DIR / "normalized_tfidf.csv", "w",
          newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["term"] + DOCS)

    for term in terms:
        writer.writerow(
            [term] + [
                f"{normalized_matrix[term][doc]:.4f}"
                if normalized_matrix[term][doc] else "0"
                for doc in DOCS
            ]
        )

# =====================================================================
# PART B: DISPLAY OF RESULTS
# Everything printed below is also saved to retrieval_output.txt
# =====================================================================

report_lines = []


def out(text=""):
    print(text)
    report_lines.append(text)


def fmt4(value):
    return f"{value:.4f}" if value else "0"


TERM_W = max(14, max(len(t) for t in terms) + 2)
COL_W = max(9, max(len(d) for d in DOCS) + 2)


def show_matrix(title, matrix, fmt):
    out(f"\n{title}")
    out("-" * (TERM_W + COL_W * len(DOCS)))
    out(f"{'term':<{TERM_W}}" + "".join(f"{d:>{COL_W}}" for d in DOCS))
    for term in terms:
        out(
            f"{term:<{TERM_W}}"
            + "".join(f"{fmt(matrix[term][d]):>{COL_W}}" for d in DOCS)
        )


out("=" * 70)
out("RETRIEVAL AND RANKING")
out(f"Dataset folder: {DATA_DIR}")
out(f"Documents: {N}")
out("=" * 70)

show_matrix("1) Term Frequency (TF)", tf_matrix, str)
show_matrix("2) Weighted TF = 1 + log10(TF)", weighted_matrix, fmt4)

out("\n3) Document Frequency (DF) and IDF = log10(N / DF)")
out("-" * (TERM_W + 18))
out(f"{'term':<{TERM_W}}{'DF':>6}{'IDF':>12}")
for term in terms:
    out(
        f"{term:<{TERM_W}}{term_statistics[term]['DF']:>6}"
        f"{term_statistics[term]['IDF']:>12.4f}"
    )

show_matrix("4) TF-IDF Matrix", tfidf_matrix, fmt4)

out("\n5) Document Vector Lengths")
out("-" * 24)
for doc in DOCS:
    out(f"{doc:<{COL_W + 4}}{doc_lengths[doc]:>10.4f}")

show_matrix("6) Normalized TF-IDF Matrix", normalized_matrix, fmt4)

out("\nCheck: sum of squares of each normalized column (should be 1):")
for doc in DOCS:
    total = sum(normalized_matrix[t][doc] ** 2 for t in terms)
    out(f"{doc:<{COL_W + 4}}{total:>10.4f}")

total_tokens = sum(sum(row.values()) for row in tf_matrix.values())
out(f"\nNumber of terms: {len(terms)}")
out(f"Total tokens: {total_tokens}")


# =====================================================================
# QUERIES: term, phrase and Boolean (AND / AND NOT)
# Uses the TF-IDF values computed above (no recalculation).
# =====================================================================

idf = {term: term_statistics[term]["IDF"] for term in terms}


def search_term(term):
    return positional_index.get(term.lower().strip(), {})


def search_phrase(phrase):
    """A phrase matches when its words appear in consecutive positions."""
    words = phrase.lower().split()

    if not words or words[0] not in positional_index:
        return {}

    result = {}

    for doc_id, positions in positional_index[words[0]].items():
        starts = []

        for start in positions:
            ok = True

            for i in range(1, len(words)):
                word = words[i]

                if (
                    word not in positional_index
                    or doc_id not in positional_index[word]
                    or (start + i) not in positional_index[word][doc_id]
                ):
                    ok = False
                    break

            if ok:
                starts.append(start)

        if starts:
            result[doc_id] = starts

    return result


def create_query_vector(phrase):
    vector = {
        word: idf[word]
        for word in phrase.lower().split()
        if word in idf
    }

    length = math.sqrt(sum(value ** 2 for value in vector.values()))

    if length == 0:
        return {}

    return {word: value / length for word, value in vector.items()}


def cosine_similarity(query_vector, doc_id):
    score = sum(
        weight * normalized_matrix[word][doc_id]
        for word, weight in query_vector.items()
    )
    return max(0.0, min(1.0, score))


def rank_docs(query_vector, doc_ids):
    results = [(doc, cosine_similarity(query_vector, doc)) for doc in doc_ids]
    results.sort(key=lambda item: (-item[1], document_sort_key(item[0])))
    return results


def show_query_vector(query_vector):
    out("Query Vector:")
    if not query_vector:
        out("  (no query word exists in the index)")
    for word, weight in query_vector.items():
        out(f"  {word}: {weight:.4f}")


def show_ranking(results):
    out("Similarity Scores and Ranking:")
    if not results:
        out("  No matching documents.")
    for rank, (doc_id, score) in enumerate(results, start=1):
        out(f"  {rank}. {doc_id}: {score:.4f}")


def run_term_query(term):
    out(f"\nTerm Query: {term}")
    out("Matching Documents and Positions:")
    matches = search_term(term)
    if matches:
        for doc_id, positions in sorted(
            matches.items(), key=lambda item: document_sort_key(item[0])
        ):
            out(f"  {doc_id}: {positions}")
    else:
        out("  No matching documents found.")
    query_vector = create_query_vector(term)
    show_query_vector(query_vector)
    show_ranking(rank_docs(query_vector, matches.keys()))


def run_phrase_query(phrase):
    out(f'\nPhrase Query: "{phrase}"')
    matches = search_phrase(phrase)
    out("Matching Documents and Starting Positions:")
    if matches:
        for doc_id, starts in sorted(
            matches.items(), key=lambda item: document_sort_key(item[0])
        ):
            out(f"  {doc_id}: {starts}")
    else:
        out("  No matching documents found.")
    query_vector = create_query_vector(phrase)
    show_query_vector(query_vector)
    show_ranking(rank_docs(query_vector, matches.keys()))


def run_boolean_query(phrase1, phrase2, operator):
    """operator is 'AND' or 'AND NOT'."""
    docs1 = set(search_phrase(phrase1))
    docs2 = set(search_phrase(phrase2))

    if operator == "AND":
        matching = docs1 & docs2
        ranking_text = phrase1 + " " + phrase2
    else:
        matching = docs1 - docs2
        ranking_text = phrase1

    out(f'\nBoolean Query: "{phrase1}" {operator} "{phrase2}"')
    out(
        "Matching Documents: "
        f"{sorted(matching, key=document_sort_key)}"
    )
    query_vector = create_query_vector(ranking_text)
    show_query_vector(query_vector)
    show_ranking(rank_docs(query_vector, matching))


# Sample queries (can be changed with environment variables)
sample_phrases = [
    p.strip() for p in os.environ.get(
        "IR_SAMPLE_PHRASES", "patient care;medical research"
    ).split(";") if p.strip()
]

sample_terms = [
    t.strip() for t in os.environ.get(
        "IR_SINGLE_TERM_QUERIES", "patient;medical;hospital"
    ).split(";") if t.strip()
]

out("\n" + "=" * 70)
out("TERM QUERIES")
out("=" * 70)
for term in sample_terms:
    run_term_query(term)

out("\n" + "=" * 70)
out("PHRASE QUERIES")
out("=" * 70)
for phrase in sample_phrases:
    run_phrase_query(phrase)

out("\n" + "=" * 70)
out("BOOLEAN QUERIES")
out("=" * 70)
if len(sample_phrases) >= 2:
    run_boolean_query(sample_phrases[0], sample_phrases[1], "AND")
    run_boolean_query(sample_phrases[0], sample_phrases[1], "AND NOT")
else:
    out("Boolean queries need at least two sample phrases.")

# Save everything that was displayed.
with open(OUTPUT_DIR / "retrieval_output.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(report_lines) + "\n")


# =====================================================================
# INTERACTIVE MODE:  python src/retrieval.py -i
# The user types queries. Examples:
#   hospital                      -> term query
#   patient care                  -> phrase query
#   patient care AND medical research
#   patient care AND NOT medical research
# =====================================================================

def parse_and_run(text):
    # Operators must be written in capital letters, because words such as
    # "and" can also be normal terms inside the documents.
    if " AND NOT " in text:
        position = text.index(" AND NOT ")
        run_boolean_query(
            text[:position].strip(),
            text[position + len(" AND NOT "):].strip(),
            "AND NOT"
        )
    elif " AND " in text:
        position = text.index(" AND ")
        run_boolean_query(
            text[:position].strip(),
            text[position + len(" AND "):].strip(),
            "AND"
        )
    elif len(text.split()) == 1:
        run_term_query(text)
    else:
        run_phrase_query(text)


if "-i" in sys.argv or "--interactive" in sys.argv:
    print("\n" + "=" * 70)
    print("INTERACTIVE QUERY MODE  (type 'exit' to quit)")
    print("  one word            -> term query")
    print("  several words      -> phrase query")
    print("  A AND B             -> Boolean AND  (write AND in capitals)")
    print("  A AND NOT B         -> Boolean AND NOT (capitals)")
    print("=" * 70)

    while True:
        try:
            user_query = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if user_query.lower() in ("exit", "quit", "q"):
            break

        if not user_query:
            continue

        parse_and_run(user_query)

print("\nFiles written:")
for file_name in [
    "tf_matrix.csv",
    "weighted_tf.csv",
    "term_statistics.csv",
    "tfidf.csv",
    "vector_lengths.csv",
    "normalized_tfidf.csv",
    "retrieval_output.txt"
]:
    print(OUTPUT_DIR / file_name)

spark.stop()
