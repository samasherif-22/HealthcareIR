import os
import sys
import json
import re

from pyspark.sql import SparkSession


# 2. Configure project paths

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.environ.get(
    "IR_DATA_DIR",
    os.path.join(BASE_DIR, "data")
)

OUTPUT_DIR = os.environ.get(
    "IR_OUTPUT_DIR",
    os.path.join(BASE_DIR, "output")
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 3. Configure Python for Spark

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


# 4. Document sorting function

def document_sort_key(item):
    """
    Sort document names naturally.

    Examples:
    d1, d2, d10
    doc1, doc2, doc10
    mathematics, programming
    """

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", item)
    ]


# 5. Create Spark Session

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("InformationRetrieval_PositionalIndex")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

sc = spark.sparkContext


# 6. Read all TXT documents

documents_data = []

for file_name in sorted(os.listdir(DATA_DIR), key=document_sort_key):

    if file_name.lower().endswith(".txt"):

        file_path = os.path.join(DATA_DIR, file_name)

        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()

        documents_data.append((file_path, content))


if not documents_data:
    spark.stop()
    raise ValueError(f"No TXT documents found in: {DATA_DIR}")


documents = sc.parallelize(documents_data)


# 7. Calculate word count for each document

document_word_counts = (
    documents
    .map(
        lambda doc: (
            os.path.splitext(os.path.basename(doc[0]))[0],
            len(doc[1].split())
        )
    )
    .sortBy(lambda item: document_sort_key(item[0]))
)

word_counts = document_word_counts.collect()

print("\nDocument Word Counts:\n")

for doc_id, word_count in word_counts:
    print(f"{doc_id}: {word_count}")

print("\nTotal Word Count:", sum(count for _, count in word_counts))


# 8. Extract terms and their positions

def extract_positions(document):

    path, content = document

    doc_id = os.path.splitext(os.path.basename(path))[0]

    terms = content.lower().split()

    return [
        ((term, doc_id), position)
        for position, term in enumerate(terms, start=1)
    ]


# 9. Apply extract_positions to all documents

term_positions = documents.flatMap(extract_positions)


# 10. Group positions of the same term in the same document

term_doc_positions = (
    term_positions
    .groupByKey()
    .mapValues(lambda positions: sorted(positions))
)


# 11. Group documents belonging to the same term

term_documents = term_doc_positions.map(
    lambda item: (
        item[0][0],
        (item[0][1], item[1])
    )
)


# 12. Build the final positional index

positional_index_rdd = (
    term_documents
    .groupByKey()
    .mapValues(
        lambda docs: dict(
            sorted(
                docs,
                key=lambda item: document_sort_key(item[0])
            )
        )
    )
    .sortByKey()
)


# 13. Collect the final index

positional_index = dict(positional_index_rdd.collect())


# 14. Save the positional index

output_file_path = os.path.join(
    OUTPUT_DIR,
    "positional_index.json"
)

with open(
    output_file_path,
    "w",
    encoding="utf-8"
) as output_file:

    json.dump(
        positional_index,
        output_file,
        indent=4,
        ensure_ascii=False
    )


# 15. Save a readable version and display the results

# Format: term: d1:[positions], d5:[positions], ...
readable_lines = [
    f"{term}: " + ", ".join(
        f"{doc_id}:{positions}"
        for doc_id, positions in docs_dict.items()
    )
    for term, docs_dict in positional_index.items()
]

with open(
    os.path.join(OUTPUT_DIR, "positional_index.txt"),
    "w",
    encoding="utf-8"
) as readable_file:
    readable_file.write("\n".join(readable_lines) + "\n")

total_documents = documents.count()

print("\nTotal Documents:", total_documents)
print("Total Unique Terms:", len(positional_index))

print("\nPositional Index:\n")

for line in readable_lines:
    print(line)


# 16. Stop Spark Session

spark.stop()

print("\nPositional Index created successfully!")
