# Healthcare Information Retrieval System

A Python-based Information Retrieval System built with **PySpark** to process text documents, build a **Positional Index**, perform search operations, calculate TF-IDF scores, and rank documents based on query similarity.

The project also supports testing with different datasets, including different domains, document counts, and file names, without hardcoding document-specific results.

---

## Project Overview

The main goal of this project is to build an Information Retrieval System that helps users find relevant documents based on their search queries.

The system processes a collection of `.txt` documents and builds a Positional Index that stores each term, the documents containing it, and all its positions within those documents.

This allows the system to support both simple term searches and phrase searches.

## Key Features

- **PySpark Processing:** Uses Apache Spark through PySpark for data processing.
- **Document Collection:** Reads multiple `.txt` files from a specified dataset folder.
- **Positional Index:** Stores terms, document IDs, and their 1-based positions.
- **Term Search:** Finds documents containing a specific term.
- **Phrase Search:** Finds exact phrases by checking consecutive term positions.
- **Boolean Retrieval:** Supports Boolean AND and AND NOT operations.
- **Term Statistics:** Calculates Term Frequency (TF), Weighted TF, Document Frequency (DF), and Inverse Document Frequency (IDF).
- **TF-IDF:** Builds TF-IDF matrices and calculates document vector lengths.
- **Normalization:** Generates normalized TF-IDF vectors.
- **Document Ranking:** Uses cosine similarity to rank documents according to a query.
- **Dataset Flexibility:** Supports different datasets without changing the source code.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PySpark | Data processing |
| Apache Spark | Processing engine |
| JSON | Storing the Positional Index |
| CSV | Storing retrieval statistics and matrices |
| PowerShell | Running and configuring the application |

## Project Structure

```text
HealthcareIR/
│
├── data/
│   └── Healthcare text documents
│
├── output/
│   └── Healthcare processing results
│
├── test_dataset/
│   ├── 2. Technology/
│   │   └── Technology text documents
│   │
│   └── Technology_Renamed/
│       └── Renamed Technology documents
│
├── output_technology/
│   └── Technology processing results
│
├── output_technology_renamed/
│   └── Results for renamed documents
│
└── src/
    ├── positional_index.py
    ├── retrieval.py
    ├── phrase_queries.py
    ├── app.py
    └── main.py
```

## How the System Works

The project follows these main processing stages:

### 1. Document Processing and Positional Index

The system reads all `.txt` documents from the selected dataset folder.

It processes the document contents and builds a Positional Index.

Example:

```text
patient:
    d1: [1]
    d5: [1, 3, 7]
    d6: [4]
```

Each term is associated with its document IDs and all positions where it appears.

### 2. Term Statistics and TF-IDF

The system calculates:

- Term Frequency (TF)
- Weighted Term Frequency
- Document Frequency (DF)
- Inverse Document Frequency (IDF)

It then generates the TF-IDF matrix, calculates document vector lengths, and creates normalized TF-IDF vectors.

### 3. Query Processing

The system supports:

- Single-term queries
- Exact phrase queries
- Boolean AND
- Boolean AND NOT

### 4. Similarity and Ranking

The system creates a query vector and calculates cosine similarity between the query and document vectors.

Documents are then ranked according to their similarity scores.

---

## Installation and Setup

### Requirements

- Python
- Java (required by Apache Spark)
- PySpark

Install PySpark:

```bash
pip install pyspark
```

Clone the repository:

```bash
git clone https://github.com/samasherif-22/HealthcareIR.git
```

Navigate to the project folder:

```bash
cd HealthcareIR
```

## How to Run

Run the following commands from the project root directory.

### Step 1: Build the Positional Index

```bash
python src/positional_index.py
```

This reads the documents from the default `data/` folder and saves:

```text
output/positional_index.json
```

### Step 2: Calculate Retrieval Statistics

```bash
python src/retrieval.py
```

This generates the TF, Weighted TF, DF, IDF, TF-IDF, vector length, and normalized TF-IDF outputs.

### Step 3: Run Queries and Ranking

```bash
python src/phrase_queries.py
```

This performs the configured sample queries, Boolean operations, cosine similarity calculations, and document ranking.

---

## Dataset Flexibility

One of the important project features is the ability to process different datasets without modifying the source code.

The input and output folders can be configured using environment variables:

- `IR_DATA_DIR`: Specifies the dataset folder.
- `IR_OUTPUT_DIR`: Specifies the output folder.

### Example: Technology Dataset

In Windows PowerShell:

```powershell
$env:IR_DATA_DIR = (Resolve-Path ".\test_dataset\2. Technology").Path
$env:IR_OUTPUT_DIR = Join-Path (Get-Location) "output_technology"

python src/positional_index.py
python src/retrieval.py
```

Configure sample queries:

```powershell
$env:IR_SAMPLE_PHRASES = "machine learning;data science"
$env:IR_SINGLE_TERM_QUERIES = "machine;learning;cloud"

python src/phrase_queries.py
```

### Example: Different Document Names and Count

The system was also tested with a dataset containing:

- 7 documents instead of 10.
- Different document names (`tech_01.txt`, `tech_02.txt`, etc.).
- A different output folder.

```powershell
$env:IR_DATA_DIR = (Resolve-Path ".\test_dataset\Technology_Renamed").Path
$env:IR_OUTPUT_DIR = Join-Path (Get-Location) "output_technology_renamed"

python src/positional_index.py
python src/retrieval.py
python src/phrase_queries.py
```

These tests demonstrate that the system does not depend on fixed document IDs, file names, or a specific dataset domain.

---

## Generated Output Files

The system generates the following files:

| File | Description |
|---|---|
| `positional_index.json` | Stores terms, document IDs, and positions |
| `tf_matrix.csv` | Term Frequency matrix |
| `weighted_tf.csv` | Weighted Term Frequency matrix |
| `term_statistics.csv` | Term statistics including DF and IDF |
| `tfidf.csv` | TF-IDF matrix |
| `vector_lengths.csv` | Document vector lengths |
| `normalized_tfidf.csv` | Normalized TF-IDF matrix |

## Testing and Validation

The project was tested using different datasets to verify the correctness and flexibility of the implementation.

| Dataset | Documents | Total Tokens | Unique Terms |
|---|---:|---:|---:|
| Healthcare | 10 | 60 | 28 |
| Technology | 10 | 64 | 27 |
| Technology (Renamed) | 7 | 42 | 23 |

Validation included:

- Checking term positions in the Positional Index.
- Verifying document IDs and document ordering.
- Testing phrase query results.
- Testing Boolean AND and AND NOT operations.
- Checking TF, Weighted TF, DF, and IDF calculations.
- Verifying normalized TF-IDF vectors.
- Testing different document counts and file names.

## Repository

GitHub: https://github.com/samasherif-22/HealthcareIR

---

**Information Retrieval Project**

Built with Python and PySpark.
