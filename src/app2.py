import os
import sys
import json
import csv
import math
import re
import shutil
import subprocess
from pathlib import Path

import streamlit as st


# ==========================================
# CONFIGURATION
# ==========================================

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent

DEFAULT_DATA_DIR = Path(
    os.environ.get("IR_DATA_DIR", str(BASE_DIR / "data"))
)

DEFAULT_OUTPUT_DIR = Path(
    os.environ.get("IR_OUTPUT_DIR", str(BASE_DIR / "output"))
)

UPLOAD_ROOT = BASE_DIR / "uploaded_datasets"

st.set_page_config(
    page_title="Healthcare IR",
    layout="centered",
    initial_sidebar_state="expanded"
)


# ==========================================
# LIGHT THEME
# ==========================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #F8FAFC !important;
    color: #000000 !important;
}

header[data-testid="stHeader"] {
    background-color: #F8FAFC !important;
}

[data-testid="stToolbar"] {
    background-color: #F8FAFC !important;
}

.block-container {
    max-width: 950px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #EEF2F7 !important;
    border-right: 1px solid #E2E8F0 !important;
}

section[data-testid="stSidebar"] * {
    color: #000000 !important;
}

[data-testid="stFileUploader"] section {
    background-color: #FFFFFF !important;
    border: 1px dashed #CBD5E1 !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploader"] button {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 1px solid #CBD5E1 !important;
}

/* Text */

h1, h2, h3, h4, p, label {
    color: #000000 !important;
}

.stCaption,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #000000 !important;
    font-weight: 600 !important;
}

/* Bold black text for printing */

.stMarkdown p,
.stMarkdown li,
.stMarkdown strong,
label,
label p,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"],
[data-testid="stAlert"] p,
div[data-testid="stExpander"] summary p,
button[data-baseweb="tab"] p {
    color: #000000 !important;
    font-weight: 600 !important;
}

h1, h2, h3, h4 {
    color: #000000 !important;
    font-weight: 800 !important;
}

/* Input fields */

div[data-baseweb="input"] {
    background-color: #FFFFFF !important;
    border-radius: 8px;
}

div[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    -webkit-text-fill-color: #000000 !important;
}

div[data-baseweb="input"] input::placeholder {
    color: #374151 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #374151 !important;
}

/* Select box */

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border-color: #CBD5E1 !important;
}

div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

/* Labels and radio buttons */

.stTextInput label,
.stSelectbox label,
.stRadio label {
    color: #000000 !important;
}

.stRadio div[role="radiogroup"] label {
    color: #000000 !important;
}

/* Buttons */

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #2563EB !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 9px 20px !important;
}

section[data-testid="stSidebar"] div.stButton > button {
    color: white !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #1D4ED8 !important;
    color: white !important;
}

/* Forms */

[data-testid="stForm"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    padding: 20px !important;
}

/* Result cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
}

/* Code block (postings list) */

[data-testid="stCode"] pre,
[data-testid="stCode"] code {
    background-color: #F1F5F9 !important;
    color: #000000 !important;
    font-weight: 700 !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
}

/* Expanders */

div[data-testid="stExpander"] {
    background-color: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
}

div[data-testid="stExpander"] details {
    background-color: #F8FAFC !important;
}

div[data-testid="stExpander"] summary {
    background-color: #F8FAFC !important;
    color: #000000 !important;
}

div[data-testid="stExpander"] summary:hover {
    color: #2563EB !important;
}

div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background-color: #F8FAFC !important;
    color: #000000 !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #F1F5F9 !important;
    padding: 10px;
    border-radius: 8px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #000000 !important;
}

/* Progress bar */

.stProgress > div > div {
    background-color: #E2E8F0 !important;
}

.stProgress > div > div > div {
    background-color: #2563EB !important;
}

/* Tabs */

button[data-baseweb="tab"] {
    color: #000000 !important;
    font-weight: 700 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #2563EB !important;
}

/* Alerts */

div[data-testid="stAlert"] {
    background-color: #EFF6FF !important;
    color: #000000 !important;
    border-radius: 8px !important;
}

/* Divider */

hr {
    border-color: #E2E8F0 !important;
}

/* Footer and menu */

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DOCUMENT SORTING
# ==========================================

def document_sort_key(name):

    parts = re.split(r"(\d+)", name)

    return tuple(
        (0, int(part)) if part.isdigit()
        else (1, part.casefold())
        for part in parts
    )


# ==========================================
# DATASET IMPORT (SIDEBAR)
# ==========================================

# Active dataset (default = Healthcare dataset)

if "data_dir" not in st.session_state:
    st.session_state["data_dir"] = str(DEFAULT_DATA_DIR)
    st.session_state["output_dir"] = str(DEFAULT_OUTPUT_DIR)
    st.session_state["dataset_label"] = DEFAULT_DATA_DIR.name

if "import_message" not in st.session_state:
    st.session_state["import_message"] = None


def safe_name(name):
    """Make a folder name safe to use inside output folder names."""

    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")

    return cleaned or "dataset"


def list_txt_files(folder):
    """List .txt files (case-insensitive extension) in a folder."""

    folder = Path(folder)

    if not folder.is_dir():
        return []

    return sorted(
        [
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() == ".txt"
        ],
        key=lambda path: document_sort_key(path.stem)
    )


def run_pipeline(data_dir, output_dir):
    """
    Run the same PySpark scripts used from the command line
    on the selected dataset. Results go to a separate output folder.
    """

    environment = os.environ.copy()
    environment["IR_DATA_DIR"] = str(data_dir)
    environment["IR_OUTPUT_DIR"] = str(output_dir)

    logs = []

    for script in ["positional_index.py", "retrieval.py"]:

        process = subprocess.run(
            [sys.executable, str(SRC_DIR / script)],
            cwd=str(BASE_DIR),
            env=environment,
            capture_output=True,
            text=True,
            timeout=900
        )

        logs.append(
            f"$ python src/{script}\n"
            f"{process.stdout}\n{process.stderr}"
        )

        if process.returncode != 0:
            return False, "\n\n".join(logs)

    return True, "\n\n".join(logs)


def activate_dataset(data_dir, label):
    """Process a dataset with PySpark and make it the active one."""

    files = list_txt_files(data_dir)

    if not files:
        st.session_state["import_message"] = (
            "error",
            "No .txt documents were found in that folder."
        )
        return

    output_dir = BASE_DIR / f"output_{safe_name(label)}"

    with st.spinner(
        "Processing dataset with PySpark "
        "(first run may take a few seconds)..."
    ):
        try:
            ok, logs = run_pipeline(data_dir, output_dir)
        except subprocess.TimeoutExpired:
            ok, logs = False, "Processing timed out."

    if ok:

        st.session_state["data_dir"] = str(data_dir)
        st.session_state["output_dir"] = str(output_dir)
        st.session_state["dataset_label"] = label

        st.session_state["import_message"] = (
            "success",
            f"Dataset '{label}' imported: {len(files)} document(s)."
        )

        st.cache_data.clear()

    else:

        st.session_state["import_message"] = ("error", logs[-3000:])


with st.sidebar:

    st.header("Dataset")

    st.caption(
        f"Active dataset: **{st.session_state['dataset_label']}**"
    )

    import_mode = st.radio(
        "Import method",
        ["Folder path", "Upload files"]
    )

    if import_mode == "Folder path":

        folder_input = st.text_input(
            "Dataset folder path",
            placeholder=r"C:\Users\HP\HealthcareIR\test_dataset\2. Technology"
        )

        if st.button("Import and process dataset", key="import_path"):

            folder = Path(folder_input.strip().strip('"'))

            if not folder_input.strip():
                st.session_state["import_message"] = (
                    "error", "Enter a folder path."
                )
            elif not folder.is_dir():
                st.session_state["import_message"] = (
                    "error", f"Folder not found: {folder}"
                )
            else:
                activate_dataset(folder, folder.name)

            st.rerun()

    else:

        uploaded_files = st.file_uploader(
            "Select .txt documents",
            type=["txt"],
            accept_multiple_files=True
        )

        upload_name = st.text_input(
            "Dataset name",
            value="uploaded_dataset"
        )

        if st.button("Import and process dataset", key="import_upload"):

            if not uploaded_files:
                st.session_state["import_message"] = (
                    "error", "Select at least one .txt file."
                )
            else:
                target = UPLOAD_ROOT / safe_name(upload_name)

                if target.exists():
                    shutil.rmtree(target)

                target.mkdir(parents=True, exist_ok=True)

                for uploaded in uploaded_files:

                    file_name = Path(uploaded.name).stem + ".txt"

                    (target / file_name).write_bytes(uploaded.getvalue())

                activate_dataset(target, safe_name(upload_name))

            st.rerun()

    if st.button("Reset to default dataset", key="reset_default"):

        st.session_state["data_dir"] = str(DEFAULT_DATA_DIR)
        st.session_state["output_dir"] = str(DEFAULT_OUTPUT_DIR)
        st.session_state["dataset_label"] = DEFAULT_DATA_DIR.name
        st.session_state["import_message"] = None

        st.cache_data.clear()

        st.rerun()

    message = st.session_state["import_message"]

    if message:

        kind, text = message

        if kind == "success":
            st.success(text)
        else:
            st.error("Import failed.")
            st.code(text, language=None)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data(data_dir, output_dir):

    documents = {}
    index = {}
    idf = {}

    data_path = Path(data_dir)
    output_path = Path(output_dir)

    # Load text documents

    for path in list_txt_files(data_path):

        documents[path.stem] = path.read_text(
            encoding="utf-8-sig"
        )

    # Load positional index

    index_path = output_path / "positional_index.json"

    if index_path.exists():

        with open(index_path, encoding="utf-8") as file:
            index = json.load(file)

    # Load IDF values

    statistics_path = output_path / "term_statistics.csv"

    if statistics_path.exists():

        with open(statistics_path, encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                columns = {
                    key.lower(): key
                    for key in row
                }

                term_column = columns.get("term")
                idf_column = columns.get("idf")

                if term_column and idf_column:

                    idf[row[term_column]] = float(
                        row[idf_column]
                    )

    return documents, index, idf


documents, index, idf = load_data(
    st.session_state["data_dir"],
    st.session_state["output_dir"]
)

docs = sorted(
    documents.keys(),
    key=document_sort_key
)


# ==========================================
# SEARCH FUNCTIONS
# ==========================================

def search_term(term):

    term = term.lower().strip()

    return index.get(term, {})


def search_phrase(phrase):

    words = phrase.lower().split()

    if not words:
        return {}

    first_word = words[0]

    if first_word not in index:
        return {}

    matches = {}

    for doc_id, positions in index[first_word].items():

        starts = []

        for start in positions:

            found = True

            for i in range(1, len(words)):

                word = words[i]

                if (
                    word not in index
                    or doc_id not in index[word]
                    or start + i not in index[word][doc_id]
                ):
                    found = False
                    break

            if found:
                starts.append(start)

        if starts:
            matches[doc_id] = starts

    return matches


# ==========================================
# TF-IDF AND NORMALIZATION
# ==========================================

def calculate_normalized_tfidf():

    weighted_tf = {}

    for term, postings in index.items():

        weighted_tf[term] = {}

        for doc in docs:

            tf = len(postings.get(doc, []))

            weighted_tf[term][doc] = (
                1 + math.log10(tf) if tf > 0 else 0
            )

    tfidf = {}

    for term in index:

        tfidf[term] = {}

        for doc in docs:

            tfidf[term][doc] = (
                weighted_tf[term][doc] * idf.get(term, 0)
            )

    lengths = {}

    for doc in docs:

        lengths[doc] = math.sqrt(
            sum(
                tfidf[term][doc] ** 2
                for term in tfidf
            )
        )

    normalized = {}

    for term in tfidf:

        normalized[term] = {}

        for doc in docs:

            normalized[term][doc] = (
                tfidf[term][doc] / lengths[doc]
                if lengths[doc] > 0
                else 0
            )

    return normalized


normalized_tfidf = calculate_normalized_tfidf()


# ==========================================
# QUERY VECTOR AND SIMILARITY
# ==========================================

def create_query_vector(query):

    vector = {}

    for word in query.lower().split():

        if word in idf:
            vector[word] = idf[word]

    length = math.sqrt(
        sum(value ** 2 for value in vector.values())
    )

    if length == 0:
        return {}

    return {
        word: value / length
        for word, value in vector.items()
    }


def similarity(query_vector, doc_id):

    score = sum(
        weight * normalized_tfidf.get(word, {}).get(doc_id, 0)
        for word, weight in query_vector.items()
    )

    return max(0.0, min(1.0, score))


def rank_documents(query, matching_docs):

    vector = create_query_vector(query)

    results = [
        (doc, similarity(vector, doc))
        for doc in matching_docs
    ]

    return sorted(
        results,
        key=lambda item: (
            -item[1],
            document_sort_key(item[0])
        )
    )


# ==========================================
# DISPLAY SEARCH RESULTS
# ==========================================

def format_postings(matches):
    """
    Format: d1: 1; d2: 1; d4: 4; d5: 1, 3, 7
    Documents are sorted in natural order (d1, d2, ..., d10).
    """

    parts = []

    for doc_id in sorted(matches.keys(), key=document_sort_key):

        positions = ", ".join(
            str(p) for p in sorted(matches[doc_id])
        )

        parts.append(f"{doc_id}: {positions}")

    return "; ".join(parts)


def display_results(query, matches, label=None):

    if not matches:

        st.info("No matching documents found.")
        return

    st.success(
        f"{len(matches)} matching document(s) found."
    )

    # ---------- Postings list in document order ----------

    st.markdown(f"**{label or query}**")

    st.code(
        format_postings(matches),
        language=None
    )

    # ---------- Scores (kept in document order) ----------

    scores = dict(
        rank_documents(query, list(matches.keys()))
    )

    st.caption(
        "Results are shown in document order. "
        "Each score is the cosine similarity with the query."
    )

    for doc_id in sorted(matches.keys(), key=document_sort_key):

        score = scores.get(doc_id, 0.0)
        positions = sorted(matches[doc_id])

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:

                st.subheader(doc_id.upper())

                st.caption(
                    f"Matching positions: {', '.join(map(str, positions))}"
                )

            with col2:

                st.metric(
                    "Similarity Score",
                    f"{score:.4f}"
                )

            st.progress(score)

            with st.expander("View document"):

                st.write(
                    documents.get(
                        doc_id,
                        "Document content unavailable."
                    )
                )


# ==========================================
# MAIN INTERFACE
# ==========================================

st.title("Healthcare Information Retrieval")

st.caption(
    "Search documents using term, phrase and Boolean queries. "
    "Import any folder of .txt files from the sidebar."
)

st.caption(
    f"Active dataset: {st.session_state['dataset_label']} "
    f"| Documents: {len(documents)} "
    f"| Unique terms: {len(index)}"
)

st.divider()


# Check project data

if not documents:

    st.warning(
        "No documents found. Check your data folder."
    )

if not index:

    st.warning(
        "Positional index not found. Run the project first "
        "or import a dataset from the sidebar."
    )

if not idf:

    st.warning(
        "IDF data not found. Similarity scores may be zero."
    )


# ==========================================
# SEARCH TABS
# ==========================================

search_tab, boolean_tab = st.tabs(
    ["Search", "Boolean Search"]
)


# ==========================================
# TERM AND PHRASE SEARCH
# ==========================================

with search_tab:

    st.subheader("Search Documents")

    with st.form("search_form"):

        query = st.text_input(
            "Enter your query",
            placeholder="Example: patient care"
        )

        search_type = st.radio(
            "Search type",
            ["Single Term", "Phrase Search"],
            horizontal=True
        )

        search_button = st.form_submit_button(
            "Search",
            type="primary"
        )

    if search_button:

        words = query.lower().split()

        if not words:

            st.warning("Enter a search query.")

        elif search_type == "Single Term" and len(words) != 1:

            st.warning(
                "Enter one word for term search."
            )

        else:

            if search_type == "Single Term":

                matches = search_term(query)

            else:

                matches = search_phrase(query)

            st.divider()

            st.subheader("Search Results")

            display_results(query, matches)


# ==========================================
# BOOLEAN SEARCH
# ==========================================

with boolean_tab:

    st.subheader("Boolean Search")

    with st.form("boolean_form"):

        phrase1 = st.text_input(
            "First phrase",
            placeholder="Example: patient care"
        )

        phrase2 = st.text_input(
            "Second phrase",
            placeholder="Example: medical research"
        )

        operator = st.selectbox(
            "Operator",
            ["AND", "AND NOT"]
        )

        boolean_button = st.form_submit_button(
            "Run Search",
            type="primary"
        )

    if boolean_button:

        if not phrase1.strip() or not phrase2.strip():

            st.warning(
                "Enter both phrases."
            )

        else:

            first_matches = set(
                search_phrase(phrase1).keys()
            )

            second_matches = set(
                search_phrase(phrase2).keys()
            )

            if operator == "AND":

                matching_docs = (
                    first_matches & second_matches
                )

                query_for_ranking = (
                    phrase1 + " " + phrase2
                )

            else:

                matching_docs = (
                    first_matches - second_matches
                )

                query_for_ranking = phrase1

            st.divider()

            st.subheader("Boolean Results")

            st.caption(
                f"{phrase1} {operator} {phrase2}"
            )

            # Keep the positions of the first phrase
            # for documents satisfying the Boolean condition.

            first_phrase_matches = search_phrase(phrase1)

            matches = {
                doc: first_phrase_matches[doc]
                for doc in matching_docs
                if doc in first_phrase_matches
            }

            display_results(
                query_for_ranking,
                matches,
                label=f"{phrase1} {operator} {phrase2}"
            )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Healthcare Information Retrieval System | Python · PySpark · Streamlit"
)
#RUN WITH python -m streamlit run src/app2.py