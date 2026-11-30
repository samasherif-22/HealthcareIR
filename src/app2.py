import os
import json
import csv
import math
import re
from pathlib import Path

import streamlit as st


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = Path(
    os.environ.get("IR_DATA_DIR", str(BASE_DIR / "data"))
)

OUTPUT_DIR = Path(
    os.environ.get("IR_OUTPUT_DIR", str(BASE_DIR / "output"))
)

st.set_page_config(
    page_title="Healthcare IR",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==========================================
# LIGHT THEME
# ==========================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #F8FAFC !important;
    color: #111827 !important;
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

/* Text */

h1, h2, h3, h4, p, label {
    color: #111827 !important;
}

.stCaption {
    color: #6B7280 !important;
}

/* Input fields */

div[data-baseweb="input"] {
    background-color: #FFFFFF !important;
    border-radius: 8px;
}

div[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    -webkit-text-fill-color: #111827 !important;
}

div[data-baseweb="input"] input::placeholder {
    color: #94A3B8 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #94A3B8 !important;
}

/* Select box */

div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border-color: #CBD5E1 !important;
}

div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li {
    background-color: #FFFFFF !important;
    color: #111827 !important;
}

/* Labels and radio buttons */

.stTextInput label,
.stSelectbox label,
.stRadio label {
    color: #111827 !important;
}

.stRadio div[role="radiogroup"] label {
    color: #111827 !important;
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
    color: #111827 !important;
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
    color: #111827 !important;
}

div[data-testid="stExpander"] summary:hover {
    color: #2563EB !important;
}

div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background-color: #F8FAFC !important;
    color: #111827 !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #F1F5F9 !important;
    padding: 10px;
    border-radius: 8px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #111827 !important;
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
    color: #475569 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #2563EB !important;
}

/* Alerts */

div[data-testid="stAlert"] {
    background-color: #EFF6FF !important;
    color: #111827 !important;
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
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    documents = {}
    index = {}
    idf = {}

    # Load text documents

    if DATA_DIR.exists():

        file_paths = sorted(
            DATA_DIR.glob("*.txt"),
            key=lambda path: document_sort_key(path.stem)
        )

        for path in file_paths:

            documents[path.stem] = path.read_text(
                encoding="utf-8"
            )

    # Load positional index

    index_path = OUTPUT_DIR / "positional_index.json"

    if index_path.exists():

        with open(index_path, encoding="utf-8") as file:
            index = json.load(file)

    # Load IDF values

    statistics_path = OUTPUT_DIR / "term_statistics.csv"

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


documents, index, idf = load_data()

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
    "Search healthcare documents using term, phrase and Boolean queries."
)

st.divider()


# Check project data

if not documents:

    st.warning(
        "No documents found. Check your data folder."
    )

if not index:

    st.warning(
        "Positional index not found. Run the project first."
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