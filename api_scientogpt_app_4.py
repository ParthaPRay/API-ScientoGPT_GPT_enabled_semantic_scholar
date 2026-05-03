# ============================================================
# API-ScientoGPT
# Semantic Scholar + ChatGPT Based Research Front and
# Citation-Gap Discovery System
# ============================================================
#
# Author: Partha Pratim Ray
#
# Purpose:
#   This Streamlit application retrieves scholarly papers using the
#   Semantic Scholar Academic Graph API and applies quantitative
#   scientometric analysis plus ChatGPT-based scholarly interpretation.
#
# Main features:
#   1. User-provided Semantic Scholar API key
#   2. User-provided OpenAI API key
#   3. Topic-based paper retrieval
#   4. Publication trend analysis
#   5. Citation and influential citation analysis
#   6. Publication type distribution
#   7. Field-of-study distribution
#   8. Open-access availability analysis
#   9. Citation-gap score computation
#   10. Citation-gap index computation
#   11. Under-cited but semantically relevant paper discovery
#   12. GPT-generated scholarly insights
#   13. GPT-generated research gaps
#   14. GPT-generated future research questions
#   15. GPT-generated review article outline
#   16. Standard numbered bibliography
#   17. CSV and JSON export
#   18. Execution-time and API-performance evaluation metrics
#
# ============================================================
# LOCAL MACHINE INSTALLATION
# ============================================================
#
# Create virtual environment:
#
#   python3 -m venv venv
#   source venv/bin/activate
#
# On Windows:
#
#   python -m venv venv
#   venv\Scripts\activate
#
# Install dependencies:
#
#   pip install streamlit pandas numpy requests plotly openai scikit-learn
#
# Run the app:
#
#   streamlit run api_scientogpt_app_3.py
#
# ============================================================


# ============================================================
# STEP 1: Import required libraries
# ============================================================

import re
import time
import json
from datetime import datetime

import requests
import numpy as np
import pandas as pd
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# ============================================================
# STEP 2: Streamlit page configuration
# ============================================================

st.set_page_config(
    page_title="API-ScientoGPT",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# STEP 3: Custom CSS for a polished academic dashboard
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .title-box {
        padding: 1.4rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f172a, #1e3a8a, #0369a1);
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.25);
    }

    .title-box h1 {
        margin-bottom: 0.2rem;
        font-size: 2.2rem;
        font-weight: 800;
    }

    .title-box p {
        font-size: 1rem;
        opacity: 0.95;
    }

    .metric-card {
        padding: 1rem;
        border-radius: 16px;
        background-color: white;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        border: 1px solid #e2e8f0;
        text-align: center;
    }

    .metric-card h3 {
        margin: 0;
        font-size: 1.8rem;
        color: #1e3a8a;
    }

    .metric-card p {
        margin: 0;
        color: #475569;
        font-size: 0.9rem;
    }

    .metric-card .metric-subtext {
        margin-top: 0.25rem;
        color: #64748b;
        font-size: 0.72rem;
    }

    .paper-card {
        padding: 1.2rem;
        border-radius: 16px;
        background-color: white;
        border: 1px solid #e2e8f0;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
    }

    .paper-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.4rem;
    }

    .paper-meta {
        color: #475569;
        font-size: 0.88rem;
        margin-bottom: 0.3rem;
    }

    .small-note {
        font-size: 0.85rem;
        color: #64748b;
    }

    .gpt-box {
        padding: 1.2rem;
        border-radius: 16px;
        background-color: #ffffff;
        border-left: 6px solid #2563eb;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }

    .warning-box {
        padding: 1rem;
        border-radius: 14px;
        background-color: #fff7ed;
        border: 1px solid #fed7aa;
        color: #7c2d12;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# STEP 4: Application title
# ============================================================

st.markdown(
    """
    <div class="title-box">
        <h1>📚 API-ScientoGPT</h1>
        <p>
        Semantic Scholar + ChatGPT based research-front detection,
        citation-gap analysis, under-cited paper discovery, and
        scholarly insight generation.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# STEP 5: Sidebar configuration
# ============================================================

st.sidebar.header("🔐 API Keys")

st.sidebar.markdown(
    """
    Provide your API keys during execution.

    **Semantic Scholar API Key**  
    Used for retrieving scholarly metadata.

    **OpenAI API Key**  
    Used only when GPT-based insight generation is requested.
    """
)

semantic_scholar_api_key = st.sidebar.text_input(
    "Semantic Scholar API Key",
    type="password",
    placeholder="Paste Semantic Scholar API key here"
)

openai_api_key = st.sidebar.text_input(
    "OpenAI API Key",
    type="password",
    placeholder="Paste OpenAI API key here"
)

st.sidebar.divider()

st.sidebar.header("🔎 Search Configuration")

query = st.sidebar.text_input(
    "Research Topic / Search Query",
    value="large language models edge devices",
    help="Example: large language models edge devices, edge intelligence IoT, TinyML generative AI"
)

year_range = st.sidebar.text_input(
    "Publication Year Range",
    value="2019-2026",
    help="Example: 2019-2026, 2020-, -2024, or 2023"
)

fields_of_study = st.sidebar.multiselect(
    "Fields of Study",
    options=[
        "Computer Science",
        "Medicine",
        "Chemistry",
        "Biology",
        "Materials Science",
        "Physics",
        "Geology",
        "Psychology",
        "Art",
        "History",
        "Geography",
        "Sociology",
        "Business",
        "Political Science",
        "Economics",
        "Philosophy",
        "Mathematics",
        "Engineering",
        "Environmental Science",
        "Agricultural and Food Sciences",
        "Education",
        "Law",
        "Linguistics"
    ],
    default=[
        "Computer Science",
        "Engineering"
    ]
)

publication_types = st.sidebar.multiselect(
    "Publication Types",
    options=[
        "JournalArticle",
        "Conference",
        "Review",
        "Editorial",
        "LettersAndComments",
        "CaseReport",
        "ClinicalTrial",
        "Dataset",
        "MetaAnalysis",
        "News",
        "Study",
        "Book",
        "BookSection"
    ],
    default=[
        "JournalArticle",
        "Conference",
    ]
)

open_access_only = st.sidebar.checkbox(
    "Only Open-Access Papers",
    value=False
)

min_citation_count = st.sidebar.number_input(
    "Minimum Citation Count",
    min_value=0,
    max_value=10000,
    value=0,
    step=1
)

limit = st.sidebar.slider(
    "Number of Papers to Retrieve",
    min_value=10,
    max_value=100,
    value=50,
    step=10
)

st.sidebar.divider()

st.sidebar.header("🤖 GPT Configuration")

gpt_model = st.sidebar.text_input(
    "OpenAI Model",
    value="gpt-5.4-mini",
    help="You may change this to any model available in your OpenAI account."
)

run_gpt = st.sidebar.checkbox(
    "Generate GPT Scholarly Insights",
    value=True
)

top_n_for_gpt = st.sidebar.slider(
    "Top Papers Sent to GPT",
    min_value=5,
    max_value=25,
    value=10,
    step=5
)

st.sidebar.divider()

search_button = st.sidebar.button(
    "🚀 Run API-ScientoGPT",
    use_container_width=True
)


# ============================================================
# STEP 6: Utility functions
# ============================================================

def clean_text(value):
    """
    Safely clean text values.
    """
    if value is None:
        return ""

    value = str(value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def safe_int(value, default=0):
    """
    Convert a value to integer safely.
    """
    try:
        if value is None:
            return default

        return int(value)

    except Exception:
        return default


def safe_float(value, default=0.0):
    """
    Convert a value to float safely.
    """
    try:
        if value is None:
            return default

        return float(value)

    except Exception:
        return default


def normalize_series(series):
    """
    Min-max normalize a pandas Series.
    If all values are equal, return zeros.
    """
    series = pd.to_numeric(series, errors="coerce").fillna(0)

    min_val = series.min()
    max_val = series.max()

    if max_val == min_val:
        return pd.Series(np.zeros(len(series)), index=series.index)

    return (series - min_val) / (max_val - min_val)


def current_year():
    """
    Return current year.
    """
    return datetime.now().year


def truncate_text(text, max_words=45):
    """
    Truncate a text string by number of words.
    """
    text = clean_text(text)
    words = text.split()

    if len(words) <= max_words:
        return text

    return " ".join(words[:max_words]) + "..."


def join_list_values(value):
    """
    Convert list values into comma-separated string.
    """
    if isinstance(value, list):
        return ", ".join([clean_text(v) for v in value if clean_text(v)])

    return clean_text(value)


def format_authors(authors):
    """
    Format author list returned by Semantic Scholar.
    """
    if not isinstance(authors, list):
        return ""

    names = []

    for author in authors:
        if isinstance(author, dict):
            name = clean_text(author.get("name", ""))

            if name:
                names.append(name)

    return ", ".join(names)


def get_first_author(authors_string):
    """
    Extract first author name from a formatted author string.
    """
    if not authors_string:
        return "Unknown"

    return authors_string.split(",")[0].strip()


def make_numbered_bibliography(df):
    """
    Create a numbered bibliography from the retrieved paper metadata.
    This is not strict APA/IEEE, but a clean standard numbered style.
    """
    bibliography_entries = []

    for idx, row in df.reset_index(drop=True).iterrows():
        authors = clean_text(row.get("authors", ""))
        title = clean_text(row.get("title", ""))
        year = clean_text(row.get("year", ""))
        venue = clean_text(row.get("venue", ""))
        url = clean_text(row.get("url", ""))
        doi = clean_text(row.get("doi", ""))

        if not authors:
            authors = "Unknown Author"

        if not venue:
            venue = "Semantic Scholar indexed source"

        entry = f"[{idx + 1}] {authors}. \"{title}.\" {venue}, {year}."

        if doi:
            entry += f" DOI: {doi}."

        if url:
            entry += f" Available: {url}"

        bibliography_entries.append(entry)

    return "\n\n".join(bibliography_entries)


def clean_gpt_report(gpt_output):
    """
    Remove unwanted Markdown-like formatting from GPT output.
    """
    clean_report = str(gpt_output)

    replacements = {
        "###": "",
        "##": "",
        "#": "",
        "**": "",
        "---": "",
        "* ": "",
        "__": "",
        "`": ""
    }

    for old, new in replacements.items():
        clean_report = clean_report.replace(old, new)

    clean_report = clean_report.strip()

    return clean_report


def format_seconds(value):
    """
    Format duration in seconds.
    """
    try:
        return f"{float(value):.4f} s"
    except Exception:
        return "0.0000 s"


def format_mb(value):
    """
    Format memory or payload size in megabytes.
    """
    try:
        return f"{float(value):.4f} MB"
    except Exception:
        return "0.0000 MB"


def estimate_text_token_count(text):
    """
    Estimate token count using a simple approximation.
    This avoids adding extra tokenizer dependencies.
    Approximation: 1 token ≈ 4 characters.
    """
    text = str(text)
    return max(1, int(len(text) / 4))


def compute_dataframe_memory_mb(df):
    """
    Compute DataFrame memory usage in MB.
    """
    if df is None or df.empty:
        return 0.0

    return float(df.memory_usage(deep=True).sum() / (1024 * 1024))


def build_performance_dataframe(metrics):
    """
    Convert performance metrics dictionary into a clean DataFrame.
    """
    metric_rows = []

    for key, value in metrics.items():
        metric_rows.append(
            {
                "Metric": key,
                "Value": value
            }
        )

    return pd.DataFrame(metric_rows)


# ============================================================
# STEP 7: Semantic Scholar API functions
# ============================================================

def build_semantic_scholar_headers(api_key):
    """
    Build headers for Semantic Scholar API.
    If API key is supplied, it must be passed as x-api-key.
    """
    headers = {
        "User-Agent": "API-ScientoGPT/1.0"
    }

    if api_key:
        headers["x-api-key"] = api_key

    return headers


def search_semantic_scholar_papers(
    api_key,
    query_text,
    year_filter,
    selected_fields_of_study,
    selected_publication_types,
    only_open_access,
    min_citations,
    paper_limit
):
    """
    Search papers using the Semantic Scholar Academic Graph API.

    This function keeps the original retrieval logic intact and also returns
    basic API-performance metrics such as request duration, network latency,
    response size, status code, and number of retrieved papers.
    """

    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"

    requested_fields = ",".join([
        "paperId",
        "corpusId",
        "externalIds",
        "url",
        "title",
        "abstract",
        "venue",
        "year",
        "referenceCount",
        "citationCount",
        "influentialCitationCount",
        "isOpenAccess",
        "openAccessPdf",
        "fieldsOfStudy",
        "s2FieldsOfStudy",
        "publicationTypes",
        "publicationDate",
        "journal",
        "authors",
        "tldr"
    ])

    params = {
        "query": query_text,
        "fields": requested_fields,
        "limit": int(paper_limit),
        "offset": 0
    }

    if year_filter:
        params["year"] = year_filter

    if selected_fields_of_study:
        params["fieldsOfStudy"] = ",".join(selected_fields_of_study)

    if selected_publication_types:
        params["publicationTypes"] = ",".join(selected_publication_types)

    if only_open_access:
        params["openAccessPdf"] = ""

    if min_citations > 0:
        params["minCitationCount"] = str(int(min_citations))

    headers = build_semantic_scholar_headers(api_key)

    semantic_api_start_time = time.perf_counter()

    response = requests.get(
        base_url,
        headers=headers,
        params=params,
        timeout=60
    )

    semantic_api_end_time = time.perf_counter()

    semantic_api_duration = semantic_api_end_time - semantic_api_start_time
    semantic_network_latency = response.elapsed.total_seconds()
    semantic_response_size_bytes = len(response.content)
    semantic_response_size_mb = semantic_response_size_bytes / (1024 * 1024)

    if response.status_code != 200:
        raise RuntimeError(
            f"Semantic Scholar API Error {response.status_code}: {response.text}"
        )

    json_parse_start_time = time.perf_counter()
    data = response.json()
    json_parse_end_time = time.perf_counter()

    json_parse_duration = json_parse_end_time - json_parse_start_time

    papers = data.get("data", [])

    semantic_metrics = {
        "Semantic Scholar API Status Code": response.status_code,
        "Semantic Scholar API Duration": format_seconds(semantic_api_duration),
        "Semantic Scholar Reported Network Latency": format_seconds(semantic_network_latency),
        "Semantic Scholar Estimated Client Processing Delay": format_seconds(
            max(semantic_api_duration - semantic_network_latency, 0.0)
        ),
        "Semantic Scholar JSON Parsing Duration": format_seconds(json_parse_duration),
        "Semantic Scholar Response Size": format_mb(semantic_response_size_mb),
        "Semantic Scholar Response Size Bytes": semantic_response_size_bytes,
        "Semantic Scholar Retrieved Paper Count": len(papers),
        "Semantic Scholar Requested Limit": int(paper_limit)
    }

    return papers, semantic_metrics


def convert_papers_to_dataframe(papers):
    """
    Convert Semantic Scholar paper JSON response into a clean DataFrame.
    """

    records = []

    for paper in papers:
        external_ids = paper.get("externalIds", {}) or {}
        journal = paper.get("journal", {}) or {}
        tldr = paper.get("tldr", {}) or {}
        open_access_pdf = paper.get("openAccessPdf", {}) or {}

        authors = paper.get("authors", [])
        fields = paper.get("fieldsOfStudy", [])
        s2_fields = paper.get("s2FieldsOfStudy", [])
        publication_types = paper.get("publicationTypes", [])

        s2_field_names = []

        if isinstance(s2_fields, list):
            for item in s2_fields:
                if isinstance(item, dict):
                    category = clean_text(item.get("category", ""))

                    if category:
                        s2_field_names.append(category)

        formatted_authors = format_authors(authors)

        record = {
            "paperId": clean_text(paper.get("paperId", "")),
            "corpusId": clean_text(paper.get("corpusId", "")),
            "title": clean_text(paper.get("title", "")),
            "abstract": clean_text(paper.get("abstract", "")),
            "url": clean_text(paper.get("url", "")),
            "venue": clean_text(paper.get("venue", "")),
            "year": safe_int(paper.get("year", 0)),
            "publicationDate": clean_text(paper.get("publicationDate", "")),
            "referenceCount": safe_int(paper.get("referenceCount", 0)),
            "citationCount": safe_int(paper.get("citationCount", 0)),
            "influentialCitationCount": safe_int(paper.get("influentialCitationCount", 0)),
            "isOpenAccess": bool(paper.get("isOpenAccess", False)),
            "openAccessPdfUrl": clean_text(open_access_pdf.get("url", "")),
            "openAccessPdfStatus": clean_text(open_access_pdf.get("status", "")),
            "fieldsOfStudy": join_list_values(fields),
            "s2FieldsOfStudy": join_list_values(s2_field_names),
            "publicationTypes": join_list_values(publication_types),
            "journalName": clean_text(journal.get("name", "")),
            "journalVolume": clean_text(journal.get("volume", "")),
            "journalPages": clean_text(journal.get("pages", "")),
            "authors": formatted_authors,
            "firstAuthor": get_first_author(formatted_authors),
            "tldr": clean_text(tldr.get("text", "")),
            "doi": clean_text(external_ids.get("DOI", "")),
            "arxiv": clean_text(external_ids.get("ArXiv", "")),
            "pubmed": clean_text(external_ids.get("PubMed", ""))
        }

        records.append(record)

    df = pd.DataFrame(records)

    if df.empty:
        return df

    df = df.drop_duplicates(subset=["paperId", "title"])
    df = df[df["title"].str.len() > 0]

    return df.reset_index(drop=True)


# ============================================================
# STEP 8: Citation-gap score computation
# ============================================================

def compute_semantic_relevance(df, query_text):
    """
    Compute TF-IDF based semantic relevance between query and paper text.
    This is lightweight and does not require additional embedding APIs.
    """

    if df.empty:
        return df

    text_corpus = []

    for _, row in df.iterrows():
        combined_text = " ".join([
            clean_text(row.get("title", "")),
            clean_text(row.get("abstract", "")),
            clean_text(row.get("tldr", "")),
            clean_text(row.get("fieldsOfStudy", "")),
            clean_text(row.get("s2FieldsOfStudy", ""))
        ])

        text_corpus.append(combined_text)

    all_texts = [query_text] + text_corpus

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2)
        )

        tfidf_matrix = vectorizer.fit_transform(all_texts)
        query_vector = tfidf_matrix[0:1]
        paper_vectors = tfidf_matrix[1:]

        similarities = cosine_similarity(query_vector, paper_vectors).flatten()

    except Exception:
        similarities = np.zeros(len(df))

    df["semanticRelevance"] = similarities

    return df


def compute_citation_gap_score(df, query_text):
    """
    Compute Citation-Gap Score and Citation-Gap Index.

    Raw Citation-Gap Score:
        A conservative composite score that combines semantic relevance,
        recency, influential citation ratio, reference richness, and a
        normalized citation penalty.

    Citation-Gap Index:
        A 0-100 normalized version of the raw score for dashboard readability.
        It does not change the ranking logic; it only improves interpretation.
    """

    if df.empty:
        return df

    df = compute_semantic_relevance(df, query_text)

    this_year = current_year()

    df["paperAge"] = df["year"].apply(
        lambda y: max(this_year - int(y) + 1, 1) if int(y) > 0 else this_year
    )

    df["recencyScore"] = 1 / df["paperAge"]
    df["citationPerYear"] = df["citationCount"] / df["paperAge"]

    df["influentialRatio"] = df.apply(
        lambda row: row["influentialCitationCount"] / row["citationCount"]
        if row["citationCount"] > 0 else 0,
        axis=1
    )

    df["referenceRichness"] = df["referenceCount"]

    df["semanticRelevanceNorm"] = normalize_series(df["semanticRelevance"])
    df["recencyScoreNorm"] = normalize_series(df["recencyScore"])
    df["influentialRatioNorm"] = normalize_series(df["influentialRatio"])
    df["referenceRichnessNorm"] = normalize_series(df["referenceRichness"])
    df["citationCountNorm"] = normalize_series(df["citationCount"])

    df["citationGapScore"] = (
        0.35 * df["semanticRelevanceNorm"]
        + 0.25 * df["recencyScoreNorm"]
        + 0.20 * df["influentialRatioNorm"]
        + 0.20 * df["referenceRichnessNorm"]
        - 0.30 * df["citationCountNorm"]
    )

    df["citationGapScore"] = df["citationGapScore"].round(4)

    df["citationGapIndex"] = normalize_series(df["citationGapScore"]) * 100
    df["citationGapIndex"] = df["citationGapIndex"].round(2)

    df["semanticRelevance"] = df["semanticRelevance"].round(4)
    df["citationPerYear"] = df["citationPerYear"].round(4)
    df["influentialRatio"] = df["influentialRatio"].round(4)

    return df.sort_values(
        by="citationGapScore",
        ascending=False
    ).reset_index(drop=True)


# ============================================================
# STEP 9: GPT insight generation
# ============================================================

def call_openai_gpt(api_key, model, prompt):
    """
    Call OpenAI model for scholarly analysis.

    The function first tries the Responses API style.
    If unavailable for the installed SDK/model combination,
    it tries a Chat Completions fallback.

    This function also returns GPT execution metrics.
    """

    gpt_metrics = {
        "GPT API Executed": "No",
        "GPT API Duration": format_seconds(0),
        "GPT Prompt Character Count": len(str(prompt)),
        "GPT Prompt Estimated Token Count": estimate_text_token_count(prompt),
        "GPT Output Character Count": 0,
        "GPT Output Estimated Token Count": 0,
        "GPT API Mode Used": "Not executed"
    }

    if not api_key:
        return "OpenAI API key was not provided.", gpt_metrics

    if OpenAI is None:
        return "The OpenAI Python package is not installed. Run: pip install openai", gpt_metrics

    try:
        client = OpenAI(api_key=api_key)

        gpt_start_time = time.perf_counter()

        try:
            response = client.responses.create(
                model=model,
                input=prompt
            )

            gpt_end_time = time.perf_counter()
            gpt_duration = gpt_end_time - gpt_start_time

            if hasattr(response, "output_text"):
                output_text = response.output_text
            else:
                output_text = str(response)

            gpt_metrics.update(
                {
                    "GPT API Executed": "Yes",
                    "GPT API Duration": format_seconds(gpt_duration),
                    "GPT Prompt Character Count": len(str(prompt)),
                    "GPT Prompt Estimated Token Count": estimate_text_token_count(prompt),
                    "GPT Output Character Count": len(str(output_text)),
                    "GPT Output Estimated Token Count": estimate_text_token_count(output_text),
                    "GPT API Mode Used": "Responses API"
                }
            )

            return output_text, gpt_metrics

        except Exception as responses_error:
            try:
                gpt_fallback_start_time = time.perf_counter()

                chat_response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an expert in scientometrics, "
                                "bibliometrics, research evaluation, "
                                "literature review writing, and scholarly "
                                "knowledge discovery. Always write in clean "
                                "plain-text academic report format without "
                                "Markdown symbols."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                )

                gpt_fallback_end_time = time.perf_counter()
                gpt_fallback_duration = gpt_fallback_end_time - gpt_fallback_start_time

                output_text = chat_response.choices[0].message.content

                gpt_metrics.update(
                    {
                        "GPT API Executed": "Yes",
                        "GPT API Duration": format_seconds(gpt_fallback_duration),
                        "GPT Prompt Character Count": len(str(prompt)),
                        "GPT Prompt Estimated Token Count": estimate_text_token_count(prompt),
                        "GPT Output Character Count": len(str(output_text)),
                        "GPT Output Estimated Token Count": estimate_text_token_count(output_text),
                        "GPT API Mode Used": "Chat Completions Fallback"
                    }
                )

                return output_text, gpt_metrics

            except Exception as chat_error:
                error_text = (
                    "OpenAI API call failed.\n\n"
                    f"Responses API error: {responses_error}\n\n"
                    f"Chat Completions fallback error: {chat_error}"
                )

                gpt_metrics.update(
                    {
                        "GPT API Executed": "Attempted but failed",
                        "GPT API Mode Used": "Responses API and Chat Completions attempted",
                        "GPT Output Character Count": len(error_text),
                        "GPT Output Estimated Token Count": estimate_text_token_count(error_text)
                    }
                )

                return error_text, gpt_metrics

    except Exception as general_error:
        error_text = f"OpenAI client initialization failed: {general_error}"

        gpt_metrics.update(
            {
                "GPT API Executed": "Attempted but failed",
                "GPT API Mode Used": "Client initialization failed",
                "GPT Output Character Count": len(error_text),
                "GPT Output Estimated Token Count": estimate_text_token_count(error_text)
            }
        )

        return error_text, gpt_metrics


def prepare_paper_summary_for_gpt(df, top_n=10):
    """
    Prepare compact paper metadata for GPT prompt.

    Each paper is explicitly numbered so that GPT can use the same number
    for in-text citations and the final References section.
    """

    selected_df = df.head(top_n).copy()
    paper_blocks = []

    for idx, row in selected_df.iterrows():
        doi = clean_text(row.get("doi", ""))
        url = clean_text(row.get("url", ""))

        if doi:
            identifier = f"DOI: {doi}"
        elif url:
            identifier = f"URL: {url}"
        else:
            identifier = "DOI/URL: Not available"

        block = f"""
Paper [{idx + 1}]
Reference Number: [{idx + 1}]
Title: {clean_text(row.get("title", ""))}
Authors: {clean_text(row.get("authors", ""))}
Year: {clean_text(row.get("year", ""))}
Venue: {clean_text(row.get("venue", ""))}
Publication Type: {clean_text(row.get("publicationTypes", ""))}
Citation Count: {clean_text(row.get("citationCount", ""))}
Influential Citation Count: {clean_text(row.get("influentialCitationCount", ""))}
Reference Count: {clean_text(row.get("referenceCount", ""))}
Semantic Relevance: {clean_text(row.get("semanticRelevance", ""))}
Raw Citation-Gap Score: {clean_text(row.get("citationGapScore", ""))}
Citation-Gap Index: {clean_text(row.get("citationGapIndex", ""))}
Identifier: {identifier}
TLDR: {clean_text(row.get("tldr", ""))}
Abstract: {truncate_text(row.get("abstract", ""), max_words=90)}
"""
        paper_blocks.append(block)

    return "\n".join(paper_blocks)


def generate_gpt_prompt(df, query_text, top_n=10):
    """
    Generate a highly structured, research-grade scholarly prompt for GPT.

    The prompt forces the model to avoid Markdown symbols and to produce
    a clean professional report style suitable for direct inclusion in
    an academic manuscript, technical report, or research proposal.

    This version also forces the generated report to include:
    1. numbered in-text citations such as [1], [2], [3],
    2. citation-grounded claims based only on the retrieved papers,
    3. a numbered References section at the bottom.
    """

    paper_summary = prepare_paper_summary_for_gpt(df, top_n=top_n)

    prompt = f"""
You are an expert scientometric analyst, academic reviewer, research evaluator,
and scholarly communication specialist.

You are given a set of scholarly papers retrieved from the Semantic Scholar
Academic Graph API for the research topic:

"{query_text}"

The retrieved papers have been ranked using a Raw Citation-Gap Score and a
Citation-Gap Index. The Raw Citation-Gap Score combines semantic relevance,
recency, influential citation ratio, reference richness, and normalized
citation count. The Citation-Gap Index is a 0 to 100 normalized version of the
raw score for easier interpretation. These measures are intended to identify
papers that may be recent, conceptually relevant, methodologically important,
or under-recognized in the citation ecosystem.

Your task is to prepare a professional, research-grade scholarly intelligence
report. The report must be written in a polished academic style suitable for:

1. inclusion in a research article,
2. inclusion in a project report,
3. inclusion in a PhD thesis subsection,
4. preparation of a systematic review protocol,
5. preparation of a publishable bibliometric or scientometric study.

STRICT FORMATTING REQUIREMENTS

Do not use Markdown formatting.

Do not use any of the following symbols for formatting:
#
##
###
****
**
---
* bullet symbols

Do not bold any text.

Do not italicize any text.

Do not use Markdown headings.

Do not use Markdown bullet lists unless absolutely necessary.

Use clean numbered section headings only.

Use the following heading style exactly with having paragraph structure:

   Abstract

1. Introduction

2. Main Research Fronts

3. Emerging Themes

4. Under-Cited but Potentially Important Papers

5. Citation-Gap Interpretation

6. Methodological Trends

7. Research Gaps

8. Future Research Questions

9. Possible Review Article Title

10. Conclusion

References

CITATION REQUIREMENTS

You must include numbered in-text citations throughout the report.

Use the citation format numeric [number] to keep citations sequentially do not put next higher citation before than earlier lower citation. For example [3] should not come before [1] in any paragraph.

Each citation number must correspond exactly to the paper number provided in
the retrieved and ranked paper list.

For example:
If the report discusses Paper 1, cite it as [1].
If the report discusses Paper 2, cite it as [2].
If the report discusses Papers 1, 3, and 5 together, cite them as [1], [3], [5].

Do not invent citation numbers. 

Do not cite any paper that is not present in the retrieved and ranked paper list.

Do not include unsupported references.

Do not use author-year citation style.

Do not use APA-style in-text citations.

Do not use footnotes.

Do not use hyperlinks as citations inside the body.

Every major claim about a research front, emerging theme, method, limitation,
or under-cited paper must include at least one in-text citation.

The Main Research Fronts section must include citations in every subsection.

The Emerging Themes section must include citations.

The Under-Cited but Potentially Important Papers section must cite each
paper being discussed.

The Methodological Trends section must cite relevant papers with bullets.

The Research Gaps section should cite papers that motivate each gap with few sub paragraphs.

The Conclusion section must have 100 words.

REFERENCE SECTION REQUIREMENTS

At the end of the report, include a section titled exactly:

References

The References section must contain only the papers that were actually cited
in the report.

Use numbered references in the same order as the paper numbers supplied in the
retrieved and ranked paper list.

Do not renumber the references independently.

For example, if the report cites [1], [3], and [5], the References section
should include:

[1] Authors. "Title." Venue, Year. DOI or URL if available.
[3] Authors. "Title." Venue, Year. DOI or URL if available.
[5] Authors. "Title." Venue, Year. DOI or URL if available.

If DOI is unavailable, use the available Semantic Scholar URL.
If venue is unavailable, write "Semantic Scholar indexed source".
If authors are unavailable, write "Unknown Author".

Do not include uncited papers in the References section.

Do not fabricate missing metadata.

Use only the metadata provided in the retrieved and ranked paper list.

WRITING STYLE REQUIREMENTS

Write in formal academic prose.

Use complete paragraphs.

Avoid exaggerated claims.

Avoid unsupported claims.

Avoid promotional language.

Avoid casual expressions.

Use cautious academic language such as:
"the retrieved corpus suggests",
"the evidence indicates",
"the available metadata implies",
"this pattern may reflect",
"the findings should be interpreted cautiously",
"the citation profile appears to be shaped by recency".

Do not say that a paper is definitely important only because it has a high
Citation-Gap Score or Citation-Gap Index. Instead, say that it may warrant
closer scholarly attention.

REPORT CONTENT REQUIREMENTS

1. Executive Summary
Write a compact but rich overview of the retrieved literature. Explain the
overall maturity of the field, dominant directions, and whether the topic
appears emerging, consolidating, or mature. Use in-text citations.

2. Main Research Fronts
Identify the major research fronts visible in the retrieved papers. For each
front, explain:
a. the technical focus,
b. the kinds of methods being used,
c. the practical motivation,
d. the relationship with the broader research topic.
Use in-text citations in every subsection.

3. Emerging Themes
Identify new or fast-growing themes. These may include model compression,
quantization, split inference, federated adaptation, multimodal edge AI,
privacy-preserving inference, sustainable AI, hardware-aware deployment,
domain-specific edge applications, or other themes visible in the retrieved
papers. Use in-text citations.

4. Under-Cited but Potentially Important Papers
Discuss papers that appear recent, semantically relevant, reference-rich, or
methodologically promising but have not yet accumulated many citations. Do not
overstate their importance. Explain why they may deserve further review. Cite
each paper discussed.

5. Citation-Gap Interpretation
Interpret both the Raw Citation-Gap Score and the Citation-Gap Index carefully.
Explain that the index improves readability but does not prove scholarly
importance. Mention that citation counts are time-dependent and that recent
papers may naturally have low citation counts. Use in-text citations where
specific papers are discussed.

6. Methodological Trends
Discuss recurring methods, tools, architectures, evaluation styles, datasets,
deployment assumptions, and computational strategies visible across the corpus.
Use in-text citations.

7. Research Gaps
Identify specific research gaps. These should be actionable and suitable for
future research. Avoid generic statements. Each gap should explain:
a. what is missing,
b. why it matters,
c. what kind of study could address it.
Use in-text citations to support each gap.

8. Future Research Questions
Generate precise research questions. These should be suitable for a research
article, PhD work, or systematic review. Write them as RQ1, RQ2, RQ3, and so on.
Citations may be included where appropriate.

9. Possible Review Article Title
Suggest one strong, publishable review article title based on the retrieved
corpus.

10. Suggested Review Article Outline
Provide a structured outline for a possible review article. Use clean numbering
only. Do not use Markdown symbols. Include citations where useful.

11. Limitations of the Automated Analysis
Explain the limitations of relying on API metadata, citation counts, abstracts,
TLDR summaries, and automated LLM interpretation. Use formal and cautious prose.

12. Concluding Scholarly Remarks
Provide a mature conclusion that links the retrieved evidence, citation-gap
analysis, and future research potential. Include in-text citations.

13. References
List only cited papers, using the exact citation numbers corresponding to the
paper numbers in the retrieved paper list.

OUTPUT FORMAT REQUIREMENTS

Return only the final report.

Do not include the prompt.

Do not mention that you are ChatGPT.

Do not mention Markdown.

Do not include code.

Do not include raw JSON.

Do not include decorative separators.

Do not use headings with colon marks unless necessary.

Use numbered sections and well-formed paragraphs.

Ensure that the report contains in-text citations in square brackets.

Ensure that every cited number has a matching entry in the References section.

Ensure that every reference in the References section has been cited at least
once in the main report.

Retrieved and ranked papers:

{paper_summary}
"""

    return prompt


# ============================================================
# STEP 10: Visualization functions
# ============================================================

def plot_yearly_publication_trend(df):
    """
    Plot year-wise publication trend with colorful bars and trend line.
    """

    yearly = (
        df[df["year"] > 0]
        .groupby("year")
        .size()
        .reset_index(name="paperCount")
        .sort_values("year")
    )

    if yearly.empty:
        st.info("No year information available for publication trend.")
        return

    fig = px.bar(
        yearly,
        x="year",
        y="paperCount",
        color="year",
        text="paperCount",
        title="Year-wise Publication Trend",
        labels={
            "year": "Publication Year",
            "paperCount": "Number of Papers"
        },
        color_continuous_scale="Turbo"
    )

    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["paperCount"],
            mode="lines+markers",
            name="Trend Line",
            line=dict(width=4),
            marker=dict(size=8)
        )
    )

    fig.update_layout(
        height=500,
        template="plotly_white",
        showlegend=False,
        title_font=dict(size=22),
        xaxis=dict(tickmode="linear")
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_citation_trend(df):
    """
    Plot citation trend by publication year.
    """

    yearly = (
        df[df["year"] > 0]
        .groupby("year")
        .agg(
            totalCitations=("citationCount", "sum"),
            avgCitations=("citationCount", "mean"),
            totalInfluentialCitations=("influentialCitationCount", "sum")
        )
        .reset_index()
        .sort_values("year")
    )

    if yearly.empty:
        st.info("No year information available for citation trend.")
        return

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=yearly["year"],
            y=yearly["totalCitations"],
            name="Total Citations",
            text=yearly["totalCitations"]
        )
    )

    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["totalInfluentialCitations"],
            mode="lines+markers",
            name="Influential Citations",
            line=dict(width=4)
        )
    )

    fig.update_layout(
        title="Citation and Influential Citation Trend",
        xaxis_title="Publication Year",
        yaxis_title="Citation Count",
        template="plotly_white",
        height=500,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_publication_type_distribution(df):
    """
    Plot publication type distribution.
    """

    type_records = []

    for _, row in df.iterrows():
        types = clean_text(row.get("publicationTypes", ""))

        if types:
            for item in types.split(","):
                item = item.strip()

                if item:
                    type_records.append(item)

    if not type_records:
        st.info("No publication type information available.")
        return

    type_df = (
        pd.DataFrame({"publicationType": type_records})
        .groupby("publicationType")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    fig = px.bar(
        type_df,
        x="publicationType",
        y="count",
        color="publicationType",
        text="count",
        title="Publication Type Distribution",
        labels={
            "publicationType": "Publication Type",
            "count": "Number of Papers"
        }
    )

    fig.add_trace(
        go.Scatter(
            x=type_df["publicationType"],
            y=type_df["count"],
            mode="lines+markers",
            name="Distribution Trend",
            line=dict(width=4)
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=500,
        showlegend=False,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_field_distribution(df):
    """
    Plot field-of-study distribution.
    """

    field_records = []

    for _, row in df.iterrows():
        fields = clean_text(row.get("fieldsOfStudy", ""))

        if fields:
            for item in fields.split(","):
                item = item.strip()

                if item:
                    field_records.append(item)

    if not field_records:
        st.info("No field-of-study information available.")
        return

    field_df = (
        pd.DataFrame({"field": field_records})
        .groupby("field")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=True)
    )

    fig = px.bar(
        field_df,
        x="count",
        y="field",
        color="field",
        orientation="h",
        text="count",
        title="Field-of-Study Distribution",
        labels={
            "count": "Number of Papers",
            "field": "Field of Study"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=500,
        showlegend=False,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_citation_gap_scatter(df):
    """
    Plot Citation-Gap Index against citation count.
    """

    if df.empty:
        return

    fig = px.scatter(
        df,
        x="citationCount",
        y="citationGapIndex",
        size="semanticRelevanceNorm",
        hover_name="title",
        hover_data=[
            "year",
            "venue",
            "citationCount",
            "influentialCitationCount",
            "referenceCount",
            "semanticRelevance",
            "citationGapScore",
            "citationGapIndex"
        ],
        title="Citation-Gap Index vs Citation Count",
        labels={
            "citationCount": "Citation Count",
            "citationGapIndex": "Citation-Gap Index",
            "citationGapScore": "Raw Citation-Gap Score"
        }
    )

    fig.update_traces(
        marker=dict(
            opacity=0.78,
            line=dict(width=1, color="DarkSlateGrey")
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=560,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_citation_vs_reference_bubble(df):
    """
    Plot citation count vs reference count using professional bubbles.
    """

    if df.empty:
        return

    fig = px.scatter(
        df,
        x="referenceCount",
        y="citationCount",
        size="influentialCitationCount",
        hover_name="title",
        hover_data=[
            "year",
            "venue",
            "citationGapScore",
            "citationGapIndex",
            "semanticRelevance"
        ],
        title="Citation Count vs Reference Count",
        labels={
            "referenceCount": "Reference Count",
            "citationCount": "Citation Count",
            "influentialCitationCount": "Influential Citation Count",
            "citationGapScore": "Raw Citation-Gap Score",
            "citationGapIndex": "Citation-Gap Index"
        }
    )

    fig.update_traces(
        marker=dict(
            color="rgba(37, 99, 235, 0.72)",
            line=dict(width=1.5, color="rgba(15, 23, 42, 0.85)")
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=560,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_open_access_distribution(df):
    """
    Plot open-access availability.
    """

    if df.empty:
        return

    oa_df = (
        df.groupby("isOpenAccess")
        .size()
        .reset_index(name="count")
    )

    oa_df["Open Access Status"] = oa_df["isOpenAccess"].apply(
        lambda x: "Open Access" if x else "Not Open Access / Unknown"
    )

    fig = px.pie(
        oa_df,
        names="Open Access Status",
        values="count",
        title="Open-Access Availability",
        hole=0.45
    )

    fig.update_layout(
        template="plotly_white",
        height=480,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_top_venues(df, top_n=10):
    """
    Plot top publication venues.
    """

    venue_df = df.copy()
    venue_df["venueClean"] = venue_df["venue"].replace("", "Unknown Venue")

    venue_counts = (
        venue_df.groupby("venueClean")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top_n)
        .sort_values("count", ascending=True)
    )

    if venue_counts.empty:
        st.info("No venue information available.")
        return

    fig = px.bar(
        venue_counts,
        x="count",
        y="venueClean",
        color="venueClean",
        orientation="h",
        text="count",
        title=f"Top {top_n} Publication Venues",
        labels={
            "count": "Number of Papers",
            "venueClean": "Venue"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=560,
        showlegend=False,
        title_font=dict(size=22)
    )

    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# STEP 11: Paper card display
# ============================================================

def display_paper_cards(df, top_n=10):
    """
    Display top paper cards.
    """

    if df.empty:
        st.info("No papers to display.")
        return

    for idx, row in df.head(top_n).iterrows():
        title = clean_text(row.get("title", "Untitled"))
        authors = clean_text(row.get("authors", ""))
        year = clean_text(row.get("year", ""))
        venue = clean_text(row.get("venue", ""))
        citation_count = clean_text(row.get("citationCount", "0"))
        influential = clean_text(row.get("influentialCitationCount", "0"))
        raw_gap_score = clean_text(row.get("citationGapScore", ""))
        gap_index = clean_text(row.get("citationGapIndex", ""))
        semantic_relevance = clean_text(row.get("semanticRelevance", ""))
        abstract = truncate_text(row.get("abstract", ""), max_words=70)
        url = clean_text(row.get("url", ""))
        tldr = clean_text(row.get("tldr", ""))

        st.markdown(
            f"""
            <div class="paper-card">
                <div class="paper-title">{idx + 1}. {title}</div>
                <div class="paper-meta"><b>Authors:</b> {authors}</div>
                <div class="paper-meta"><b>Year:</b> {year} | <b>Venue:</b> {venue}</div>
                <div class="paper-meta">
                    <b>Citations:</b> {citation_count} |
                    <b>Influential Citations:</b> {influential} |
                    <b>Semantic Relevance:</b> {semantic_relevance} |
                    <b>Raw Gap Score:</b> {raw_gap_score} |
                    <b>Gap Index:</b> {gap_index}
                </div>
                <div class="paper-meta"><b>TLDR:</b> {tldr}</div>
                <div class="small-note"><b>Abstract:</b> {abstract}</div>
                <div class="small-note"><b>URL:</b> {url}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# STEP 12: Main execution
# ============================================================

if not search_button:
    st.markdown(
        """
        <div class="warning-box">
        <b>How to use:</b><br>
        1. Enter your Semantic Scholar API key in the sidebar.<br>
        2. Enter your OpenAI API key if GPT insights are required.<br>
        3. Select the research topic, year range, fields, and publication types.<br>
        4. Click <b>Run API-ScientoGPT</b>.<br><br>
        Suggested topic for publishable work:
        <b>large language models edge devices</b>
        </div>
        """,
        unsafe_allow_html=True
    )

else:
    try:
        total_execution_start_time = time.perf_counter()

        semantic_metrics = {}
        gpt_metrics = {
            "GPT API Executed": "No",
            "GPT API Duration": format_seconds(0),
            "GPT Prompt Character Count": 0,
            "GPT Prompt Estimated Token Count": 0,
            "GPT Output Character Count": 0,
            "GPT Output Estimated Token Count": 0,
            "GPT API Mode Used": "Not executed"
        }

        # ====================================================
        # STEP 12.1: Semantic Scholar retrieval
        # ====================================================

        with st.spinner("Retrieving papers from Semantic Scholar..."):
            papers, semantic_metrics = search_semantic_scholar_papers(
                api_key=semantic_scholar_api_key,
                query_text=query,
                year_filter=year_range,
                selected_fields_of_study=fields_of_study,
                selected_publication_types=publication_types,
                only_open_access=open_access_only,
                min_citations=min_citation_count,
                paper_limit=limit
            )

            dataframe_conversion_start_time = time.perf_counter()
            df = convert_papers_to_dataframe(papers)
            dataframe_conversion_end_time = time.perf_counter()

            dataframe_conversion_duration = (
                dataframe_conversion_end_time - dataframe_conversion_start_time
            )

        if df.empty:
            st.error("No papers were retrieved. Try a broader query or fewer filters.")
            st.stop()

        # ====================================================
        # STEP 12.2: Citation-gap computation
        # ====================================================

        with st.spinner("Computing semantic relevance, citation-gap score, and citation-gap index..."):
            citation_gap_start_time = time.perf_counter()
            df = compute_citation_gap_score(df, query)
            citation_gap_end_time = time.perf_counter()

            citation_gap_duration = citation_gap_end_time - citation_gap_start_time

        st.success(f"Retrieved and analyzed {len(df)} papers.")

        # ====================================================
        # STEP 13: Dashboard metrics
        # ====================================================

        total_papers = len(df)
        total_citations = int(df["citationCount"].sum())
        total_influential = int(df["influentialCitationCount"].sum())
        avg_citations = float(df["citationCount"].mean())
        open_access_count = int(df["isOpenAccess"].sum())
        avg_gap_score = float(df["citationGapScore"].mean())
        avg_gap_index = float(df["citationGapIndex"].mean())

        col1, col2, col3, col4, col5, col6 = st.columns(6)

        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>{total_papers}</h3>
                    <p>Total Papers</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>{total_citations}</h3>
                    <p>Total Citations</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>{total_influential}</h3>
                    <p>Influential Citations</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>{avg_citations:.2f}</h3>
                    <p>Avg. Citations</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col5:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>{open_access_count}</h3>
                    <p>Open Access</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col6:
            st.markdown(
                f"""
                <div class="metric-card">
                    <h3>{avg_gap_index:.2f}</h3>
                    <p>Avg. Gap Index</p>
                    <div class="metric-subtext">Raw avg. score: {avg_gap_score:.3f}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.divider()

        # ====================================================
        # STEP 14: Tabs
        # ====================================================

        tab_dashboard, tab_gap, tab_papers, tab_gpt, tab_data, tab_bib, tab_eval = st.tabs(
            [
                "📊 Dashboard",
                "🎯 Citation-Gap Analysis",
                "📄 Top Papers",
                "🤖 GPT Insights",
                "📁 Data Export",
                "📚 Bibliography",
                "⏱️ Evaluation Metrics"
            ]
        )

        # ====================================================
        # Dashboard Tab
        # ====================================================

        with tab_dashboard:
            st.subheader("📊 Scientometric Dashboard")

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                plot_yearly_publication_trend(df)

            with chart_col2:
                plot_citation_trend(df)

            chart_col3, chart_col4 = st.columns(2)

            with chart_col3:
                plot_publication_type_distribution(df)

            with chart_col4:
                plot_open_access_distribution(df)

            chart_col5, chart_col6 = st.columns(2)

            with chart_col5:
                plot_field_distribution(df)

            with chart_col6:
                plot_top_venues(df, top_n=10)

        # ====================================================
        # Citation-Gap Analysis Tab
        # ====================================================

        with tab_gap:
            st.subheader("🎯 Citation-Gap Analysis")

            st.markdown(
                """
                The **Raw Citation-Gap Score** is designed to highlight papers that are
                semantically relevant, recent, potentially influential, and reference-rich,
                but not yet highly cited. Because the score includes a citation penalty,
                raw values are often conservative.

                The **Citation-Gap Index** converts the raw score into a 0–100 scale for
                easier dashboard interpretation. This index improves readability but does
                not change the ranking logic.
                """
            )

            formula = """
Raw Citation-Gap Score =
0.35 × Semantic Relevance
+ 0.25 × Recency
+ 0.20 × Influential Citation Ratio
+ 0.20 × Reference Richness
− 0.30 × Normalized Citation Count

Citation-Gap Index =
Min-max normalized Raw Citation-Gap Score × 100
"""

            st.code(formula, language="text")

            gap_col1, gap_col2 = st.columns(2)

            with gap_col1:
                plot_citation_gap_scatter(df)

            with gap_col2:
                plot_citation_vs_reference_bubble(df)

            st.markdown("### Top Citation-Gap Papers")

            gap_columns = [
                "title",
                "year",
                "venue",
                "citationCount",
                "influentialCitationCount",
                "referenceCount",
                "semanticRelevance",
                "citationGapScore",
                "citationGapIndex",
                "url"
            ]

            st.dataframe(
                df[gap_columns].head(20),
                use_container_width=True,
                hide_index=True
            )

        # ====================================================
        # Top Papers Tab
        # ====================================================

        with tab_papers:
            st.subheader("📄 Top Ranked Papers")

            selected_top_n = st.slider(
                "Number of Top Paper Cards to Display",
                min_value=5,
                max_value=min(50, len(df)),
                value=min(10, len(df)),
                step=5,
                key="top_paper_cards_slider"
            )

            display_paper_cards(df, top_n=selected_top_n)

        # ====================================================
        # GPT Insights Tab
        # ====================================================

        with tab_gpt:
            st.subheader("🤖 GPT-Based Scholarly Intelligence")

            if not run_gpt:
                st.info("GPT insight generation is disabled in the sidebar.")

            elif not openai_api_key:
                st.warning("Please provide your OpenAI API key in the sidebar to generate GPT insights.")

            else:
                with st.spinner("Generating GPT scholarly insights..."):
                    prompt_generation_start_time = time.perf_counter()

                    prompt = generate_gpt_prompt(
                        df=df,
                        query_text=query,
                        top_n=top_n_for_gpt
                    )

                    prompt_generation_end_time = time.perf_counter()

                    prompt_generation_duration = (
                        prompt_generation_end_time - prompt_generation_start_time
                    )

                    gpt_output, gpt_metrics = call_openai_gpt(
                        api_key=openai_api_key,
                        model=gpt_model,
                        prompt=prompt
                    )

                    gpt_metrics["GPT Prompt Generation Duration"] = format_seconds(
                        prompt_generation_duration
                    )

                clean_report = clean_gpt_report(gpt_output)

                st.markdown("### Generated Scholarly Intelligence Report")

                st.text_area(
                    label="Report Output",
                    value=clean_report,
                    height=700
                )

                st.download_button(
                    label="⬇️ Download GPT Insight Report",
                    data=clean_report,
                    file_name="api_scientogpt_gpt_insight_report.txt",
                    mime="text/plain"
                )

        # ====================================================
        # Data Export Tab
        # ====================================================

        with tab_data:
            st.subheader("📁 Retrieved and Processed Dataset")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download CSV Dataset",
                data=csv_data,
                file_name="api_scientogpt_semantic_scholar_dataset.csv",
                mime="text/csv"
            )

            json_data = df.to_json(orient="records", indent=2).encode("utf-8")

            st.download_button(
                label="⬇️ Download JSON Dataset",
                data=json_data,
                file_name="api_scientogpt_semantic_scholar_dataset.json",
                mime="application/json"
            )

        # ====================================================
        # Bibliography Tab
        # ====================================================

        with tab_bib:
            st.subheader("📚 Numbered Bibliography")

            bibliography = make_numbered_bibliography(df)

            st.text_area(
                "Generated Bibliography",
                value=bibliography,
                height=500
            )

            st.download_button(
                label="⬇️ Download Bibliography",
                data=bibliography,
                file_name="api_scientogpt_numbered_bibliography.txt",
                mime="text/plain"
            )

        # ====================================================
        # Evaluation Metrics Tab
        # ====================================================

        with tab_eval:
            st.subheader("⏱️ Execution and API Evaluation Metrics")

            total_execution_end_time = time.perf_counter()
            total_execution_duration = (
                total_execution_end_time - total_execution_start_time
            )

            dataframe_memory_mb = compute_dataframe_memory_mb(df)

            papers_per_second_total = (
                len(df) / total_execution_duration
                if total_execution_duration > 0 else 0.0
            )

            papers_per_second_citation_gap = (
                len(df) / citation_gap_duration
                if citation_gap_duration > 0 else 0.0
            )

            average_citation_gap_time_per_paper = (
                citation_gap_duration / len(df)
                if len(df) > 0 else 0.0
            )

            total_reference_count = int(df["referenceCount"].sum())
            total_reference_density = (
                total_reference_count / len(df)
                if len(df) > 0 else 0.0
            )

            total_execution_metrics = {
                "Total Execution Duration": format_seconds(total_execution_duration),
                "DataFrame Conversion Duration": format_seconds(dataframe_conversion_duration),
                "Citation-Gap Computation Duration": format_seconds(citation_gap_duration),
                "Average Citation-Gap Time Per Paper": format_seconds(
                    average_citation_gap_time_per_paper
                ),
                "Overall Papers Processed Per Second": f"{papers_per_second_total:.4f}",
                "Citation-Gap Papers Processed Per Second": f"{papers_per_second_citation_gap:.4f}",
                "Final DataFrame Memory Usage": format_mb(dataframe_memory_mb),
                "Final DataFrame Row Count": len(df),
                "Final DataFrame Column Count": len(df.columns),
                "Total Reference Count": total_reference_count,
                "Average References Per Paper": f"{total_reference_density:.4f}",
                "Average Citation Count": f"{avg_citations:.4f}",
                "Average Citation-Gap Score": f"{avg_gap_score:.4f}",
                "Average Citation-Gap Index": f"{avg_gap_index:.4f}"
            }

            all_metrics = {}

            all_metrics.update(total_execution_metrics)
            all_metrics.update(semantic_metrics)
            all_metrics.update(gpt_metrics)

            performance_df = build_performance_dataframe(all_metrics)

            st.markdown("### Summary Metrics")

            eval_col1, eval_col2, eval_col3, eval_col4 = st.columns(4)

            with eval_col1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{total_execution_duration:.3f}s</h3>
                        <p>Total Duration</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with eval_col2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{semantic_metrics.get("Semantic Scholar API Duration", "0.0000 s")}</h3>
                        <p>Semantic Scholar API</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with eval_col3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{gpt_metrics.get("GPT API Duration", "0.0000 s")}</h3>
                        <p>GPT API</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with eval_col4:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{dataframe_memory_mb:.3f} MB</h3>
                        <p>DataFrame Memory</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("### Detailed Performance Table")

            st.dataframe(
                performance_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Download Evaluation Metrics")

            metrics_json = json.dumps(all_metrics, indent=2).encode("utf-8")
            metrics_csv = performance_df.to_csv(index=False).encode("utf-8")

            col_download_1, col_download_2 = st.columns(2)

            with col_download_1:
                st.download_button(
                    label="⬇️ Download Evaluation Metrics JSON",
                    data=metrics_json,
                    file_name="api_scientogpt_evaluation_metrics.json",
                    mime="application/json"
                )

            with col_download_2:
                st.download_button(
                    label="⬇️ Download Evaluation Metrics CSV",
                    data=metrics_csv,
                    file_name="api_scientogpt_evaluation_metrics.csv",
                    mime="text/csv"
                )

    except Exception as error:
        st.error("An error occurred while running API-ScientoGPT.")
        st.exception(error)


# ============================================================
# STEP 15: Footer
# ============================================================

st.markdown(
    """
    <hr style="margin-top: 2rem; margin-bottom: 1rem;">

    <div style="
        text-align: center;
        color: #475569;
        font-size: 0.90rem;
        padding: 1rem 0 1.5rem 0;
    ">
        <strong>Developed by Partha Pratim Ray</strong><br>
        © 2026, Sikkim University, India<br>
        <a href="mailto:ppray@cus.ac.in" style="color: #2563eb; text-decoration: none;">
            ppray@cus.ac.in
        </a>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# END OF FILE
# ============================================================
