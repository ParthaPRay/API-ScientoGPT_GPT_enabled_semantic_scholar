
# API-ScientoGPT

**API-ScientoGPT** is a Streamlit-based scholarly intelligence dashboard that integrates the **Semantic Scholar Academic Graph API** with **ChatGPT/OpenAI models** to support research-front detection, scientometric analysis, citation-gap discovery, and automated scholarly report generation.

The system is designed for researchers, PhD scholars, faculty members, bibliometric analysts, and research organizations that need a lightweight yet powerful tool for exploring scholarly literature, identifying under-cited but relevant papers, and generating structured academic insights.

---

## Overview

API-ScientoGPT retrieves scholarly metadata from Semantic Scholar and applies quantitative analysis to evaluate publication trends, citation patterns, influential citation counts, open-access availability, publication types, fields of study, and venue distributions.

It further computes a **Citation-Gap Score** and a normalized **Citation-Gap Index** to identify papers that may be semantically relevant, recent, methodologically promising, or under-recognized in the citation ecosystem.

Optionally, the system uses an OpenAI GPT model to generate a structured scholarly intelligence report with numbered in-text citations and a bibliography.

---

## Key Features

- Semantic Scholar Academic Graph API integration
- User-provided Semantic Scholar API key
- User-provided OpenAI API key
- Topic-based scholarly paper retrieval
- Publication trend visualization
- Citation and influential citation analysis
- Publication type distribution
- Field-of-study distribution
- Open-access availability analysis
- Top venue analysis
- TF-IDF based semantic relevance computation
- Citation-Gap Score calculation
- Citation-Gap Index normalization
- Under-cited paper discovery
- GPT-generated scholarly intelligence report
- GPT-generated research gaps and future research questions
- Numbered bibliography generation
- CSV and JSON export
- Execution and API-performance evaluation metrics

---

## Citation-Gap Score

The system computes a conservative **Raw Citation-Gap Score** using the following weighted formulation:

```text
Raw Citation-Gap Score =
0.35 × Semantic Relevance
+ 0.25 × Recency
+ 0.20 × Influential Citation Ratio
+ 0.20 × Reference Richness
− 0.30 × Normalized Citation Count
````

The **Citation-Gap Index** converts this raw score into a normalized 0–100 scale:

```text
Citation-Gap Index =
Min-max normalized Raw Citation-Gap Score × 100
```

The index improves interpretability but does not prove scholarly importance. It should be interpreted as a screening indicator for papers that may deserve closer review.

---

## System Workflow

```text
User Query
   |
   v
Semantic Scholar API Search
   |
   v
Paper Metadata Retrieval
   |
   v
Data Cleaning and DataFrame Construction
   |
   v
TF-IDF Semantic Relevance Calculation
   |
   v
Citation-Gap Score and Citation-Gap Index Computation
   |
   v
Scientometric Dashboard Visualization
   |
   v
Optional GPT-Based Scholarly Intelligence Report
   |
   v
CSV, JSON, Bibliography, and Evaluation Metrics Export
```

---

## Dashboard Modules

The Streamlit application contains the following major tabs:

### 1. Dashboard

Displays visual scientometric summaries including:

* Year-wise publication trend
* Citation trend
* Influential citation trend
* Publication type distribution
* Open-access availability
* Field-of-study distribution
* Top publication venues

### 2. Citation-Gap Analysis

Displays:

* Citation-Gap Index vs Citation Count scatter plot
* Citation Count vs Reference Count bubble plot
* Top citation-gap papers
* Raw Citation-Gap Score
* Citation-Gap Index
* Semantic relevance values

### 3. Top Papers

Displays ranked paper cards containing:

* Title
* Authors
* Year
* Venue
* Citation count
* Influential citation count
* Semantic relevance
* Raw citation-gap score
* Citation-gap index
* TLDR
* Abstract
* URL

### 4. GPT Insights

Generates a structured scholarly report using the selected OpenAI model.

The generated report may include:

* Abstract
* Introduction
* Main research fronts
* Emerging themes
* Under-cited but potentially important papers
* Citation-gap interpretation
* Methodological trends
* Research gaps
* Future research questions
* Possible review article title
* Conclusion
* Numbered references

### 5. Data Export

Allows export of the retrieved and processed dataset as:

* CSV
* JSON

### 6. Bibliography

Generates a numbered bibliography from retrieved paper metadata.

### 7. Evaluation Metrics

Reports system-level performance metrics such as:

* Total execution duration
* Semantic Scholar API execution duration
* Semantic Scholar network latency
* Semantic Scholar JSON parsing duration
* Semantic Scholar response size
* DataFrame conversion duration
* Citation-gap computation duration
* Average citation-gap time per paper
* Overall papers processed per second
* GPT API execution duration
* GPT prompt character count
* GPT output character count
* Final DataFrame memory usage

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/api-scientogpt.git
cd api-scientogpt
```

### 2. Create a Virtual Environment

For Linux or macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

For Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Required Packages

```bash
pip install streamlit pandas numpy requests plotly openai scikit-learn
```

---

## Running the Application

```bash
streamlit run api_scientogpt_app.py
```

After running the command, Streamlit will open the application in your browser.

---

## API Keys

The application requires API keys during execution.

### Semantic Scholar API Key

Used for retrieving scholarly metadata from the Semantic Scholar Academic Graph API.

You can request or manage a Semantic Scholar API key from Semantic Scholar.

### OpenAI API Key

Used only when GPT-based scholarly insight generation is enabled.

The OpenAI API key is entered through the sidebar at runtime.

The keys are not hard-coded in the source code.

---

## Example Search Queries

You may try topics such as:

```text
large language models edge devices
```

```text
edge intelligence IoT
```

```text
TinyML generative AI
```

```text
large language model quantization
```

```text
federated learning edge computing
```

```text
AI for resource constrained devices
```

---

## Recommended Configuration

A useful starting configuration is:

```text
Research Topic: large language models edge devices
Publication Year Range: 2019-2026
Fields of Study: Computer Science, Engineering
Publication Types: JournalArticle, Conference
Number of Papers: 50
Generate GPT Scholarly Insights: Enabled
Top Papers Sent to GPT: 10
```

---

## Main Python Libraries Used

* Streamlit
* pandas
* NumPy
* requests
* Plotly Express
* Plotly Graph Objects
* scikit-learn
* OpenAI Python SDK

---

## Output Files

The system can generate and download:

```text
api_scientogpt_semantic_scholar_dataset.csv
```

```text
api_scientogpt_semantic_scholar_dataset.json
```

```text
api_scientogpt_gpt_insight_report.txt
```

```text
api_scientogpt_numbered_bibliography.txt
```

```text
api_scientogpt_evaluation_metrics.csv
```

```text
api_scientogpt_evaluation_metrics.json
```

---

## Example Use Cases

API-ScientoGPT can be used for:

* Literature review preparation
* Research-front detection
* Citation-gap analysis
* Bibliometric and scientometric exploration
* PhD thesis background study
* Systematic review planning
* Identifying under-cited but relevant papers
* Preparing research proposal background sections
* Generating scholarly intelligence reports
* Exploring emerging topics in AI, IoT, edge computing, and related fields

---

## Methodological Notes

The Citation-Gap Score is an indicative metric. It should not be treated as a definitive measure of scholarly importance.

Citation counts are time-dependent and field-dependent. Recent papers may naturally have fewer citations. Similarly, papers from different fields may show different citation patterns.

The semantic relevance score is computed using a lightweight TF-IDF representation. It does not replace full-text semantic analysis or expert review.

GPT-generated reports are intended to assist scholarly interpretation. They should be reviewed, verified, and edited by the researcher before academic use.

---

## Limitations

* Semantic Scholar metadata may be incomplete for some papers.
* Abstracts, TLDRs, publication types, and fields of study may not be available for all retrieved records.
* Citation counts may change over time.
* API limits may affect retrieval depending on the Semantic Scholar API policy.
* GPT-generated insights depend on the quality of retrieved metadata.
* TF-IDF semantic relevance is lightweight and may not capture deeper conceptual relationships.
* The Citation-Gap Index is a ranking-support measure, not a proof of research significance.

---

## Suggested Repository Structure

```text
api-scientogpt/
│
├── api_scientogpt_app.py
├── README.md
├── requirements.txt
├── outputs/
│   ├── sample_dataset.csv
│   ├── sample_report.txt
│   └── sample_metrics.json
├── screenshots/
│   ├── dashboard.png
│   ├── citation_gap.png
│   └── gpt_report.png
└── LICENSE
```

---

## requirements.txt

A minimal `requirements.txt` file may contain:

```text
streamlit
pandas
numpy
requests
plotly
openai
scikit-learn
```

---

## Academic Relevance

API-ScientoGPT is particularly useful for research areas where emerging literature grows rapidly and where citation counts alone may fail to highlight recent but promising contributions.

Potential domains include:

* Artificial Intelligence
* Large Language Models
* Edge Computing
* Internet of Things
* TinyML
* Generative AI
* Digital Libraries
* Scholarly Communication
* Research Evaluation
* Bibliometrics and Scientometrics

---

## Author

**Partha Pratim Ray**
Department of Computer Applications
Sikkim University, India

Email: [ppray@cus.ac.in](mailto:ppray@cus.ac.in)

---

## Citation

If you use this software in academic work, please cite it as:

```text
Ray, P. P. API-ScientoGPT: A Semantic Scholar and ChatGPT Based Research Front and Citation-Gap Discovery System. GitHub Repository, 2026.
```

---

## License

This project may be released under an open-source license such as the MIT License.

Before public release, add a `LICENSE` file to the repository.

---

## Disclaimer

This tool is intended for scholarly exploration and research assistance. It does not replace expert review, systematic review methodology, bibliometric validation, or manual verification of sources. All GPT-generated content should be checked carefully before use in academic publications, theses, or formal reports.

```
```
