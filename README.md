# Transformer-Based Multi-Resume & Multi-Job Semantic Matching System

> Semantic resume matching using `all-MiniLM-L6-v2` transformer embeddings — no classical NLP preprocessing, no keyword matching, pure semantic understanding.

---

## What This Does

Upload multiple resumes as PDFs, define multiple job descriptions, and the system automatically:

- Computes a **cosine similarity matrix** between every resume and every job
- Finds the **best matching job** for each resume
- Ranks resumes per job role
- Shows **top-N job recommendations** per resume
- Analyses **matched and missing skills** per resume-job pair
- Visualises everything in an interactive **Streamlit web UI**


## Architecture

```
PDF Resumes ──► PyPDF2 Text Extraction ──► SentenceTransformer Encoder ──┐
                                                                           ├──► Cosine Similarity Matrix ──► Results
Job Descriptions ──► Text Parser ──────► SentenceTransformer Encoder ──┘
```

### Core Pipeline

```
1. PDF Upload           →  PyPDF2 extracts raw text (no preprocessing)
2. Text Encoding        →  all-MiniLM-L6-v2 generates 384-dim L2-normalised vectors
3. Similarity Matrix    →  sklearn cosine_similarity (N resumes × M jobs)
4. Categorisation       →  argmax per row → best job per resume
5. Rankings             →  sort descending per column → ranked resumes per job
6. Skill Analysis       →  curated keyword list matched against resume text
7. Visualisation        →  Streamlit tabs, heatmap, bar charts, skill pills
```

---

## Why Transformers, Not Regex or Classical NLP

| Approach | "REST endpoints" vs "API development" | Handles synonyms | Ranks results |
|---|---|---|---|
| Regex | ❌ 0% — no exact match | ❌ No | ❌ No |
| TF-IDF / BM25 | ⚠️ Partial | ⚠️ Limited | ✅ Yes |
| **all-MiniLM-L6-v2** | ✅ High similarity | ✅ Yes | ✅ Yes |

Classical NLP (tokenization, stemming, stopwords) destroys contextual information that transformers rely on. This system passes **raw text directly** to the model — no preprocessing of any kind.

---

## Model Details

| Property | Value |
|---|---|
| Model | `all-MiniLM-L6-v2` |
| Architecture | BERT-style encoder, 6 transformer layers |
| Parameters | ~22 million |
| Embedding dimensions | 384 |
| Max input tokens | 256 |
| Normalisation | L2-normalised (enables dot product = cosine similarity) |

### Why `all-MiniLM-L6-v2`

- Runs **fully offline** — no API calls, no internet required after first download
- Best **speed-accuracy tradeoff** for CPU-only deployment

### SOTA Comparison

| Model | STS Score | Params | Offline |
|---|---|---|---|
| **all-MiniLM-L6-v2 (ours)** | 58.8 | 22M | ✅ |
| all-mpnet-base-v2 | 63.3 | 110M | ✅ |
| BGE-large-en-v1.5 | 64.2 | 335M | ✅ |
| text-embedding-3-large (OpenAI) | 64.6 | — | ❌ API only |

---

## Project Structure

```
NLP/
├── app.py              # Streamlit web interface
├── main.py             # CLI entry point
├── embeddings.py       # Transformer embedding generation
├── parser.py           # PDF text extraction + job description parser
├── matcher.py          # Cosine similarity, categorisation, rankings
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed — see .gitignore)
├── .gitignore
├── resumes/            # Sample resume PDFs
│   ├── resume1.pdf
│   └── resume2.pdf
└── jobs/
    └── jobs.txt        # Job descriptions in [Title] format
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/resume-matcher.git
cd resume-matcher

# Install dependencies
pip install -r requirements.txt
```

### Run the Web Interface

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Run the CLI

```bash
python main.py
```

Make sure `./resumes/` contains PDF files and `./jobs/jobs.txt` exists.

---

## Job Description Format

Job descriptions go in `jobs/jobs.txt` using this format:

```
[Data Scientist]
We are looking for a Data Scientist with strong skills in Python, machine learning,
statistical modeling, data analysis, and visualization. Experience with pandas,
NumPy, scikit-learn, TensorFlow, PyTorch, and SQL is required.

[Web Developer]
We are hiring a Web Developer proficient in HTML, CSS, JavaScript, React, Node.js,
and RESTful APIs. Experience building responsive web applications required.
```

Each job starts with its title in `[square brackets]` followed by the description. The web UI also lets you type job descriptions directly in the sidebar.

---

## Requirements

```
sentence-transformers
transformers
scikit-learn
PyPDF2
streamlit
torch
numpy
pandas
matplotlib
seaborn
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## Output Tabs

| Tab | Description |
|---|---|
| **Best Match Summary** | Best job per resume with similarity % + bar charts |
| **Skills Analysis** | Matched ✅ and missing ❌ skills per resume-job pair |
| **Top Recommendations** | Top-N ranked job matches per resume |
| **Job Rankings** | All resumes ranked per job role |
| **Similarity Matrix** | Full cosine similarity heatmap |

---

## Known Limitations

- **Scanned PDFs** — PyPDF2 extracts digital text only. Image-based scanned PDFs return empty text. Future fix: integrate Tesseract OCR.
- **Short job descriptions** — Very brief JDs (under 50 words) produce lower scores due to vector imbalance with longer resumes.
- **No confidence threshold** — System always assigns a best match even for very low scores. Future fix: flag matches below 40% as "no strong match".
- **Skill matching scope** — Keyword skill matching covers common tech skills. Domain-specific skills outside the curated list may not be detected.
- **Max token limit** — MiniLM truncates input at 256 tokens. Very long resumes may have later sections ignored.

---

## Future Improvements

- **Section-aware embeddings** — Embed Skills, Experience, and Education sections separately then weighted-average for better signal
- **Confidence threshold** — Flag weak matches instead of always assigning a job
- **OCR support** — Handle scanned/image-based PDFs with Tesseract
- **Export to CSV/PDF** — Download similarity matrix and results
- **Fine-tuning** — Fine-tune on domain-specific resume-job pairs for higher accuracy

---

## How Cosine Similarity Works

Each text is encoded into a 384-dimensional vector. Cosine similarity measures the angle between two vectors:

```
similarity = > cos(A, B) = (A · B) / (|A| × |B|)
---
Since embeddings are L2-normalised, this simplifies to a dot product:
---
similarity(A, B) = A · B
---

