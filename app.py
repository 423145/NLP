"""
app.py
------
Streamlit web interface for the Transformer-Based Multi Resume
and Multi Job Semantic Matching System.

Skills Analysis uses dynamic keyword extraction from job descriptions
(no hardcoded list — works for any domain).

Run with:
    streamlit run app.py
"""

import os
import re
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from parser import extract_text_from_pdf, load_job_descriptions
from embeddings import load_model, generate_resume_embeddings, generate_job_embeddings, get_embedding_matrix
from matcher import (
    compute_similarity_matrix,
    categorize_resumes,
    get_top_job_recommendations,
    rank_resumes_per_job
)


# ──────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Semantic Matcher",
    page_icon="[M]",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────
# Custom CSS Styling
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2rem; font-weight: 700;
        color: #0f172a; margin-bottom: 0.2rem;
    }
    .subtitle { font-size: 1rem; color: #64748b; margin-bottom: 2rem; }

    .badge {
        display: inline-block;
        background: #0f172a; color: #e2e8f0;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem; padding: 4px 10px;
        border-radius: 4px; margin: 2px;
    }
    .badge-ai {
        display: inline-block;
        background: #7c3aed; color: #ede9fe;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem; padding: 4px 10px;
        border-radius: 4px; margin: 2px;
    }

    .match-card {
        background: #f8fafc; border: 1px solid #e2e8f0;
        border-left: 4px solid #0f172a;
        padding: 12px 16px; border-radius: 6px; margin-bottom: 10px;
    }

    .score-high   { color: #16a34a; font-weight: 700; }
    .score-medium { color: #d97706; font-weight: 700; }
    .score-low    { color: #dc2626; font-weight: 700; }

    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 1rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.08em;
        color: #0f172a; border-bottom: 2px solid #0f172a;
        padding-bottom: 6px; margin-bottom: 16px;
    }

    .category-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.06em;
        padding: 4px 0; margin-top: 14px; margin-bottom: 6px;
        border-bottom: 1px dashed #e2e8f0;
    }
    .cat-technical { color: #1d4ed8; }
    .cat-tools     { color: #7c3aed; }
    .cat-soft      { color: #0891b2; }
    .cat-domain    { color: #b45309; }

    .skills-container { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 12px 0; }

    .pill-matched-technical {
        background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 20px;
    }
    .pill-matched-tools {
        background: #ede9fe; color: #5b21b6; border: 1px solid #c4b5fd;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 20px;
    }
    .pill-matched-soft {
        background: #cffafe; color: #155e75; border: 1px solid #67e8f9;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 20px;
    }
    .pill-matched-domain {
        background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 20px;
    }
    .pill-missed {
        background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem; font-weight: 700; padding: 4px 10px; border-radius: 20px;
    }
    .no-skills-note { font-size: 0.82rem; color: #94a3b8; font-style: italic; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading transformer model...")
def get_model():
    return load_model()


def score_class(score: float) -> str:
    if score >= 0.75:   return "score-high"
    elif score >= 0.50: return "score-medium"
    else:               return "score-low"


# ── Filler words to ignore during skill extraction ──────────
# ══════════════════════════════════════════════════════════════
# Level 1 Skill Matching — Curated keyword list
# Reliable, predictable, no noise. Works perfectly for tech jobs.
# ══════════════════════════════════════════════════════════════

SKILL_KEYWORDS = [
    # ── Programming Languages ──────────────────────────────────
    "python", "java", "javascript", "typescript", "c++", "c#", "r",
    "scala", "go", "rust", "kotlin", "swift", "php", "ruby", "matlab",
    "bash", "shell", "perl", "dart",

    # ── Web Frontend ───────────────────────────────────────────
    "html", "css", "react", "angular", "vue", "next.js", "nuxt",
    "svelte", "bootstrap", "tailwind", "jquery", "sass", "webpack",
    "vite", "redux",

    # ── Web Backend ────────────────────────────────────────────
    "node.js", "express", "express.js", "django", "flask", "fastapi",
    "spring", "laravel", "rails", "asp.net", "graphql",
    "rest api", "restful", "restful apis", "websocket",

    # ── Databases ──────────────────────────────────────────────
    "sql", "mysql", "postgresql", "mongodb", "redis", "sqlite",
    "oracle", "cassandra", "elasticsearch", "firebase", "dynamodb",
    "mongoose", "prisma",

    # ── Cloud & DevOps ─────────────────────────────────────────
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
    "terraform", "ansible", "jenkins", "github actions", "ci/cd",
    "heroku", "vercel", "netlify", "nginx", "linux", "unix",
    "ec2", "s3", "lambda", "cloudformation", "mlops",

    # ── ML / AI ────────────────────────────────────────────────
    "machine learning", "deep learning", "nlp",
    "natural language processing", "computer vision",
    "reinforcement learning", "neural network", "transformer",
    "bert", "gpt", "llm", "fine-tuning",
    "scikit-learn", "tensorflow", "keras", "pytorch", "xgboost",
    "lightgbm", "huggingface", "spacy", "nltk", "opencv",
    "sentence-transformers",

    # ── Data Science ───────────────────────────────────────────
    "pandas", "numpy", "matplotlib", "seaborn", "plotly",
    "tableau", "power bi", "excel", "statistical modeling",
    "data analysis", "data visualization", "feature engineering",
    "data pipeline", "etl", "spark", "hadoop", "kafka", "airflow",

    # ── Tools & Platforms ──────────────────────────────────────
    "git", "github", "gitlab", "bitbucket", "jira", "confluence",
    "postman", "vs code", "jupyter", "colab", "linux",
    "wordpress", "shopify", "figma",

    # ── Mobile ─────────────────────────────────────────────────
    "android", "ios", "react native", "flutter", "xamarin",

    # ── Security & Other ───────────────────────────────────────
    "jwt", "oauth", "ssl", "encryption", "cybersecurity",
    "json", "xml", "api", "microservices", "agile", "scrum",
    "object oriented", "oop", "design patterns", "algorithms",
    "data structures",

    # ── Soft Skills ────────────────────────────────────────────
    "communication", "leadership", "teamwork", "problem solving",
    "project management", "critical thinking", "collaboration",
    "time management", "adaptability",
]

# Deduplicate while preserving order
_seen = set()
SKILL_KEYWORDS = [
    s for s in SKILL_KEYWORDS
    if not (s in _seen or _seen.add(s))
]


def analyze_skills(job_text: str, resume_text: str) -> dict:
    """
    Level 1 skill matching — uses curated SKILL_KEYWORDS list.
    Checks which keywords appear in BOTH job description AND resume.

    Returns:
        {
            "matched": {"all": [...]},   skills in both
            "missed":  {"all": [...]},   in job but not resume
            "summary": "X of Y skills matched."
        }
    """
    job_lower    = job_text.lower()
    resume_lower = resume_text.lower()

    # Step 1: find which skills the job description requires
    job_skills = []
    for skill in SKILL_KEYWORDS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, job_lower):
            job_skills.append(skill)

    # Step 2: check which of those appear in the resume
    matched = []
    missed  = []
    for skill in job_skills:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, resume_lower):
            matched.append(skill)
        else:
            missed.append(skill)

    total   = len(matched) + len(missed)
    summary = (
        f"{len(matched)} of {total} required skills found in resume "
        f"({len(missed)} missing)."
        if total > 0 else "No recognised skills found in job description."
    )

    return {
        "matched": {"all": matched},
        "missed":  {"all": missed},
        "summary": summary
    }


CATEGORY_META = {
    "all": ("🔍 Skills", "cat-technical", "pill-matched-technical"),
}


def render_categorized_pills(categories: dict, mode: str) -> str:
    html = ""
    has_any = False
    for cat_key, (cat_label, cat_css, pill_css) in CATEGORY_META.items():
        skills = categories.get(cat_key, [])
        if not skills:
            continue
        has_any = True
        pill_class = pill_css if mode == "matched" else "pill-missed"
        pills_html = "".join(f'<span class="{pill_class}">{s}</span>' for s in sorted(skills))
        html += f'<div class="category-header {cat_css}">{cat_label}</div>'
        html += f'<div class="skills-container">{pills_html}</div>'
    if not has_any:
        html = '<span class="no-skills-note">None detected</span>'
    return html


def count_skills(skill_data: dict) -> int:
    return sum(len(v) for v in skill_data.values())


def plot_heatmap(similarity_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(max(8, len(similarity_df.columns) * 1.8),
                                    max(4, len(similarity_df) * 1.2)))
    display_df = (similarity_df * 100).round(1)
    sns.heatmap(display_df, annot=True, fmt=".1f", cmap="Blues",
                vmin=0, vmax=100, linewidths=0.5, linecolor="#e2e8f0",
                ax=ax, cbar_kws={"label": "Similarity Score (%)"})
    ax.set_title("Resume vs Job Description — Cosine Similarity Matrix (%)",
                 fontsize=13, fontweight="bold", pad=16, fontfamily="monospace")
    ax.set_xlabel("Job Roles", fontsize=11, labelpad=10)
    ax.set_ylabel("Resumes",   fontsize=11, labelpad=10)
    ax.tick_params(axis="x", rotation=30, labelsize=9)
    ax.tick_params(axis="y", rotation=0,  labelsize=9)
    plt.tight_layout()
    return fig


def plot_resume_bar(resume_name: str, scores: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 3))
    colors = ["#0f172a" if v == scores.max() else "#94a3b8" for v in scores.values]
    bars = ax.barh(scores.index, scores.values * 100, color=colors, height=0.55)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Similarity (%)", fontsize=9)
    ax.set_title(f"{resume_name}", fontsize=10, fontweight="bold", fontfamily="monospace")
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1, bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="600")
    plt.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">Input Configuration</div>', unsafe_allow_html=True)
    st.markdown("**Upload Resumes (PDF)**")
    uploaded_files = st.file_uploader(
        label="Upload one or more PDF resumes",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Job Descriptions**")
    st.caption("Format: one job per block, title in [brackets] followed by description.")

    default_jobs = """\
[Data Scientist]
We are looking for a Data Scientist with strong skills in Python, machine learning, statistical modeling, data analysis, and visualization. Experience with pandas, NumPy, scikit-learn, TensorFlow, PyTorch, and SQL is required.

[Web Developer]
We are hiring a Web Developer proficient in HTML, CSS, JavaScript, React, Node.js, and RESTful APIs. Experience building responsive web applications and deploying to cloud platforms.

[NLP Engineer]
Seeking an NLP Engineer with expertise in transformer models, BERT, GPT, text classification, named entity recognition, and HuggingFace Transformers. Experience fine-tuning LLMs required.

[Machine Learning Engineer]
Looking for an ML Engineer with experience in designing and deploying ML pipelines, deep learning frameworks, MLOps tools, and cloud-based deployment on AWS or GCP.

[Cloud Engineer]
Hiring a Cloud Engineer with expertise in AWS, Azure, or GCP, including EC2, S3, Lambda, Kubernetes, Docker, Terraform, and CI/CD pipelines."""

    jobs_text = st.text_area(
        label="Job Descriptions",
        value=default_jobs,
        height=300,
        label_visibility="collapsed"
    )
    st.markdown("---")
    top_n   = st.slider("Top N Recommendations", min_value=1, max_value=5, value=3)
    run_btn = st.button("Run Matching System", use_container_width=True, type="primary")


# ──────────────────────────────────────────────────────────────
# Main Header
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-title">Transformer-Based Resume Matcher</div>
<div class="subtitle">
    Semantic matching using <span class="badge">all-MiniLM-L6-v2</span>
    via <span class="badge">SentenceTransformers</span> — no classical NLP preprocessing.
    Skills analysis uses <span class="badge">dynamic extraction</span> — works for any domain.
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Run Matching
# ──────────────────────────────────────────────────────────────
_has_results = "results" in st.session_state

if run_btn:
    # ── Validation ──────────────────────────────────────────
    if not uploaded_files:
        st.error("Please upload at least one resume PDF.")
        st.stop()
    if not jobs_text.strip():
        st.error("Please provide at least one job description.")
        st.stop()

    # ── Parse Job Descriptions ──────────────────────────────
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as tmp_jobs:
        tmp_jobs.write(jobs_text)
        tmp_jobs_path = tmp_jobs.name

    job_descriptions = load_job_descriptions(tmp_jobs_path)
    os.unlink(tmp_jobs_path)

    if not job_descriptions:
        st.error("Could not parse job descriptions. Use [Job Title] followed by description text.")
        st.stop()

    # ── Extract Resume Texts ────────────────────────────────
    resumes = {}
    with st.spinner("Extracting text from PDFs..."):
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_pdf:
                tmp_pdf.write(uploaded_file.read())
                tmp_pdf_path = tmp_pdf.name
            text = extract_text_from_pdf(tmp_pdf_path)
            os.unlink(tmp_pdf_path)
            if text:
                resumes[uploaded_file.name] = text
            else:
                st.warning(f"No text extracted from {uploaded_file.name}. Skipping.")

    if not resumes:
        st.error("No readable text found in uploaded PDFs.")
        st.stop()

    # ── Embeddings & Similarity ─────────────────────────────
    model = get_model()

    with st.spinner("Generating transformer embeddings..."):
        resume_embeddings = generate_resume_embeddings(model, resumes)
        job_embeddings    = generate_job_embeddings(model, job_descriptions)

    resume_matrix, job_matrix, resume_names, job_titles = get_embedding_matrix(
        resume_embeddings, job_embeddings
    )
    similarity_df   = compute_similarity_matrix(resume_matrix, job_matrix, resume_names, job_titles)
    categorization  = categorize_resumes(similarity_df)
    recommendations = get_top_job_recommendations(similarity_df, top_n=top_n)
    rankings        = rank_resumes_per_job(similarity_df)

    # ── Persist to session_state so selectbox reruns don't reset ──
    st.session_state["results"] = {
        "resumes":          resumes,
        "job_descriptions": job_descriptions,
        "similarity_df":    similarity_df,
        "resume_names":     resume_names,
        "job_titles":       job_titles,
        "categorization":   categorization,
        "recommendations":  recommendations,
        "rankings":         rankings,
    }
    st.session_state["skills_view"] = "both"

if _has_results or run_btn:
    # ── Unpack from session_state ───────────────────────────
    _r              = st.session_state["results"]
    resumes          = _r["resumes"]
    job_descriptions = _r["job_descriptions"]
    similarity_df    = _r["similarity_df"]
    resume_names     = _r["resume_names"]
    job_titles       = _r["job_titles"]
    categorization   = _r["categorization"]
    recommendations  = _r["recommendations"]
    rankings         = _r["rankings"]

    if run_btn:
        st.success(f"Matching complete — {len(resumes)} resume(s) vs {len(job_descriptions)} job(s).")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Best Match Summary",
        "🔍 Skills Analysis",
        "Top Recommendations",
        "Job Rankings",
        "Similarity Matrix"
    ])

    # ════════════════════════════════════════════════════════
    # Tab 1: Best Match Summary
    # ════════════════════════════════════════════════════════
    with tab1:
        st.markdown('<div class="section-header">Resume Categorization — Best Job Match</div>',
                    unsafe_allow_html=True)
        for resume, (job, score) in categorization.items():
            pct = score * 100
            css = score_class(score)
            st.markdown(f"""
            <div class="match-card">
                <b>{resume}</b> &nbsp;&rarr;&nbsp; {job}
                &nbsp;&nbsp;<span class="{css}">{pct:.1f}%</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-header">Per-Resume Score Distribution</div>',
                    unsafe_allow_html=True)
        cols = st.columns(min(len(resumes), 2))
        for i, resume_name in enumerate(resume_names):
            with cols[i % 2]:
                fig = plot_resume_bar(resume_name, similarity_df.loc[resume_name])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    # ════════════════════════════════════════════════════════
    # Tab 2: Skills Analysis
    # ════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="section-header">Skills Analysis</div>',
                    unsafe_allow_html=True)
        st.markdown(
            'Skills matched using a curated <span class="badge">keyword list</span> — '
            'checks which required skills appear in the resume.',
            unsafe_allow_html=True
        )
        st.markdown("---")

        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            selected_resume = st.selectbox(
                "Select Resume", options=resume_names, key="s_resume",
                on_change=lambda: st.session_state.update({"skills_view": "both"})
            )
        with sel_col2:
            selected_job = st.selectbox(
                "Select Job Role", options=job_titles, key="s_job",
                on_change=lambda: st.session_state.update({"skills_view": "both"})
            )

        st.markdown("---")

        pair_score = similarity_df.loc[selected_resume, selected_job]
        pair_css   = score_class(pair_score)
        st.markdown(f"""
        <div class="match-card">
            <b>{selected_resume}</b> &nbsp;&rarr;&nbsp; {selected_job}
            &nbsp;&nbsp;<span class="{pair_css}">{pair_score * 100:.1f}% semantic match</span>
        </div>""", unsafe_allow_html=True)

        skill_data    = analyze_skills(
            job_text    = job_descriptions[selected_job],
            resume_text = resumes[selected_resume]
        )

        matched_data  = skill_data.get("matched", {})
        missed_data   = skill_data.get("missed",  {})
        summary_text  = skill_data.get("summary", "")
        total_matched = count_skills(matched_data)
        total_missed  = count_skills(missed_data)
        total_skills  = total_matched + total_missed
        coverage      = (total_matched / total_skills * 100) if total_skills > 0 else 0

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("✅ Matched Skills", total_matched)
        mc2.metric("❌ Missing Skills", total_missed)
        mc3.metric("📊 Skill Coverage", f"{coverage:.0f}%")

        if summary_text:
            st.info(f"**Skills Summary:** {summary_text}")

        st.markdown("---")

        b_col1, b_col2, b_col3 = st.columns([1, 1, 4])
        if b_col1.button(f"✅ Matched  ({total_matched})", key="btn_m", use_container_width=True):
            st.session_state["skills_view"] = "matched"
        if b_col2.button(f"❌ Missing  ({total_missed})", key="btn_x", use_container_width=True):
            st.session_state["skills_view"] = "missed"

        current_view = st.session_state.get("skills_view", "both")
        st.markdown("")

        if current_view in ("matched", "both"):
            st.markdown(
                '<div class="category-header cat-technical" style="font-size:0.9rem;'
                'border-bottom:2px solid #e2e8f0;padding-bottom:4px;">✅ MATCHED SKILLS</div>',
                unsafe_allow_html=True
            )
            st.markdown(render_categorized_pills(matched_data, "matched"), unsafe_allow_html=True)

        if current_view in ("missed", "both"):
            st.markdown(
                '<div class="category-header" style="color:#dc2626;font-size:0.9rem;'
                'border-bottom:2px solid #e2e8f0;padding-bottom:4px;margin-top:16px;">❌ MISSING SKILLS</div>',
                unsafe_allow_html=True
            )
            st.markdown(render_categorized_pills(missed_data, "missed"), unsafe_allow_html=True)

        st.markdown("---")

        with st.expander(f'📋 All resumes vs "{selected_job}" — quick overview', expanded=False):
            for rname in resume_names:
                r_data    = analyze_skills(job_descriptions[selected_job], resumes[rname])
                r_matched = count_skills(r_data.get("matched", {}))
                r_missed  = count_skills(r_data.get("missed",  {}))
                r_total   = r_matched + r_missed
                r_cov     = (r_matched / r_total * 100) if r_total > 0 else 0
                r_score   = similarity_df.loc[rname, selected_job]
                r_css     = score_class(r_score)
                st.markdown(f"""
                <div class="match-card">
                    <b>{rname}</b>
                    &nbsp;&nbsp;<span class="{r_css}">{r_score * 100:.1f}%</span>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <span style="color:#16a34a;font-weight:600;">✅ {r_matched} matched</span>
                    &nbsp;&nbsp;
                    <span style="color:#dc2626;font-weight:600;">❌ {r_missed} missing</span>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    Coverage: <b>{r_cov:.0f}%</b>
                </div>""", unsafe_allow_html=True)
                st.markdown(render_categorized_pills(r_data.get("matched", {}), "matched"), unsafe_allow_html=True)
                st.markdown(render_categorized_pills(r_data.get("missed",  {}), "missed"),  unsafe_allow_html=True)
                st.markdown("<hr style='border:none;border-top:1px solid #e2e8f0;margin:12px 0'>",
                            unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    # Tab 3: Top Recommendations
    # ════════════════════════════════════════════════════════
    with tab3:
        st.markdown(f'<div class="section-header">Top {top_n} Job Recommendations per Resume</div>',
                    unsafe_allow_html=True)
        for resume, top_matches in recommendations.items():
            with st.expander(f"{resume}", expanded=True):
                for rank, (job, score) in enumerate(top_matches, start=1):
                    pct = score * 100
                    css = score_class(score)
                    st.markdown(f"""
                    <div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
                        <span style="font-family:monospace;font-weight:700;color:#64748b;">#{rank}</span>
                        <span style="flex:1;">{job}</span>
                        <span class="{css}">{pct:.1f}%</span>
                    </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    # Tab 4: Job Rankings
    # ════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<div class="section-header">Resume Rankings per Job Role</div>',
                    unsafe_allow_html=True)
        job_cols = st.columns(min(len(job_titles), 2))
        for idx, (job_title, ranked) in enumerate(rankings.items()):
            with job_cols[idx % 2]:
                st.markdown(f"**{job_title}**")
                for rank, (resume, score) in enumerate(ranked, start=1):
                    pct = score * 100
                    css = score_class(score)
                    st.markdown(f"""
                    <div style="display:flex;gap:10px;margin-bottom:4px;font-size:0.9rem;">
                        <span style="color:#94a3b8;font-family:monospace;">#{rank}</span>
                        <span style="flex:1;">{resume}</span>
                        <span class="{css}">{pct:.1f}%</span>
                    </div>""", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    # Tab 5: Similarity Matrix
    # ════════════════════════════════════════════════════════
    with tab5:
        st.markdown('<div class="section-header">Full Cosine Similarity Matrix</div>',
                    unsafe_allow_html=True)
        pct_df = (similarity_df * 100).round(1)
        st.dataframe(
            pct_df.style.background_gradient(cmap="Blues", vmin=0, vmax=100)
                        .format("{:.1f}%"),
            use_container_width=True
        )
        st.markdown("---")
        st.markdown("**Heatmap Visualization**")
        heatmap_fig = plot_heatmap(similarity_df)
        st.pyplot(heatmap_fig, use_container_width=True)
        plt.close(heatmap_fig)


else:
    st.info("Upload resume PDFs and configure job descriptions in the sidebar, then click **Run Matching System**.")
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**How It Works**")
        st.markdown("""
        1. Upload one or more resume PDFs
        2. Define job descriptions
        3. Transformer embeddings generated
        4. Cosine similarity computed for all pairs
        5. Results, rankings, and visualizations shown
        """)
    with col2:
        st.markdown("**No Classical NLP**")
        st.markdown("""
        - No tokenization
        - No stemming
        - No stopword removal
        - No lemmatization
        - Pure transformer semantic understanding
        """)
    with col3:
        st.markdown("**Output**")
        st.markdown("""
        - Best job match per resume
        - Top N job recommendations
        - Resume ranking per job
        - Full similarity matrix + heatmap
        - ✅ AI-powered matched skills
        - ❌ AI-powered missing skills
        - 🏷️ Skills by category (Technical / Tools / Soft / Domain)
        - 💬 Plain-English gap summary
        """)