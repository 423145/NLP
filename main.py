"""
main.py
-------
Entry point for the Transformer-Based Multi Resume and Multi Job
Semantic Matching System.

Orchestrates:
  1. Resume PDF loading and text extraction
  2. Job description loading
  3. Transformer embedding generation (no classical NLP preprocessing)
  4. Cosine similarity matrix computation
  5. Resume categorization, top-N recommendations, and per-job rankings
  6. Full results display

Usage:
    python main.py

Make sure your resumes are in the ./resumes/ directory and
job descriptions are in ./jobs/jobs.txt before running.
"""

import os
import sys
import numpy as np

# ── Local Module Imports ───────────────────────────────────────
from parser import load_all_resumes, load_job_descriptions
from embeddings import (
    load_model,
    generate_resume_embeddings,
    generate_job_embeddings,
    get_embedding_matrix
)
from matcher import (
    compute_similarity_matrix,
    categorize_resumes,
    get_top_job_recommendations,
    rank_resumes_per_job,
    print_full_results
)


# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
RESUMES_DIR = os.path.join(os.path.dirname(__file__), "resumes")
JOBS_FILE   = os.path.join(os.path.dirname(__file__), "jobs", "jobs.txt")
TOP_N_RECOMMENDATIONS = 3


def main():
    print("\n" + "=" * 70)
    print("  Transformer-Based Multi Resume & Multi Job Semantic Matching System")
    print("  Model: all-MiniLM-L6-v2  |  Method: Cosine Similarity")
    print("=" * 70 + "\n")

    # ── Step 1: Load Resumes ───────────────────────────────────
    print("[STEP 1] Loading resumes from PDF files...")
    resumes = load_all_resumes(RESUMES_DIR)

    if not resumes:
        print("[FATAL] No resumes loaded. Please add PDF files to the ./resumes/ directory.")
        sys.exit(1)

    # ── Step 2: Load Job Descriptions ─────────────────────────
    print("\n[STEP 2] Loading job descriptions...")
    job_descriptions = load_job_descriptions(JOBS_FILE)

    if not job_descriptions:
        print("[FATAL] No job descriptions loaded. Please check ./jobs/jobs.txt")
        sys.exit(1)

    # ── Step 3: Load Transformer Model ────────────────────────
    print("\n[STEP 3] Loading transformer model...")
    model = load_model()

    # ── Step 4: Generate Embeddings ───────────────────────────
    print("\n[STEP 4] Generating semantic embeddings...")
    print("  (No classical NLP preprocessing — raw text fed to transformer)\n")

    resume_embeddings = generate_resume_embeddings(model, resumes)
    job_embeddings    = generate_job_embeddings(model, job_descriptions)

    if not resume_embeddings or not job_embeddings:
        print("[FATAL] Embedding generation failed. Check input files.")
        sys.exit(1)

    # ── Step 5: Build Embedding Matrices ──────────────────────
    print("\n[STEP 5] Building embedding matrices...")
    resume_matrix, job_matrix, resume_names, job_titles = get_embedding_matrix(
        resume_embeddings, job_embeddings
    )
    print(f"  Resume matrix shape : {resume_matrix.shape}")
    print(f"  Job matrix shape    : {job_matrix.shape}")

    # ── Step 6: Compute Similarity Matrix ─────────────────────
    print("\n[STEP 6] Computing cosine similarity matrix...")
    similarity_df = compute_similarity_matrix(
        resume_matrix, job_matrix, resume_names, job_titles
    )
    print("[OK]   Similarity matrix computed.")

    # ── Step 7: Categorize, Recommend, Rank ───────────────────
    print("\n[STEP 7] Running categorization, recommendations, and rankings...")

    categorization  = categorize_resumes(similarity_df)
    recommendations = get_top_job_recommendations(similarity_df, top_n=TOP_N_RECOMMENDATIONS)
    rankings        = rank_resumes_per_job(similarity_df)

    # ── Step 8: Display Results ────────────────────────────────
    print("\n[STEP 8] Displaying final results...")
    print_full_results(
        similarity_df, categorization, recommendations, rankings,
        top_n=TOP_N_RECOMMENDATIONS
    )

    print("[DONE] System completed successfully.\n")


if __name__ == "__main__":
    main()
