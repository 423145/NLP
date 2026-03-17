"""
matcher.py
----------
Computes cosine similarity between resume and job embeddings,
builds the similarity matrix, categorizes resumes to best-fit jobs,
provides top-N job recommendations per resume, and ranks resumes
per job role.

Relies entirely on transformer embeddings — no classical NLP techniques used.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────────────────────
# Core: Similarity Matrix
# ─────────────────────────────────────────────────────────────

def compute_similarity_matrix(
    resume_matrix: np.ndarray,
    job_matrix: np.ndarray,
    resume_names: List[str],
    job_titles: List[str]
) -> pd.DataFrame:
    """
    Computes the pairwise cosine similarity matrix between
    all resumes and all job descriptions.

    Since embeddings are L2-normalized (done in embeddings.py),
    the dot product equals cosine similarity directly.

    Args:
        resume_matrix (np.ndarray): Shape (num_resumes, embedding_dim).
        job_matrix (np.ndarray): Shape (num_jobs, embedding_dim).
        resume_names (List[str]): Ordered resume filenames.
        job_titles (List[str]): Ordered job titles.

    Returns:
        pd.DataFrame: Similarity matrix with resumes as rows and jobs as columns.
                      Values are floats in [0, 1].
    """
    # Compute cosine similarity: shape (num_resumes, num_jobs)
    similarity_scores = cosine_similarity(resume_matrix, job_matrix)

    # Wrap into a labeled DataFrame for readability
    similarity_df = pd.DataFrame(
        data=similarity_scores,
        index=resume_names,
        columns=job_titles
    )

    return similarity_df


# ─────────────────────────────────────────────────────────────
# Feature 1: Best Match Categorization
# ─────────────────────────────────────────────────────────────

def categorize_resumes(similarity_df: pd.DataFrame) -> Dict[str, Tuple[str, float]]:
    """
    For each resume, identifies the job role with the highest similarity score.

    Args:
        similarity_df (pd.DataFrame): The similarity matrix.

    Returns:
        Dict[str, Tuple[str, float]]:
            Maps each resume filename to its best-match job title and score.
            Example: {"resume1.pdf": ("Data Scientist", 0.91)}
    """
    categorization = {}

    for resume_name in similarity_df.index:
        scores = similarity_df.loc[resume_name]
        best_job = scores.idxmax()
        best_score = scores.max()
        categorization[resume_name] = (best_job, round(float(best_score), 4))

    return categorization


# ─────────────────────────────────────────────────────────────
# Feature 2: Top-N Job Recommendations per Resume
# ─────────────────────────────────────────────────────────────

def get_top_job_recommendations(
    similarity_df: pd.DataFrame,
    top_n: int = 3
) -> Dict[str, List[Tuple[str, float]]]:
    """
    For each resume, returns the top N job roles sorted by similarity score.

    Args:
        similarity_df (pd.DataFrame): The similarity matrix.
        top_n (int): Number of top recommendations to return. Default: 3.

    Returns:
        Dict[str, List[Tuple[str, float]]]:
            Maps each resume to a ranked list of (job_title, score) tuples.
            Example:
            {
                "resume1.pdf": [
                    ("Data Scientist", 0.91),
                    ("NLP Engineer", 0.87),
                    ("ML Engineer", 0.82)
                ]
            }
    """
    recommendations = {}

    for resume_name in similarity_df.index:
        scores = similarity_df.loc[resume_name].sort_values(ascending=False)
        top_matches = [
            (job_title, round(float(score), 4))
            for job_title, score in scores.head(top_n).items()
        ]
        recommendations[resume_name] = top_matches

    return recommendations


# ─────────────────────────────────────────────────────────────
# Feature 3: Resume Ranking per Job Role
# ─────────────────────────────────────────────────────────────

def rank_resumes_per_job(
    similarity_df: pd.DataFrame
) -> Dict[str, List[Tuple[str, float]]]:
    """
    For each job role, ranks all resumes from most to least similar.

    Args:
        similarity_df (pd.DataFrame): The similarity matrix.

    Returns:
        Dict[str, List[Tuple[str, float]]]:
            Maps each job title to a ranked list of (resume_name, score) tuples.
            Example:
            {
                "Data Scientist": [
                    ("resume1.pdf", 0.91),
                    ("resume3.pdf", 0.75),
                    ("resume2.pdf", 0.30)
                ]
            }
    """
    rankings = {}

    for job_title in similarity_df.columns:
        scores = similarity_df[job_title].sort_values(ascending=False)
        ranked = [
            (resume_name, round(float(score), 4))
            for resume_name, score in scores.items()
        ]
        rankings[job_title] = ranked

    return rankings


# ─────────────────────────────────────────────────────────────
# Output Formatting Utilities
# ─────────────────────────────────────────────────────────────

def format_similarity_matrix(similarity_df: pd.DataFrame) -> str:
    """
    Formats the similarity matrix as a readable string with percentage values.

    Args:
        similarity_df (pd.DataFrame): The similarity matrix.

    Returns:
        str: A neatly formatted table string.
    """
    display_df = (similarity_df * 100).round(1).astype(str) + "%"
    return display_df.to_string()


def print_full_results(
    similarity_df: pd.DataFrame,
    categorization: Dict[str, Tuple[str, float]],
    recommendations: Dict[str, List[Tuple[str, float]]],
    rankings: Dict[str, List[Tuple[str, float]]],
    top_n: int = 3
) -> None:
    """
    Prints a comprehensive, human-readable summary of all matching results.

    Args:
        similarity_df (pd.DataFrame): The similarity matrix.
        categorization (Dict): Best job match per resume.
        recommendations (Dict): Top-N job matches per resume.
        rankings (Dict): Resume rankings per job.
        top_n (int): Number of top recommendations displayed.
    """
    separator = "=" * 70

    # ── Similarity Matrix ─────────────────────────────────
    print(f"\n{separator}")
    print("  FULL SIMILARITY MATRIX (Cosine Similarity %)")
    print(separator)
    print(format_similarity_matrix(similarity_df))

    # ── Best Match Categorization ─────────────────────────
    print(f"\n{separator}")
    print("  RESUME CATEGORIZATION — BEST JOB MATCH")
    print(separator)
    for resume, (job, score) in categorization.items():
        print(f"  {resume:<25} ->  {job:<28}  ({score * 100:.1f}%)")

    # ── Top-N Recommendations ─────────────────────────────
    print(f"\n{separator}")
    print(f"  TOP {top_n} JOB RECOMMENDATIONS PER RESUME")
    print(separator)
    for resume, top_matches in recommendations.items():
        print(f"\n  Resume: {resume}")
        for rank, (job, score) in enumerate(top_matches, start=1):
            print(f"    {rank}. {job:<28}  ({score * 100:.1f}%)")

    # ── Resume Rankings per Job ───────────────────────────
    print(f"\n{separator}")
    print("  RESUME RANKINGS PER JOB ROLE")
    print(separator)
    for job_title, ranked_resumes in rankings.items():
        print(f"\n  Job: {job_title}")
        for rank, (resume, score) in enumerate(ranked_resumes, start=1):
            print(f"    {rank}. {resume:<25}  ({score * 100:.1f}%)")

    print(f"\n{separator}\n")
