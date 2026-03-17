"""
embeddings.py
-------------
Generates semantic embeddings for resume texts and job descriptions
using the SentenceTransformer model 'all-MiniLM-L6-v2'.

NO classical NLP preprocessing (tokenization, stemming, stopword removal,
or lemmatization) is applied. Raw text is passed directly to the model.
"""

import numpy as np
from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer


# ─────────────────────────────────────────────
# Model Configuration
# ─────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"


def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Loads the SentenceTransformer model.

    Args:
        model_name (str): HuggingFace model identifier.
                          Default: 'all-MiniLM-L6-v2'

    Returns:
        SentenceTransformer: The loaded embedding model.
    """
    print(f"[INFO] Loading SentenceTransformer model: '{model_name}'")
    model = SentenceTransformer(model_name)
    print(f"[OK]   Model loaded successfully.")
    return model


def generate_resume_embeddings(
    model: SentenceTransformer,
    resumes: Dict[str, str]
) -> Dict[str, np.ndarray]:
    """
    Generates semantic embeddings for each resume's raw text.

    The transformer model handles all internal text understanding —
    no external preprocessing is required or applied.

    Args:
        model (SentenceTransformer): The loaded embedding model.
        resumes (Dict[str, str]): Dictionary of {filename: raw_text}.

    Returns:
        Dict[str, np.ndarray]: Dictionary of {filename: embedding_vector}.
                               Each embedding is a 1D NumPy array of shape (384,)
                               for the all-MiniLM-L6-v2 model.
    """
    resume_embeddings = {}

    print("\n[INFO] Generating embeddings for resumes...")

    for resume_name, resume_text in resumes.items():
        if not resume_text.strip():
            print(f"  [WARNING] Empty text for {resume_name}. Skipping.")
            continue

        # Encode raw text — no preprocessing, transformer handles semantics
        embedding = model.encode(
            resume_text,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True   # L2-normalize for cosine similarity
        )

        resume_embeddings[resume_name] = embedding
        print(f"  -> {resume_name}: embedding shape {embedding.shape}")

    print(f"[OK]   Generated embeddings for {len(resume_embeddings)} resume(s).")
    return resume_embeddings


def generate_job_embeddings(
    model: SentenceTransformer,
    job_descriptions: Dict[str, str]
) -> Dict[str, np.ndarray]:
    """
    Generates semantic embeddings for each job description.

    Args:
        model (SentenceTransformer): The loaded embedding model.
        job_descriptions (Dict[str, str]): Dictionary of {job_title: description_text}.

    Returns:
        Dict[str, np.ndarray]: Dictionary of {job_title: embedding_vector}.
    """
    job_embeddings = {}

    print("\n[INFO] Generating embeddings for job descriptions...")

    for job_title, job_text in job_descriptions.items():
        if not job_text.strip():
            print(f"  [WARNING] Empty description for '{job_title}'. Skipping.")
            continue

        embedding = model.encode(
            job_text,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True
        )

        job_embeddings[job_title] = embedding
        print(f"  -> {job_title}: embedding shape {embedding.shape}")

    print(f"[OK]   Generated embeddings for {len(job_embeddings)} job(s).")
    return job_embeddings


def get_embedding_matrix(
    resume_embeddings: Dict[str, np.ndarray],
    job_embeddings: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Stacks individual embeddings into matrices for vectorized similarity computation.

    Args:
        resume_embeddings (Dict[str, np.ndarray]): Resume name -> embedding.
        job_embeddings (Dict[str, np.ndarray]): Job title -> embedding.

    Returns:
        Tuple containing:
            - resume_matrix (np.ndarray): Shape (num_resumes, embedding_dim)
            - job_matrix (np.ndarray): Shape (num_jobs, embedding_dim)
            - resume_names (List[str]): Ordered list of resume filenames.
            - job_titles (List[str]): Ordered list of job titles.
    """
    resume_names = list(resume_embeddings.keys())
    job_titles = list(job_embeddings.keys())

    resume_matrix = np.vstack([resume_embeddings[name] for name in resume_names])
    job_matrix = np.vstack([job_embeddings[title] for title in job_titles])

    return resume_matrix, job_matrix, resume_names, job_titles
