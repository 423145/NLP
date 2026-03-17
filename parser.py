"""
parser.py
---------
Handles PDF resume text extraction using PyPDF2.
No classical NLP preprocessing is applied here.
Raw text is passed directly to the transformer model.
"""

import os
import PyPDF2
from typing import Dict


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts raw text from a PDF file using PyPDF2.

    Args:
        pdf_path (str): Absolute or relative path to the PDF file.

    Returns:
        str: Extracted raw text from all pages of the PDF.
             Returns an empty string if extraction fails.
    """
    extracted_text = ""

    try:
        with open(pdf_path, "rb") as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)

            # Iterate over all pages and accumulate text
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    extracted_text += page_text + "\n"

    except FileNotFoundError:
        print(f"[ERROR] File not found: {pdf_path}")
    except PyPDF2.errors.PdfReadError:
        print(f"[ERROR] Could not read PDF: {pdf_path}")
    except Exception as e:
        print(f"[ERROR] Unexpected error while reading {pdf_path}: {e}")

    return extracted_text.strip()


def load_all_resumes(resumes_dir: str) -> Dict[str, str]:
    """
    Loads and extracts text from all PDF resumes in a given directory.

    Args:
        resumes_dir (str): Path to the directory containing resume PDF files.

    Returns:
        Dict[str, str]: A dictionary mapping resume filenames to their extracted text.
                        Example: {"resume1.pdf": "John Doe\nPython Developer..."}
    """
    resumes = {}

    if not os.path.exists(resumes_dir):
        print(f"[ERROR] Resumes directory not found: {resumes_dir}")
        return resumes

    pdf_files = [f for f in os.listdir(resumes_dir) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"[WARNING] No PDF files found in: {resumes_dir}")
        return resumes

    print(f"[INFO] Found {len(pdf_files)} resume(s) in '{resumes_dir}'")

    for pdf_file in sorted(pdf_files):
        full_path = os.path.join(resumes_dir, pdf_file)
        print(f"  -> Extracting text from: {pdf_file}")
        text = extract_text_from_pdf(full_path)

        if text:
            resumes[pdf_file] = text
            print(f"     [OK] Extracted {len(text)} characters.")
        else:
            print(f"     [WARNING] No text extracted from {pdf_file}. Skipping.")

    return resumes


def load_job_descriptions(jobs_file: str) -> Dict[str, str]:
    """
    Parses a structured jobs.txt file to extract job titles and their descriptions.

    Expected format in jobs.txt:
        [Job Title]
        Description text here...

        [Another Job Title]
        Another description...

    Args:
        jobs_file (str): Path to the jobs.txt file.

    Returns:
        Dict[str, str]: A dictionary mapping job titles to their descriptions.
                        Example: {"Data Scientist": "We are looking for..."}
    """
    job_descriptions = {}

    if not os.path.exists(jobs_file):
        print(f"[ERROR] Jobs file not found: {jobs_file}")
        return job_descriptions

    current_title = None
    current_description_lines = []

    with open(jobs_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            # Detect a new job title enclosed in square brackets
            if line.startswith("[") and line.endswith("]"):
                # Save the previous job entry if one exists
                if current_title and current_description_lines:
                    job_descriptions[current_title] = " ".join(current_description_lines).strip()

                # Start a new job entry
                current_title = line[1:-1].strip()
                current_description_lines = []

            elif current_title:
                # Accumulate description lines
                if line.strip():
                    current_description_lines.append(line.strip())

    # Save the last job entry
    if current_title and current_description_lines:
        job_descriptions[current_title] = " ".join(current_description_lines).strip()

    print(f"[INFO] Loaded {len(job_descriptions)} job description(s) from '{jobs_file}'")
    for title in job_descriptions:
        print(f"  -> {title}")

    return job_descriptions
