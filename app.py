import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

import docx2txt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


class UploadedFileLike:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


def extract_text_from_pdf(pdf_file):
    try:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
            text += "\n"
        return text.strip()
    except Exception:
        return ""


def extract_text_from_docx(docx_file):
    try:
        return docx2txt.process(docx_file).strip()
    except Exception:
        return ""


def extract_text_from_txt(txt_file):
    try:
        with open(txt_file, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read().strip()
    except Exception:
        return ""


def read_resume(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        if suffix == ".pdf":
            return extract_text_from_pdf(tmp_path)
        if suffix == ".docx":
            return extract_text_from_docx(tmp_path)
        if suffix == ".txt":
            return extract_text_from_txt(tmp_path)
        return ""
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def clean_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def extract_keywords(text, top_n=15):
    words = re.findall(r"[a-zA-Z]{2,}", text.lower())
    stop_words = {
        "the", "and", "for", "with", "using", "have", "from", "this", "that", "will", "your",
        "into", "over", "their", "about", "team", "work", "good", "skill", "skills", "experience",
        "years", "year", "candidate", "resume", "job", "description", "developer"
    }
    filtered = [w for w in words if w not in stop_words and len(w) > 2]
    return [w for _, w in sorted(((filtered.count(word), word) for word in set(filtered)), reverse=True)[:top_n]]


def extract_resume_features(resume_text, job_description):
    text = clean_text(resume_text)
    jd_keywords = extract_keywords(job_description)
    matched_skills = [kw for kw in jd_keywords if kw in text.lower()]

    education_patterns = [
        r"\b(bsc|b\.sc|bs|btech|b\.tech|be|b\.e|ba|b\.a|bcom|b\.com|msc|m\.sc|ma|m\.a|mba|phd|masters|master|diploma|associate|degree)\b"
    ]
    education_found = any(re.search(pattern, text.lower()) for pattern in education_patterns)

    experience_matches = re.findall(r"(\d+)\s*(?:\+\s*)?(years?|yrs?|yr)", text.lower())
    experience_years = max([int(m[0]) for m in experience_matches], default=0)

    return {
        "matched_skills": matched_skills,
        "education_found": education_found,
        "experience_years": experience_years,
    }


def compute_similarity(resume_texts, job_description):
    corpus = resume_texts + [job_description]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    job_vec = tfidf_matrix[-1]
    resume_vecs = tfidf_matrix[:-1]
    return cosine_similarity(resume_vecs, job_vec).flatten()


def build_reason(features):
    reason_parts = []
    if features["matched_skills"]:
        reason_parts.append("matched skills: " + ", ".join(features["matched_skills"][:5]))
    else:
        reason_parts.append("few explicit keyword matches with the job description")
    if features["experience_years"]:
        reason_parts.append(f"{features['experience_years']} years of experience")
    if features["education_found"]:
        reason_parts.append("education details found")
    return "; ".join(reason_parts)


def explain_candidate(candidate_name, resume_text, job_description, score, features):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            f"{candidate_name} scored {score:.1f}% because the resume content overlaps with the job description. "
            f"The explanation is based on keyword overlap, experience signals, and education indicators."
        )

    try:
        client = OpenAI(api_key=api_key)
        prompt = (
            "You are an HR screening assistant. Write one concise explanation for why this candidate is a good fit for the job. "
            f"Job description: {job_description}\n"
            f"Resume excerpt: {resume_text[:3000]}\n"
            f"Score: {score:.1f}%\n"
            f"Matched skills: {', '.join(features['matched_skills'][:6]) or 'none'}\n"
            f"Experience years: {features['experience_years']}\n"
            "Return one short paragraph."
        )
        response = client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0.2,
            max_output_tokens=180,
        )
        return response.output_text.strip()
    except Exception:
        return (
            f"{candidate_name} scored {score:.1f}% because the resume content overlaps with the job description. "
            "The explanation uses keyword overlap, experience, and education cues as a fallback."
        )


def make_results(resume_texts, candidate_names, job_description):
    scores = compute_similarity(resume_texts, job_description)
    rows = []

    for idx, (name, text) in enumerate(zip(candidate_names, resume_texts)):
        features = extract_resume_features(text, job_description)
        skill_coverage = len(features["matched_skills"]) / max(1, len(extract_keywords(job_description)))
        experience_bonus = min(0.08, features["experience_years"] / 100) if features["experience_years"] else 0.0
        score = round(min(100.0, max(0.0, (float(scores[idx]) * 0.75 + skill_coverage * 0.25 + experience_bonus) * 100)), 2)
        explanation = explain_candidate(name, text, job_description, score, features)

        rows.append({
            "Candidate Name": name,
            "Match Score (%)": score,
            "Matched Skills": ", ".join(features["matched_skills"][:8]) or "None",
            "Experience (years)": features["experience_years"],
            "Education Found": "Yes" if features["education_found"] else "No",
            "Reason": build_reason(features),
            "AI Explanation": explanation,
        })

    return pd.DataFrame(rows).sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)


def load_resumes_from_zip(uploaded_zip):
    resumes = []
    names = []
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(uploaded_zip) as zf:
            zf.extractall(temp_dir)
            for root, _, files in os.walk(temp_dir):
                for file_name in files:
                    if file_name.lower().endswith((".pdf", ".docx", ".txt")):
                        file_path = os.path.join(root, file_name)
                        with open(file_path, "rb") as fh:
                            data = fh.read()
                        uploaded = UploadedFileLike(file_name, data)
                        resumes.append(read_resume(uploaded))
                        names.append(file_name)
    return resumes, names


st.set_page_config(page_title="Resume Screener Agent", layout="wide")
st.title("Resume Screener Agent")
st.write("This app takes a job description and a batch of resumes, ranks them, and produces a shortlist with explanations.")

st.sidebar.header("Job Description")
jd_text = st.sidebar.text_area("Paste or edit the job description")

st.sidebar.header("Upload Resumes")
resume_files = st.sidebar.file_uploader("Upload PDF / DOCX / TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True)
resume_zip = st.sidebar.file_uploader("Or upload a ZIP folder of resumes", type=["zip"])

st.sidebar.markdown("---")
st.sidebar.caption("Optional: set OPENAI_API_KEY in your environment for AI-generated explanations.")

if st.sidebar.button("Run Screening"):
    if not jd_text:
        st.warning("Please provide a job description.")
    elif not resume_files and not resume_zip:
        st.warning("Please upload at least one resume or a ZIP file.")
    else:
        with st.spinner("Screening resumes..."):
            resume_texts = []
            candidate_names = []

            for file in resume_files or []:
                text = read_resume(file)
                resume_texts.append(text or "")
                candidate_names.append(file.name)

            if resume_zip:
                zip_texts, zip_names = load_resumes_from_zip(resume_zip)
                resume_texts.extend(zip_texts)
                candidate_names.extend(zip_names)

            results_df = make_results(resume_texts, candidate_names, jd_text)

        st.success("Screening complete")
        st.dataframe(results_df, use_container_width=True)

        st.download_button("Download CSV", data=results_df.to_csv(index=False), file_name="resume_shortlist.csv", mime="text/csv")
        st.download_button("Download JSON", data=json.dumps(results_df.to_dict(orient="records"), indent=2), file_name="resume_shortlist.json", mime="application/json")

        with st.expander("How the scoring works"):
            st.markdown("- TF-IDF similarity compares each resume to the job description.\n- Skill overlap boosts candidates with matching keywords.\n- Experience and education signals add a small bonus.\n- AI explanations are used when an OpenAI API key is provided.")

st.markdown("---")
st.markdown("### Sample inputs")
st.code("""Job description: Senior Data Analyst with Python, SQL, dashboards, and stakeholder communication.

Resume sample: 5 years of analytics experience, Python, SQL, Power BI, and cross-team communication.""")
