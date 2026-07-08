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


def run_app():
    st.set_page_config(page_title="Resume Screener Agent", layout="wide")

    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #f5f7fb 0%, #e8eef7 45%, #dfe9f5 100%);
        }
        [data-testid="stSidebar"] {
            background: rgba(7, 16, 30, 0.94);
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        .hero {
            background: linear-gradient(135deg, rgba(37,99,235,0.16), rgba(14,165,233,0.14));
            border: 1px solid rgba(15,23,42,0.08);
            border-radius: 22px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 35px rgba(0,0,0,0.18);
        }
        .hero h1 {
            color: #0f172a;
            margin-bottom: 0.25rem;
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }
        .hero p {
            color: #0f172a;
            font-weight: 600;
            margin-bottom: 0.4rem;
        }
        .pill {
            display: inline-block;
            padding: 0.32rem 0.7rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.14);
            color: white;
            font-size: 0.8rem;
            margin-right: 0.4rem;
            margin-top: 0.3rem;
        }
        .panel {
            background: rgba(255,255,255,0.92);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            box-shadow: 0 8px 24px rgba(0,0,0,0.08);
            margin-bottom: 0.9rem;
        }
        .panel h3 { margin-top: 0; color: #0f172a; }
        .panel p { color: #334155; }
        textarea, input, [data-testid="stTextInput"] > div > input, [data-testid="stTextArea"] textarea {
            color: #0f172a !important;
            background-color: #f8fafc !important;
            border: 1px solid #94a3b8 !important;
        }
        div[data-testid="stButton"] > button {
            background: linear-gradient(90deg, #2563eb, #0ea5e9);
            color: white;
            border: none;
            border-radius: 999px;
            padding: 0.45rem 1rem;
        }
        div[data-testid="stDownloadButton"] > button {
            background: #111827;
            color: white;
            border-radius: 999px;
            border: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h1>Resume Screener Agent</h1>
            <p>Paste a job description, upload resumes, and get a ranked shortlist instantly.</p>
            <span class="pill">TF-IDF ranking</span>
            <span class="pill">Skill matching</span>
            <span class="pill">CSV / JSON export</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.35, 0.85])
    with col1:
        st.markdown(
            """
            <div class="panel">
                <h3>What this agent does</h3>
                <p>It reads your job description, evaluates uploaded resumes, and produces a ranked shortlist with match scores, skill overlap, and short reasoning.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="panel">
                <h3>Suggested workflow</h3>
                <p>1. Paste a job description<br>2. Upload one or more resumes<br>3. Run the screening and review the ranked results</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.sidebar.markdown(
        """
        <div class="panel" style="padding:0.75rem 0.9rem; margin-bottom:0.8rem;">
            <h3 style="margin-bottom:0.2rem;">Screening Workspace</h3>
            <p style="margin:0;">Use the controls below to build your shortlist.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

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

            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.success("Screening complete")
            summary_col1, summary_col2, summary_col3 = st.columns(3)
            with summary_col1:
                st.metric("Candidates Reviewed", len(results_df))
            with summary_col2:
                st.metric("Top Match", f"{results_df['Match Score (%)'].max():.1f}%")
            with summary_col3:
                st.metric("Avg. Score", f"{results_df['Match Score (%)'].mean():.1f}%")

            if len(results_df) > 1:
                chart_df = results_df[['Candidate Name', 'Match Score (%)']].copy()
                chart_df = chart_df.sort_values('Match Score (%)', ascending=False)
                st.bar_chart(chart_df.set_index('Candidate Name'))
            st.dataframe(results_df, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                st.download_button("Download CSV", data=results_df.to_csv(index=False), file_name="resume_shortlist.csv", mime="text/csv")
            with c2:
                st.download_button("Download JSON", data=json.dumps(results_df.to_dict(orient="records"), indent=2), file_name="resume_shortlist.json", mime="application/json")

            with st.expander("How the scoring works"):
                st.markdown("- TF-IDF similarity compares each resume to the job description.\n- Skill overlap boosts candidates with matching keywords.\n- Experience and education signals add a small bonus.\n- AI explanations are used when an OpenAI API key is provided.")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        """
        <div class="panel">
            <h3>Sample inputs</h3>
            <pre>Job description: Senior Data Analyst with Python, SQL, dashboards, and stakeholder communication.

Resume sample: 5 years of analytics experience, Python, SQL, Power BI, and cross-team communication.</pre>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    run_app()
