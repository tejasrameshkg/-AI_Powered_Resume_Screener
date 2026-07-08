# Resume Screener Agent

My agent takes a job description and a set of resumes, then produces a ranked shortlist with scores, matched skills, and short explanations.

## What this agent does
- Accepts a job description
- Accepts multiple resumes (PDF, DOCX, TXT) or a ZIP package of resumes
- Extracts text from resumes
- Computes a relevance score using TF-IDF + cosine similarity
- Adds keyword-based skill, experience, and education signals
- Produces a ranked CSV/JSON output
- Uses an OpenAI model for AI-style explanations when an API key is provided

## Step 1: Create a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate
```

## Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

## Step 3: Configure your API key (optional but recommended)
Create a file named `.env` from `.env.example`:
```bash
copy .env.example .env
```

Then edit `.env` and add your OpenAI key:
```env
OPENAI_API_KEY=your_openai_api_key_here
```

If no API key is set, the app still runs and uses a rule-based explanation fallback.

## Step 4: Run the app
```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually http://localhost:8501.

## Sample inputs
A sample job description and sample resumes are included in the `sample_inputs` folder.

### Sample job description
```text
Senior Data Analyst with Python, SQL, dashboards, and stakeholder communication.
```

### Sample resumes
- `sample_inputs/sample_resume_1.txt`
- `sample_inputs/sample_resume_2.txt`
- `sample_inputs/sample_resume_3.txt`

## Agent-specific deliverables
- Job description input
- Folder of sample resumes
- Ranked output in CSV/JSON
- Short note on the scoring method

## Tradeoffs and limitations
- The current scoring approach is lightweight and explainable, but it is not a full LLM-based recruiter system.
- The model uses keyword overlap and TF-IDF similarity, which is fast and deterministic but may miss deeper semantic matches.
- With an OpenAI key, the app can create richer explanations; without it, it falls back to rule-based reasoning.

## Next improvements
- Add richer resume field extraction (skills, experience, years, education)
- Add a more advanced semantic similarity model
- Add a saved history of past screenings
- Add authentication and multi-user support
