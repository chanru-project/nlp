"""
📄 Resume ↔ Job Description Match Scorer
------------------------------------------
Run with:  streamlit run app.py

Upload a resume (PDF/DOCX) and a job description (paste text or upload a file),
and get a match score + matched/missing skills.
"""

import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume ↔ JD Match Scorer", page_icon="📄", layout="wide")

# --------------------------------------------------------------------------------------
# STYLE
# --------------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root { --ink: #1B1F3B; --accent: #4C5FD5; --bg-1: #F5F6FF; --bg-2: #ECEEFC; }
    .stApp { background: linear-gradient(160deg, var(--bg-1) 0%, var(--bg-2) 100%); }
    [data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] span,
    [data-testid="stAppViewContainer"] li, [data-testid="stAppViewContainer"] label,
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"],
    [data-testid="stWidgetLabel"] p { color: var(--ink) !important; }
    h1, h2, h3, h4 { color: var(--ink) !important; }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #DADDF5; border-radius: 14px;
        padding: 14px 18px; border-top: 4px solid var(--accent);
        box-shadow: 0 4px 14px rgba(27,31,59,0.06);
    }
    div[data-testid="stAlert"] p, div[data-testid="stAlert"] span, div[data-testid="stAlert"] div { color: var(--ink) !important; }
    .stButton>button {
        background: var(--accent); color: #FFFFFF !important; border-radius: 10px;
        border: none; padding: 0.55em 1.3em; font-weight: 600;
    }
    .stButton>button p { color: #FFFFFF !important; }
    div[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 2px dashed var(--accent); border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📄 Resume ↔ Job Description Match Scorer")
st.caption(
    "Upload a resume and a job description to get a match score, matched skills, and what's missing — "
    "similar to how ATS / recruiter screening tools score candidates."
)

# --------------------------------------------------------------------------------------
# TEXT EXTRACTION
# --------------------------------------------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    import pdfplumber
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    import docx
    doc = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif name.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif name.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")


# --------------------------------------------------------------------------------------
# PREPROCESSING (no heavy NLTK download needed — small built-in stopword list)
# --------------------------------------------------------------------------------------
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been before
being below between both but by can't cannot could couldn't did didn't do does doesn't doing
don't down during each few for from further had hadn't has hasn't have haven't having he he'd
he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into
is isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only
or other ought our ours ourselves out over own same shan't she she'd she'll she's should
shouldn't so some such than that that's the their theirs them themselves then there there's
these they they'd they'll they're they've this those through to too under until up very was
wasn't we we'd we'll we're we've were weren't what what's when when's where where's which while
who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)  # keep + and # for C++, C#, .NET-style tokens
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_no_stopwords(text: str):
    tokens = clean_text(text).split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------------------
# SKILLS DATABASE (extend as needed)
# --------------------------------------------------------------------------------------
DEFAULT_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "sql", "nosql", "r",
    "react", "react.js", "node.js", "node", "express", "express.js", "django", "flask",
    "html", "css", "bootstrap", "tailwind", "next.js", "vue", "angular",
    "mongodb", "postgresql", "mysql", "redis", "firebase", "sqlite",
    "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "jenkins", "terraform",
    "git", "github", "gitlab", "linux", "bash",
    "machine learning", "deep learning", "nlp", "computer vision", "tensorflow", "pytorch",
    "keras", "scikit-learn", "pandas", "numpy", "data analysis", "data visualization",
    "power bi", "tableau", "excel",
    "rest api", "graphql", "microservices", "agile", "scrum", "jira",
    "communication", "leadership", "teamwork", "problem solving", "project management",
    "testing", "unit testing", "automation testing", "selenium", "manual testing",
    "android", "ios", "flutter", "kotlin", "swift",
    "spring boot", "spring", "hibernate", "django rest framework",
]


def extract_skills_from_text(text: str, skills_list) -> set:
    text_l = f" {clean_text(text)} "
    found = set()
    for skill in skills_list:
        skill_clean = clean_text(skill)
        if f" {skill_clean} " in text_l:
            found.add(skill)
    return found


# --------------------------------------------------------------------------------------
# SCORING
# --------------------------------------------------------------------------------------
def tfidf_similarity(resume_text: str, jd_text: str) -> float:
    resume_tokens = " ".join(tokenize_no_stopwords(resume_text))
    jd_tokens = " ".join(tokenize_no_stopwords(jd_text))
    if not resume_tokens or not jd_tokens:
        return 0.0
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([resume_tokens, jd_tokens])
    sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return float(sim)


def compute_match(resume_text: str, jd_text: str, skills_list, semantic_weight: float, skill_weight: float):
    semantic_score = tfidf_similarity(resume_text, jd_text)  # 0-1

    jd_skills = extract_skills_from_text(jd_text, skills_list)
    resume_skills = extract_skills_from_text(resume_text, skills_list)
    matched_skills = sorted(jd_skills & resume_skills)
    missing_skills = sorted(jd_skills - resume_skills)
    skill_score = (len(matched_skills) / len(jd_skills)) if jd_skills else 0.5  # neutral if JD lists no known skills

    total_weight = semantic_weight + skill_weight
    final_score = (semantic_score * semantic_weight + skill_score * skill_weight) / total_weight

    return {
        "final_score": final_score * 100,
        "semantic_score": semantic_score * 100,
        "skill_score": skill_score * 100,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "jd_skills": sorted(jd_skills),
    }


def gauge_chart(score: float):
    color = "#3BA55D" if score >= 70 else "#F3A712" if score >= 40 else "#E4572E"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 40], "color": "#FBE4E0"},
                {"range": [40, 70], "color": "#FDF2D6"},
                {"range": [70, 100], "color": "#E1F3E6"},
            ],
        },
        title={"text": "Overall Match Score"},
    ))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# --------------------------------------------------------------------------------------
# SIDEBAR: weighting + custom skills
# --------------------------------------------------------------------------------------
st.sidebar.header("⚙️ Scoring Settings")
semantic_weight = st.sidebar.slider("Weight: overall text similarity", 0.0, 1.0, 0.4, step=0.05)
skill_weight = st.sidebar.slider("Weight: skill/keyword overlap", 0.0, 1.0, 0.6, step=0.05)
custom_skills_input = st.sidebar.text_area(
    "Add extra skills to check for (comma-separated)",
    placeholder="e.g. salesforce, sap, figma"
)
custom_skills = [s.strip() for s in custom_skills_input.split(",") if s.strip()]
skills_list = DEFAULT_SKILLS + custom_skills

# --------------------------------------------------------------------------------------
# MAIN: uploads
# --------------------------------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 1. Upload your resume")
    resume_file = st.file_uploader("Resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"])
    resume_text = ""
    if resume_file is not None:
        try:
            resume_text = extract_text(resume_file)
            with st.expander("Preview extracted resume text"):
                st.text(resume_text[:3000] + ("..." if len(resume_text) > 3000 else ""))
        except Exception as e:
            st.error(f"Couldn't read this file: {e}")

with col2:
    st.markdown("### 2. Job description")
    jd_input_mode = st.radio("Provide the JD as:", ["Paste text", "Upload file"], horizontal=True)
    jd_text = ""
    if jd_input_mode == "Paste text":
        jd_text = st.text_area("Paste the job description here", height=220,
                                placeholder="Paste the full job description...")
    else:
        jd_file = st.file_uploader("Job description file (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"], key="jd")
        if jd_file is not None:
            try:
                jd_text = extract_text(jd_file)
                with st.expander("Preview extracted JD text"):
                    st.text(jd_text[:3000] + ("..." if len(jd_text) > 3000 else ""))
            except Exception as e:
                st.error(f"Couldn't read this file: {e}")

st.markdown("---")

if st.button("🔍 Analyze Match", use_container_width=True):
    if not resume_text.strip():
        st.warning("Please upload a resume first.")
    elif not jd_text.strip():
        st.warning("Please provide a job description first.")
    else:
        result = compute_match(resume_text, jd_text, skills_list, semantic_weight, skill_weight)

        colA, colB = st.columns([1, 1.2])
        with colA:
            st.plotly_chart(gauge_chart(result["final_score"]), use_container_width=True)
        with colB:
            m1, m2 = st.columns(2)
            m1.metric("Text similarity score", f"{result['semantic_score']:.1f}%")
            m2.metric("Skill overlap score", f"{result['skill_score']:.1f}%")

            score = result["final_score"]
            if score >= 70:
                st.success(f"✅ Strong match ({score:.1f}%) — this resume aligns well with the job description.")
            elif score >= 40:
                st.warning(f"⚠️ Moderate match ({score:.1f}%) — some relevant overlap, but room to improve.")
            else:
                st.error(f"❌ Weak match ({score:.1f}%) — the resume and JD don't overlap much yet.")

        st.markdown("### Skill breakdown")
        s1, s2 = st.columns(2)
        with s1:
            st.markdown(f"**✅ Matched skills ({len(result['matched_skills'])})**")
            if result["matched_skills"]:
                st.write(", ".join(result["matched_skills"]))
            else:
                st.caption("No overlapping skills detected from the built-in/custom skill list.")
        with s2:
            st.markdown(f"**❌ Missing skills ({len(result['missing_skills'])})**")
            if result["missing_skills"]:
                st.write(", ".join(result["missing_skills"]))
            else:
                st.caption("No missing skills detected — nice!")

        if result["jd_skills"]:
            df = pd.DataFrame({
                "Skill": result["jd_skills"],
                "In JD": ["✅"] * len(result["jd_skills"]),
                "In Resume": ["✅" if s in result["matched_skills"] else "❌" for s in result["jd_skills"]],
            })
            st.markdown("### Skill-by-skill checklist")
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.caption(
                "No known skills from the built-in list were detected in the job description. "
                "Try adding relevant skills in the sidebar's custom skills box."
            )

        st.caption(
            "ℹ️ This is a keyword + text-similarity based estimate, not a guaranteed hiring outcome. "
            "Use it as a directional signal to tailor a resume, not a final judgment of fit."
        )