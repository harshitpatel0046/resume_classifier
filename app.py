"""
Resume Category Classifier  -  ONE-FILE Streamlit app
=====================================================
How to run (the file  best_resume_classifier.joblib  must be in the same folder, or in a folder named "outputs"):

    streamlit run app.py          (or simply:  python app.py)

Needs:  pip install streamlit scikit-learn pandas numpy joblib python-docx pypdf
Everything else (the checks and the limits learned from the 79 training resumes) is inside this file.
"""
from __future__ import annotations

import subprocess
import sys

if __name__ == "__main__":                       # allow:  python app.py
    try:
        from streamlit.runtime import exists as _streamlit_is_running
        if not _streamlit_is_running():
            raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))
    except ImportError:
        pass

import hashlib
from html import escape

import altair as alt
import streamlit as st

# ============================================================================== ENGINE
import io
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

MODEL_NAME = "best_resume_classifier.joblib"


def model_search_paths() -> list:
    """Places where the trained model file is looked for (first match wins)."""
    here = Path(__file__).resolve().parent
    places = [here, here / "outputs", here.parent, here.parent / "outputs", Path.cwd(), Path.cwd() / "outputs"]
    return [p / MODEL_NAME for p in places]


def find_model_file() -> Path:
    for path in model_search_paths():
        if path.is_file():
            return path
    raise FileNotFoundError(MODEL_NAME)

MAX_FILE_MB = 10
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".doc", ".txt")

# These names must match the ones the saved model was trained with.
TEXT_COLUMN = "Cleaned_Text"
NUMERIC_COLUMNS = ["word_count", "character_count", "email_count", "phone_count", "skill_count"]

# Fallback limits (the real ones are in EMBEDDED_REFERENCE further down).
DEFAULT_THRESHOLDS = {
    "min_words": 60, "max_words": 20000,
    "min_alpha_ratio": 0.60, "min_english_ratio": 0.10,
    "min_resume_points": 5,
    "sig_reject": 4,     # fewer category keywords than this  -> "not one of our categories"
    "sig_ok": 8,         # fewer than this                      -> "uncertain"
    "conf_ok": 0.70, "margin_ok": 0.30,
}

# ------------------------------------------------------------------ regexes
# (EMAIL/PHONE/SKILLS are exactly the ones used when the model was trained)
EMAIL_RE = re.compile(r"\S+@\S+")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b")
SKILLS_RE = re.compile(
    r"\b(sql|java|react|peoplesoft|workday|python|aws|developer|oracle)\b", re.IGNORECASE
)
LINK_RE = re.compile(r"linkedin\.com|github\.com|gitlab\.com|bitbucket\.org|portfolio", re.I)

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_YEAR = r"(?:19|20)\d{2}"
_DATE = rf"(?:(?:{_MONTH}[\s,/.-]*)?{_YEAR}|\d{{1,2}}/{_YEAR})"
DATE_RANGE_RE = re.compile(
    rf"{_DATE}\s*(?:-|–|—|to|till|until)\s*(?:{_DATE}|present|current|till date|till now|now|date|ongoing)",
    re.I,
)
YEARS_EXP_RE = re.compile(
    r"\b\d{1,2}(?:\.\d)?\s*\+?\s*(?:years?|yrs?)\b[^.\n]{0,60}\bexperience"
    r"|\bexperience\b[^.\n]{0,40}\b\d{1,2}(?:\.\d)?\s*\+?\s*(?:years?|yrs?)\b",
    re.I,
)
ACTION_VERBS_RE = re.compile(
    r"\b(developed|designed|implemented|configured|built|created|managed|led|worked|responsible|"
    r"supported|maintained|tested|migrated|analyzed|analysed|prepared|coordinated|delivered|involved|"
    r"participated|handled|performed|integrated|optimized|optimised|deployed|installed|monitored|"
    r"trained|mentored|reduced|improved|increased|achieved|collaborated|documented|executed|"
    r"resolved|streamlined|wrote|written|gathered|provided|assisted|taught|planned|administered)\b",
    re.I,
)

SECTION_KEYWORDS = {
    "Experience": ("experience", "employment history", "work history", "career history", "professional background"),
    "Education": ("education", "academic", "educational qualification", "academic qualification", "scholastic"),
    "Skills": ("skills", "skill set", "technical expertise", "technical proficiency", "technologies",
               "tools", "competencies", "expertise"),
    "Summary / Objective": ("summary", "objective", "profile", "about me", "overview"),
    "Projects": ("project", "projects"),
    "Responsibilities": ("responsibilities", "roles", "role and responsibilities"),
    "Certifications": ("certification", "certifications", "certificate", "certificates",
                       "achievements", "awards", "licenses"),
    "Personal details": ("personal details", "personal information", "personal profile", "declaration",
                         "date of birth", "languages known", "nationality", "marital status"),
    "Environment / Tools": ("environment",),
}
_SECTION_RES = {
    label: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b")
    for label, kws in SECTION_KEYWORDS.items()
}
# fallback for text pasted as one block (no line breaks)
_INLINE_SECTION_RE = {
    "Experience": re.compile(r"\b(?:work|professional|employment|relevant) experience\b|\bwork history\b"),
    "Education": re.compile(r"\beducation(?:al)? (?:qualifications?|details|background)\b|\beducation\b"),
    "Skills": re.compile(r"\b(?:technical|key|core|it) skills\b|\bskill set\b|\bskills\b"),
    "Summary / Objective": re.compile(r"\b(?:professional|career|executive) (?:summary|profile|objective)\b|\bobjective\b"),
    "Responsibilities": re.compile(r"\broles? (?:and|&) responsibilit|\bresponsibilities\b"),
    "Certifications": re.compile(r"\bcertifications?\b"),
    "Projects": re.compile(r"\bprojects?\b"),
    "Personal details": re.compile(r"\bdate of birth\b|\bdeclaration\b|\blanguages known\b"),
}

JD_PHRASES = (
    "we are looking for", "job description", "job title", "about the role", "about us", "about the company",
    "the ideal candidate", "you will", "you'll", "apply now", "how to apply", "what we offer", "we offer",
    "equal opportunity", "candidates should", "required qualifications", "preferred qualifications",
    "minimum qualifications", "must have", "join our team", "send your resume", "send your cv",
    "benefits include", "competitive salary", "job type", "job location", "salary range", "dear hiring manager",
)

ENGLISH_COMMON = set(
    "the and of to in a is for with on as by at an be this that are from or it was were have has had will "
    "can not but which their our your i my we he she they them his her its been being than into over also "
    "such more other these those who what when where how all any each both few most some no nor only own "
    "same so too very would should could may might must about after before between under during through "
    "while if then there here up out off again further once".split()
)


# ------------------------------------------------------------------ helpers
class InputProblem(Exception):
    """Raised when a file/text cannot be used. Carries a friendly message."""

    def __init__(self, title: str, detail: str, tip: str = ""):
        super().__init__(title)
        self.title, self.detail, self.tip = title, detail, tip


def clean_text(text: str) -> str:
    """Exactly the cleaning used to create `Cleaned_Text` when the model was trained."""
    text = text.lower()
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b", " ", text)
    text = re.sub(r"[\n\r\t]+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9+#./\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def pct_label(p: float) -> str:
    """Show 99.7% as '>99%' - with only 79 training resumes the app should never claim a flat 100%."""
    return ">99%" if p >= 0.995 else f"{p:.0%}"


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


# ------------------------------------------------------------------ file reading
def _sniff(data: bytes) -> str:
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:4] == b"PK\x03\x04":
        return "docx"
    if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "doc"
    if data[:5] == b"{\\rtf":
        return "rtf"
    return "text"


def _docx_to_text(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def _office_convert_to_text(data: bytes, suffix: str) -> Optional[str]:
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"resume{suffix}"
        src.write_bytes(data)
        try:
            subprocess.run(
                [office, "--headless", "--convert-to", "txt:Text (encoded):UTF8", "--outdir", tmp, str(src)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120, check=True,
            )
            out = Path(tmp) / "resume.txt"
            return out.read_text(encoding="utf-8", errors="replace") if out.exists() else None
        except Exception:
            return None


def _doc_to_text(data: bytes) -> str:
    antiword = shutil.which("antiword")
    if antiword:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "resume.doc"
            src.write_bytes(data)
            try:
                res = subprocess.run([antiword, str(src)], stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, timeout=60)
                text = res.stdout.decode("utf-8", errors="replace")
                if res.returncode == 0 and text.strip():
                    return text
            except Exception:
                pass
    text = _office_convert_to_text(data, ".doc")
    if text is not None:
        return text
    raise InputProblem(
        "Old .doc files can't be read on this server",
        "This server has no converter for the old Word (.doc) format.",
        "Open the file in Word and use File → Save As → .docx (or PDF), then upload it again.",
    )


def _pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:
                ok = 0
            if not ok:
                raise InputProblem(
                    "This PDF is password-protected",
                    "The file is locked, so the text can't be read.",
                    "Remove the password (or print it to a new PDF) and upload it again.",
                )
        pages = [(page.extract_text() or "") for page in reader.pages]
    except InputProblem:
        raise
    except PdfReadError:
        raise InputProblem("This PDF looks damaged", "The PDF could not be opened.",
                           "Try re-saving or re-exporting the PDF and upload it again.")
    except Exception:
        raise InputProblem("This PDF could not be read", "The PDF could not be opened.",
                           "Try re-saving or re-exporting the PDF, or paste the text instead.")
    text = "\n".join(pages)
    if not text.strip():
        raise InputProblem(
            "No text found in this PDF",
            "The PDF seems to be a scanned image (a photo of a page), so there is no text to read.",
            "Upload a text-based PDF or a .docx, or paste the resume text.",
        )
    return text


def extract_text(filename: str, data: bytes) -> str:
    """Read a PDF / DOCX / DOC / TXT file. Raises InputProblem with a friendly message."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InputProblem(
            f"'{ext or 'this'}' files are not supported",
            "Supported formats are PDF, DOCX, DOC and TXT.",
            "Save the resume as PDF or DOCX and upload it again.",
        )
    if len(data) == 0:
        raise InputProblem("The file is empty", "The file has no content (0 bytes).", "Choose another file.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise InputProblem(
            f"The file is too large (limit {MAX_FILE_MB} MB)",
            f"This file is {len(data) / 1024 / 1024:.1f} MB. A resume is normally well under 2 MB.",
            "Upload a smaller file. A resume should not need to be this big.",
        )

    kind = _sniff(data)
    if kind == "rtf":
        raise InputProblem("RTF files are not supported", "This looks like a Rich Text (RTF) file.",
                           "Save it as .docx or PDF and upload it again.")
    if ext == ".pdf" and kind != "pdf":
        raise InputProblem("This is not a real PDF", "The file has a .pdf name but is not a PDF inside.",
                           "Export the document as PDF again, or paste the text.")
    if ext in (".doc", ".docx") and kind not in ("doc", "docx"):
        raise InputProblem("This is not a real Word file", f"The file has a {ext} name but is not a Word document inside.",
                           "Open it in Word and save it again, or paste the text.")
    if ext == ".txt" and kind != "text":
        raise InputProblem("This is not a plain text file", "The file has a .txt name but contains something else.",
                           "Save it as plain text, or upload the original PDF/DOCX.")

    if kind == "pdf":
        text = _pdf_to_text(data)
    elif kind == "docx":
        try:
            text = _docx_to_text(data)
        except Exception:
            text = _office_convert_to_text(data, ".docx")
            if text is None:
                raise InputProblem("This Word file looks damaged", "The document could not be opened.",
                                   "Open it in Word, save it again as .docx or PDF, then upload it.")
    elif kind == "doc":
        text = _doc_to_text(data)
    else:
        text = data.decode("utf-8", errors="replace")
        if text.count("\x00") > 5:
            raise InputProblem("This file is not readable text", "It looks like a binary file.",
                               "Upload a PDF, DOCX or a plain text file.")
    text = text.replace("\x00", " ").replace("\ufffd", " ")
    if not text.strip():
        raise InputProblem("No text found in this file", "The file opened, but it contains no text.",
                           "If the resume is an image inside the file, paste the text instead.")
    return text


# ------------------------------------------------------------------ resume-structure checks
def detect_sections(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    found: list[str] = []
    if len(lines) >= 6:
        for label, rx in _SECTION_RES.items():
            for ln in lines:
                head = re.sub(r"^[\W\d_]+", "", ln)
                head = (head.split(":")[0] if ":" in head[:45] else head).lower()
                if 0 < len(head.split()) <= 6 and rx.search(head):
                    found.append(label)
                    break
    else:  # one big block of text
        low = text.lower()
        for label, rx in _INLINE_SECTION_RE.items():
            if rx.search(low):
                found.append(label)
    return found


def resume_structure(text: str) -> dict:
    sections = detect_sections(text)
    emails = len(EMAIL_RE.findall(text))
    phones = len(PHONE_RE.findall(text))
    links = len(LINK_RE.findall(text))
    ranges = len(DATE_RANGE_RE.findall(text))
    years = bool(YEARS_EXP_RE.search(text))
    verbs = len(ACTION_VERBS_RE.findall(text))
    low = text.lower()
    jd_hits = sorted({p for p in JD_PHRASES if p in low})

    found, points = [], 0
    for s in sections:
        found.append(f"{s} section")
        points += 1
    if emails:
        found.append("email address"); points += 1
    if phones:
        found.append("phone number"); points += 1
    if links:
        found.append("LinkedIn / GitHub link"); points += 1
    if ranges >= 1:
        found.append(f"{ranges} job/education date range{'s' if ranges != 1 else ''}"); points += 1
    if ranges >= 3:
        points += 1
    if years:
        found.append("'years of experience' statement"); points += 1
    if verbs >= 5:
        found.append("work-description verbs (developed, managed, …)"); points += 1
    return {"points": points, "found": found, "sections": sections, "emails": emails, "phones": phones,
            "date_ranges": ranges, "verbs": verbs, "jd_hits": jd_hits}


def text_stats(text: str) -> dict:
    tokens = re.findall(r"[a-z']+", text.lower())
    non_space = [c for c in text if not c.isspace()]
    alpha = sum(c.isalpha() for c in non_space)
    return {
        "words": len(text.split()),
        "alpha_ratio": alpha / max(len(non_space), 1),
        "english_ratio": sum(t in ENGLISH_COMMON for t in tokens) / max(len(tokens), 1),
    }


# ------------------------------------------------------------------ result object
@dataclass
class Verdict:
    status: str                       # "confident" | "uncertain" | "rejected"
    headline: str
    message: str
    category: Optional[str] = None
    confidence: Optional[float] = None
    scores: Optional[pd.DataFrame] = None
    checks: list = field(default_factory=list)        # dicts: name, status(pass|warn|fail|skip), detail
    tips: list = field(default_factory=list)
    evidence_terms: list = field(default_factory=list)  # (term, weight)
    details: dict = field(default_factory=dict)
    reject_kind: str = ""

    @property
    def ok(self) -> bool:
        return self.status != "rejected"


def _check(name: str, status: str, detail: str) -> dict:
    return {"name": name, "status": status, "detail": detail}


# ------------------------------------------------------------------ the engine
class ResumeEngine:
    def __init__(self, model_path=None, reference=None):
        self.model = joblib.load(model_path or find_model_file())
        self.ref = EMBEDDED_REFERENCE if reference is None else reference
        self.thr = {**DEFAULT_THRESHOLDS, **self.ref.get("thresholds", {})}
        self.temperature = float(self.ref.get("temperature", 1.0))
        self.info = self.ref.get("info", {})
        # average value of the 5 count features in training (used to neutralise resume LENGTH, see build_row)
        self.numeric_means = self.ref.get("numeric_means")

        features = self.model.named_steps["features"]
        self.tfidf = features.named_transformers_["tfidf"]
        self.scaler = features.named_transformers_["numeric"].named_steps["scale"]
        self.classes = [str(c) for c in self.model.classes_]
        self.terms = np.asarray(self.tfidf.get_feature_names_out())
        clf = self.model.named_steps["classifier"]
        self.coef = clf.coef_[:, : len(self.terms)]
        # category keywords: {class index -> array of vocabulary indices}
        vocab = self.tfidf.vocabulary_
        self.signature = {}
        for name, words in self.ref.get("signature_terms", {}).items():
            if name in self.classes:
                self.signature[self.classes.index(name)] = np.asarray(
                    sorted(vocab[w] for w in words if w in vocab), dtype=int)

    # ---- features -------------------------------------------------------
    def build_row(self, raw_text: str, neutral_length: bool = True) -> pd.DataFrame:
        """One-row DataFrame in exactly the format the saved model was trained on.

        The trained model leans heavily on resume LENGTH (React resumes in the training data are
        shorter), so a short Workday resume gets pushed towards "React Developer". With
        neutral_length=True the 5 count features are replaced by their training averages, so the
        decision is made from the WORDS of the resume, as intended.
        """
        cleaned = clean_text(raw_text)
        row = {
            TEXT_COLUMN: cleaned,
            "word_count": len(cleaned.split()),
            "character_count": len(raw_text),
            "email_count": len(EMAIL_RE.findall(raw_text)),
            "phone_count": len(PHONE_RE.findall(raw_text)),
            "skill_count": len(SKILLS_RE.findall(raw_text)),
        }
        for i, col in enumerate(NUMERIC_COLUMNS):
            if neutral_length and self.numeric_means is not None:
                row[col] = float(self.numeric_means[col])
            else:  # stay inside the range seen in training
                row[col] = float(np.clip(row[col], self.scaler.data_min_[i], self.scaler.data_max_[i]))
        return pd.DataFrame([row])[[TEXT_COLUMN] + NUMERIC_COLUMNS]

    def logits(self, frame: pd.DataFrame) -> np.ndarray:
        return np.ravel(self.model.decision_function(frame))

    def keyword_hits(self, vec, class_idx: int) -> list:
        """Category-specific keywords (learned from training resumes) that appear in this document."""
        idx = self.signature.get(int(class_idx))
        if idx is None or len(idx) == 0:
            return []
        present = np.asarray(vec.todense()).ravel()[idx] > 0
        return [str(self.terms[i]) for i in idx[present]]

    # ---- main entry -----------------------------------------------------
    def analyze(self, raw_text: str) -> Verdict:
        t = self.thr
        text = (raw_text or "").replace("\x00", " ")
        checks: list = []
        stats = text_stats(text)
        details = dict(stats)

        # 1) enough readable English text?
        if stats["words"] < t["min_words"]:
            checks.append(_check("Enough text", "fail", f"{stats['words']} words (need at least {t['min_words']})"))
            return self._reject(
                "too_short", "Not enough text to analyse",
                f"Only {stats['words']} words were found. A resume normally has far more than {t['min_words']} words.",
                ["Paste or upload the complete resume, not just a few lines."], checks, details)
        if stats["words"] > t["max_words"]:
            checks.append(_check("Reasonable length", "fail", f"{stats['words']:,} words"))
            return self._reject(
                "too_long", "This document is far too long to be a resume",
                f"It has {stats['words']:,} words. A resume is usually 300–2,000 words.",
                ["Upload just the resume, not a book, report or combined file."], checks, details)
        checks.append(_check("Enough text", "pass", f"{stats['words']:,} words"))

        if stats["alpha_ratio"] < t["min_alpha_ratio"] or stats["english_ratio"] < t["min_english_ratio"]:
            checks.append(_check("Readable English text", "fail",
                                 f"letters {stats['alpha_ratio']:.0%}, common English words {stats['english_ratio']:.0%}"))
            return self._reject(
                "not_english", "This doesn't look like readable English text",
                "The text is mostly symbols, numbers, code or a language other than English, "
                "and this model only understands English resumes.",
                ["Upload an English resume as PDF/DOCX, or paste the English text."], checks, details)
        checks.append(_check("Readable English text", "pass", "English text detected"))

        # 2) does it look like a resume?
        struct = resume_structure(text)
        details.update(resume_points=struct["points"], resume_signs=struct["found"])
        n_jd = len(struct["jd_hits"])
        looks_like_jd = n_jd >= 3 or (n_jd >= 2 and struct["emails"] + struct["phones"] == 0)
        if looks_like_jd and struct["date_ranges"] < 2:
            checks.append(_check("Looks like a resume", "fail", "job-advert wording found"))
            return self._reject(
                "job_description", "This looks like a job description, not a resume",
                "It contains wording used in job adverts (for example \u201c" + struct["jd_hits"][0] + "\u201d). "
                "The model classifies resumes written by candidates.",
                ["Upload the candidate's resume instead of the job post."], checks, details)
        if struct["points"] < t["min_resume_points"]:
            seen = ", ".join(struct["found"]) if struct["found"] else "none of the usual resume parts"
            checks.append(_check("Looks like a resume", "fail",
                                 f"{struct['points']} resume signs found (need {t['min_resume_points']})"))
            return self._reject(
                "not_resume", "This doesn't look like a resume",
                "A resume normally has sections such as Experience, Education and Skills, contact details "
                f"and job dates. Found: {seen}.",
                ["Upload a real resume (PDF/DOCX) or paste the full resume text.",
                 "Make sure the section headings (Experience, Skills, Education\u2026) are included."], checks, details)
        checks.append(_check("Looks like a resume", "pass",
                             f"{struct['points']} resume signs: " + ", ".join(struct["found"][:6])))

        # 3) model prediction (calibrated)
        frame = self.build_row(text)
        cleaned = frame.iloc[0][TEXT_COLUMN]
        vec = self.tfidf.transform([cleaned])
        probs = softmax(self.logits(frame) / self.temperature)
        order = np.argsort(-probs)
        top, second = int(order[0]), int(order[1])
        conf, margin = float(probs[top]), float(probs[top] - probs[second])
        category = self.classes[top]
        scores = (pd.DataFrame({"Category": self.classes, "Score": probs})
                  .sort_values("Score", ascending=False).reset_index(drop=True))

        weights = np.asarray(vec.todense()).ravel() * self.coef[top]
        evidence = []
        for i in np.argsort(-weights):
            term = str(self.terms[i])
            if weights[i] <= 0 or len(evidence) >= 8:
                break
            if re.search(r"[a-z]{2}", term) and not any(w in ENGLISH_COMMON for w in term.split()):
                evidence.append((term, float(weights[i])))

        # 4) does it fit one of the categories the model knows?  (category keywords)
        hits = self.keyword_hits(vec, top)
        n_hits = len(hits)
        details.update(keyword_hits=n_hits, keywords_found=hits, confidence=conf, margin=margin,
                       second_category=self.classes[second])

        if n_hits < t["sig_reject"]:
            checks.append(_check("Fits a known category", "fail",
                                 f"only {n_hits} {category} keyword{'s' if n_hits != 1 else ''} found "
                                 f"(needs {t['sig_reject']}+)"))
            checks.append(_check("Model confidence", "skip", "not used \u2013 the resume is outside the known categories"))
            v = self._reject(
                "outside_categories", "This looks like a resume, but not for a role this model knows",
                "The model only knows 4 resume types: " + ", ".join(self.classes) + ". "
                "This resume contains almost none of their typical skills and keywords, so any answer would be a guess.",
                ["Upload a resume for one of the supported categories.",
                 "If it should be one of them, make sure its tools and skills are written in the resume."],
                checks, details)
            v.scores = scores   # kept only for the 'technical details' panel
            return v
        need = t.get("sig_ok_by_class", {}).get(category, t["sig_ok"])
        weak_fit = n_hits < need
        checks.append(_check("Fits a known category", "warn" if weak_fit else "pass",
                             f"{n_hits} {category} keywords found" + (" (few)" if weak_fit else "")))

        # 5) is the model sure?
        sure = conf >= t["conf_ok"] and margin >= t["margin_ok"]
        checks.append(_check("Model confidence", "pass" if sure else "warn",
                             f"{pct_label(conf)} for {category} (next best {self.classes[second]}: {pct_label(float(probs[second]))})"))

        if sure and not weak_fit:
            return Verdict("confident", category, f"This resume matches the {category} category.",
                           category, conf, scores, checks, [], evidence, details)

        reasons = []
        if weak_fit:
            reasons.append("it contains only a few of the keywords typical for this category")
        if not sure:
            reasons.append(f"the model is split between {category} and {self.classes[second]}")
        return Verdict("uncertain", f"Best guess: {category}",
                       "This is a low-confidence result because " + " and ".join(reasons) + ". "
                       "Please check it yourself before relying on it.",
                       category, conf, scores, checks,
                       ["Check the resume manually.",
                        "A resume that mixes several skill areas can look like two categories."],
                       evidence, details)

    # ---- helpers ----------------------------------------------------------
    def _reject(self, kind, headline, message, tips, checks, details) -> Verdict:
        return Verdict("rejected", headline, message, tips=tips, checks=checks, details=details,
                       reject_kind=kind)

    def problem_to_verdict(self, p: InputProblem) -> Verdict:
        return Verdict("rejected", p.title, p.detail, tips=[p.tip] if p.tip else [],
                       checks=[_check("File can be read", "fail", p.title)], reject_kind="file")

    def analyze_file(self, filename: str, data: bytes) -> tuple[Verdict, str]:
        """Returns (verdict, extracted_text)."""
        try:
            text = extract_text(filename, data)
        except InputProblem as p:
            return self.problem_to_verdict(p), ""
        v = self.analyze(text)
        v.checks.insert(0, _check("File can be read", "pass", f"{Path(filename).suffix.lower()} file opened"))
        return v, text


# ============================================================================== LIMITS LEARNED FROM THE TRAINING RESUMES
# (keywords per category, calibration, thresholds - created by cross-validation on the 79 training resumes)
EMBEDDED_REFERENCE = {'numeric_means': {'word_count': 686.746835,
                   'character_count': 5273.620253,
                   'email_count': 0.025316,
                   'phone_count': 0.632911,
                   'skill_count': 20.291139},
 'temperature': 0.143505,
 'thresholds': {'min_words': 60,
                'max_words': 20000,
                'min_alpha_ratio': 0.6,
                'min_english_ratio': 0.1,
                'min_resume_points': 4,
                'sig_reject': 4,
                'sig_ok': 8,
                'sig_ok_by_class': {'PeopleSoft': 8, 'React Developer': 5, 'SQL Developer': 8, 'Workday': 8},
                'conf_ok': 0.78,
                'margin_ok': 0.64},
 'info': {'n_train': 79,
          'class_counts': {'React Developer': 24, 'Workday': 21, 'PeopleSoft': 20, 'SQL Developer': 14},
          'oof_accuracy': 1.0,
          'algorithm': 'LogisticRegression',
          'keywords_per_class': {'PeopleSoft': 110,
                                 'React Developer': 24,
                                 'SQL Developer': 79,
                                 'Workday': 151}},
 'signature_terms': {'PeopleSoft': ['access', 'admin', 'administration', 'administrator',
                                    'application designer', 'application engine', 'application server',
                                    'application servers', 'applied', 'applying', 'applying patches',
                                    'architecture pia', 'assistant', 'associate', 'batch', 'books', 'broker',
                                    'bundles', 'cache', 'change assistant', 'cloning', 'compare',
                                    'compare reports', 'configuration manager', 'data mover',
                                    'database oracle', 'dba', 'demo', 'designer', 'domains', 'elastic',
                                    'elastic search', 'environment people', 'environments', 'finance',
                                    'financials', 'fixes', 'fscm', 'handled', 'hrms', 'hrms fscm',
                                    'infrastructure', 'installation', 'installed', 'installing', 'instances',
                                    'integration broker', 'internet', 'internet architecture',
                                    'like application', 'linux', 'logic', 'maintenance process', 'manager',
                                    'migration', 'migrations', 'monitor', 'monitoring', 'mover', 'nodes',
                                    'oracle', 'oracle 12c', 'patches', 'people code', 'people tools',
                                    'peoplesoft admin', 'peoplesoft administrator', 'peoplesoft application',
                                    'peoplesoft applications', 'peoplesoft database', 'peoplesoft fscm',
                                    'peoplesoft hcm', 'peoplesoft hrms', 'peoplesoft internet',
                                    'peoplesoft update', 'peopletools', 'pia', 'post', 'pre',
                                    'process scheduler', 'ps query', 'pum', 'refresh', 'refreshes', 'regular',
                                    'report nodes', 'resolving', 'role peoplesoft', 'running', 'scheduler',
                                    'scheduler server', 'scheduler servers', 'server domains', 'server web',
                                    'servers', 'servers like', 'skill', 'tax', 'tax updates', 'tuxedo',
                                    'unix', 'updates', 'upgrade', 'using application', 'version', 'web logic',
                                    'web server', 'weblogic', 'windows server', 'workflow'],
                     'React Developer': ['bootstrap', 'css', 'css3', 'css3 javascript', 'features', 'front',
                                         'front end', 'html', 'html css', 'html5', 'html5 css3', 'java',
                                         'javascript', 'js', 'react', 'react js', 'reactjs', 'redux', 'ui',
                                         'ui developer', 'using html', 'using react', 'web technologies',
                                         'website'],
                     'SQL Developer': ['aggregate', 'aggregate functions', 'business intelligence', 'care',
                                       'common', 'common table', 'complex sql', 'constraints', 'constructing',
                                       'control flow', 'cte', 'data conversion', 'data flow',
                                       'date functions', 'ddl', 'defined', 'defined functions', 'derived',
                                       'dml', 'down', 'drill', 'drill down', 'etl', 'etl tools',
                                       'expressions', 'extensive experience', 'flat', 'health', 'health care',
                                       'indexes', 'integration services', 'intelligence', 'join', 'joins',
                                       'joins sub', 'languages sql', 'microsoft', 'microsoft sql', 'ms sql',
                                       'multiple tables', 'non', 'operators', 'performance tuning',
                                       'procedures', 'procedures functions', 'procedures user',
                                       'project details', 'provides', 'role sql', 'sales',
                                       'server integration', 'set operators', 'since', 'sources',
                                       'sql developer', 'sql queries', 'sql sql', 'ssis', 'ssis packages',
                                       'ssms', 'stored', 'stored procedures', 'string', 'string functions',
                                       'sub queries', 'table variables', 'temporary', 'temporary tables',
                                       'tools sql', 'transformations', 'transformations like', 'triggers',
                                       'union', 'user defined', 'using sql', 'variables', 'views', 'visual',
                                       'writing complex'],
                     'Workday': ['absence', 'account', 'advanced', 'advanced matrix', 'advanced reports',
                                 'benefits', 'birt', 'business process', 'business processes',
                                 'business requirement', 'business requirements', 'calculated',
                                 'calculated fields', 'ccw', 'center', 'change requests',
                                 'client requirements', 'code reports', 'communication skills',
                                 'compensation', 'composite', 'connector', 'connector worker', 'connectors',
                                 'core connector', 'core connectors', 'core hcm', 'cost', 'cost center', 'cr',
                                 'created custom', 'custom report', 'custom reports', 'dashboards',
                                 'day support', 'document', 'document transformation', 'documents', 'dt',
                                 'eib', 'eib core', 'eib inbound', 'eib integrations', 'eib workday',
                                 'employees', 'enhancements', 'external', 'fields', 'gathering', 'generating',
                                 'generating templates', 'generators', 'generators generating', 'global',
                                 'good working', 'groups', 'having good', 'help', 'hire', 'hiring', 'hr',
                                 'inbound', 'inbound integration', 'inbound outbound', 'integration system',
                                 'integration testing', 'integrations', 'integrations using', 'interfaces',
                                 'languages xml', 'like simple', 'loading', 'lower', 'lower tenet', 'matrix',
                                 'migrating', 'modified', 'object transporter', 'outbound', 'outbound eib',
                                 'outbound integrations', 'output', 'party', 'payroll', 'peci',
                                 'per business', 'phase', 'picof', 'plan', 'policies', 'position',
                                 'preparing', 'production using', 'report writer', 'reporting issues',
                                 'reports like', 'reports using', 'requirements gathering', 'results',
                                 'role workday', 'rules', 'sandbox', 'security groups', 'sending', 'sequence',
                                 'sequence generators', 'simple', 'simple advanced', 'skills workday', 'soap',
                                 'staffing', 'studio core', 'system results', 'teams', 'templates', 'tenant',
                                 'tenet', 'third', 'third party', 'time tracking', 'tools like', 'track',
                                 'transfer', 'transformation', 'transporter', 'uat', 'using different',
                                 'using eib', 'using object', 'using report', 'using workday', 'validating',
                                 'validating inbound', 'vendors', 'web services', 'within', 'workday',
                                 'workday consultant', 'workday hcm', 'workday integration', 'workday report',
                                 'workday security', 'workday skills', 'workday studio', 'workday web',
                                 'worker', 'writer', 'xml output', 'xml xslt', 'xslt', 'xslt code']}}


# ============================================================================== UI
st.set_page_config(page_title="Resume Category Classifier", page_icon="📄", layout="wide",
                   initial_sidebar_state="expanded")

MAX_BATCH = 20
STATUS_UI = {
    "confident": ("✅", "Confident match", "v-confident"),
    "uncertain": ("⚠️", "Uncertain – please check", "v-uncertain"),
    "rejected": ("❌", "Not compatible", "v-rejected"),
}
CHECK_ICON = {"pass": "✅", "warn": "⚠️", "fail": "❌", "skip": "➖"}

CSS = """
<style>
.block-container {padding-top: 3.6rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#4338CA 0%,#7C3AED 55%,#DB2777 130%); color:#fff;
       padding: 30px 34px; border-radius: 20px; margin-bottom: 22px;
       box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {color:#fff; margin:0 0 6px 0; font-size:2.05rem; line-height:1.2;}
.hero p {color:rgba(255,255,255,.93); margin:0 0 10px 0; font-size:1.04rem;}
.chip {display:inline-block; padding:4px 13px; margin:4px 6px 0 0; border-radius:999px;
       background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.4); color:#fff; font-size:.86rem;}
.verdict {border-radius:16px; padding:18px 22px; margin:6px 0 16px 0; border:1.5px solid;}
.verdict .vt {font-size:.78rem; letter-spacing:.06em; text-transform:uppercase; font-weight:700; opacity:.85;}
.verdict .vh {font-size:1.45rem; font-weight:750; margin:2px 0 4px 0;}
.verdict .vm {font-size:1rem; margin:0;}
.v-confident {background:#ECFDF5; border-color:#34D399; color:#065F46;}
.v-uncertain {background:#FFFBEB; border-color:#FBBF24; color:#78350F;}
.v-rejected  {background:#FEF2F2; border-color:#F87171; color:#7F1D1D;}
.kw {display:inline-block; padding:3px 11px; margin:3px 5px 3px 0; border-radius:8px;
     background:#EEF2FF; color:#3730A3; font-size:.9rem; font-weight:600; border:1px solid #C7D2FE;}
.bigcat {font-size:1.9rem; font-weight:800; color:#6366F1; line-height:1.15; margin:0 0 2px 0;}
.smalllabel {font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; color:#64748B; font-weight:700;}
.meter {height:12px; background:#E2E8F0; border-radius:999px; overflow:hidden; margin:6px 0 4px 0;}
.meter > span {display:block; height:100%; border-radius:999px;}
.foot {color:#64748B; font-size:.85rem;}
</style>
"""


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading the model…")
def get_engine() -> ResumeEngine:
    return ResumeEngine()


@st.cache_resource(show_spinner=False, max_entries=64)   # (cache_data would need to pickle the result)
def analyze_file_cached(name: str, digest: str, data: bytes):
    return get_engine().analyze_file(name, data)


def esc(x) -> str:
    return escape(str(x))


# ------------------------------------------------------------------ rendering helpers
def verdict_banner(v: Verdict):
    icon, label, css = STATUS_UI[v.status]
    headline = {"confident": "Resume category identified", "uncertain": "Low-confidence result"}.get(v.status, v.headline)
    st.markdown(
        f"<div class='verdict {css}'><div class='vt'>{icon} {esc(label)}</div>"
        f"<div class='vh'>{esc(headline)}</div><p class='vm'>{esc(v.message)}</p></div>",
        unsafe_allow_html=True)


def score_chart(scores: pd.DataFrame, top_category: str):
    d = scores.copy()
    d["Top"] = d["Category"] == top_category
    chart = (alt.Chart(d).mark_bar(cornerRadiusEnd=6, size=26)
             .encode(x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                     y=alt.Y("Category:N", sort=list(d["Category"]), title=None),
                     color=alt.condition(alt.datum.Top, alt.value("#4F46E5"), alt.value("#CBD5E1")),
                     tooltip=["Category", alt.Tooltip("Score:Q", format=".1%")])
             .properties(height=170, width="container"))
    st.altair_chart(chart)


def render_checks(v: Verdict):
    for c in v.checks:
        st.markdown(f"{CHECK_ICON[c['status']]} **{c['name']}** — {c['detail']}")


def render_details(v: Verdict, text: str):
    if v.reject_kind == "outside_categories" and v.scores is not None:
        with st.expander("Technical details (not an answer)"):
            st.caption("The model always has to pick something. This is its closest guess, shown only for "
                       "transparency. It is **not reliable** for this resume.")
            st.write(f"Closest category: **{v.scores.iloc[0]['Category']}**")
            st.write(f"Category keywords found: **{v.details.get('keyword_hits', 0)}**")
    if text:
        with st.expander("Extracted text (what the app read)"):
            st.text(text[:6000] + ("\n…" if len(text) > 6000 else ""))


def render_verdict(v: Verdict, text: str = ""):
    verdict_banner(v)

    if v.ok:
        left, right = st.columns([1, 1.5], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("<div class='smalllabel'>Predicted category</div>"
                            f"<div class='bigcat'>{esc(v.category)}</div>", unsafe_allow_html=True)
                colour = "#10B981" if v.status == "confident" else "#F59E0B"
                st.markdown(f"<div class='smalllabel' style='margin-top:12px'>Calibrated confidence</div>"
                            f"<div class='meter'><span style='width:{v.confidence * 100:.0f}%;background:{colour}'></span></div>"
                            f"<b>{pct_label(v.confidence)}</b>", unsafe_allow_html=True)
                if v.status == "uncertain":
                    st.caption("Low-confidence result – treat it as a hint, not an answer.")
        with right:
            with st.container(border=True):
                st.markdown("**Score for each category**")
                score_chart(v.scores, v.category)

        if v.evidence_terms:
            st.markdown("**Words in the resume that pointed to this category**")
            st.markdown("".join(f"<span class='kw'>{esc(t)}</span>" for t, _ in v.evidence_terms),
                        unsafe_allow_html=True)
    else:
        if v.tips:
            st.markdown("**What you can do**")
            for tip in v.tips:
                st.markdown(f"- {tip}")

    if v.status == "uncertain" and v.tips:
        for tip in v.tips:
            st.markdown(f"- {tip}")

    with st.expander("How this input was checked", expanded=not v.ok):
        render_checks(v)
    render_details(v, text)


def summarise(name: str, v: Verdict) -> dict:
    icon, label, _ = STATUS_UI[v.status]
    note = v.headline if v.status == "rejected" else (v.message if v.status == "uncertain" else "")
    return {"File": name, "Result": f"{icon} {label}", "Category": v.category or "—",
            "Confidence": float(v.confidence) if v.confidence is not None else None, "Note": note}


# ------------------------------------------------------------------ page
st.markdown(CSS, unsafe_allow_html=True)

try:
    engine = get_engine()
except FileNotFoundError:
    st.error(f"The trained model file **{MODEL_NAME}** was not found.")
    st.markdown("Copy it into the same folder as `app.py`. These places were checked:")
    for _p in model_search_paths():
        st.code(str(_p))
    st.stop()
except Exception as exc:  # e.g. scikit-learn version mismatch
    st.error("The model could not be loaded. This usually means the scikit-learn version differs from the one "
             "used for training — pin it in requirements.txt.")
    st.exception(exc)
    st.stop()

chips = "".join(f"<span class='chip'>{esc(c)}</span>" for c in engine.classes)
st.markdown(
    "<div class='hero'><h1>📄 Resume Category Classifier</h1>"
    "<p>Upload a resume or paste its text. The app tells you which role category it belongs to — "
    "and says so clearly when the input is <b>not</b> something the model can judge.</p>"
    f"{chips}</div>", unsafe_allow_html=True)

with st.sidebar:
    st.header("About")
    st.write("A machine-learning model reads the words of a resume and picks the closest of "
             f"**{len(engine.classes)} categories**:")
    counts = engine.info.get("class_counts", {})
    for c in engine.classes:
        extra = f" — {counts[c]} training resumes" if c in counts else ""
        st.markdown(f"- **{c}**{extra}")
    st.divider()
    st.subheader("Why you can trust a result")
    st.markdown(
        "Before answering, every input passes 4 checks:\n"
        "1. **Can the file be read?**\n"
        "2. **Is it a resume?** (sections, contact info, dates)\n"
        "3. **Does it fit a known category?** (typical skills & keywords)\n"
        "4. **Is the model sure?** (calibrated confidence)\n\n"
        "If a check fails you get an explanation instead of a made-up answer.")
    st.divider()
    st.caption(f"Model: {engine.info.get('algorithm', 'Logistic Regression')} on TF-IDF text features · "
               f"{engine.info.get('n_train', '?')} training resumes · "
               f"cross-validated accuracy {engine.info.get('oof_accuracy', 0):.0%} (small dataset – "
               "treat as a demo).")
    st.caption(f"Files: {', '.join(e.upper().strip('.') for e in SUPPORTED_EXTENSIONS)} · max {MAX_FILE_MB} MB. "
               "Files are processed in memory and are not saved.")

tab_upload, tab_paste = st.tabs(["📁  Upload resume(s)", "✍️  Paste text"])

# ---------------------------------------------------------------- upload tab
with tab_upload:
    files = st.file_uploader("Drop one or more resumes here",
                             type=[e.strip(".") for e in SUPPORTED_EXTENSIONS],
                             accept_multiple_files=True,
                             help=f"PDF, DOCX, DOC or TXT · up to {MAX_FILE_MB} MB each")
    if not files:
        st.info("Upload a resume to get started — or open the **Paste text** tab and paste its text.")
    else:
        if len(files) > MAX_BATCH:
            st.warning(f"Only the first {MAX_BATCH} files are processed.")
            files = files[:MAX_BATCH]
        results = []
        with st.spinner("Reading and checking your file(s)…"):
            for f in files:
                data = f.getvalue()
                verdict, text = analyze_file_cached(f.name, hashlib.sha256(data).hexdigest(), data)
                results.append((f.name, verdict, text))

        if len(results) == 1:
            name, verdict, text = results[0]
            st.markdown(f"##### {esc(name)}")
            render_verdict(verdict, text)
        else:
            table = pd.DataFrame([summarise(n, v) for n, v, _ in results])
            ok = sum(v.status == "confident" for _, v, _ in results)
            unsure = sum(v.status == "uncertain" for _, v, _ in results)
            bad = sum(v.status == "rejected" for _, v, _ in results)
            m1, m2, m3 = st.columns(3)
            m1.metric("✅ Confident", ok)
            m2.metric("⚠️ Uncertain", unsure)
            m3.metric("❌ Not compatible", bad)
            st.dataframe(table, hide_index=True, column_config={
                "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="percent"),
                "Note": st.column_config.TextColumn("Note", width="large")})
            st.download_button("⬇️ Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                               "resume_results.csv", "text/csv")
            st.divider()
            pick = st.selectbox("Look closely at one file", [n for n, _, _ in results])
            name, verdict, text = next(r for r in results if r[0] == pick)
            render_verdict(verdict, text)

# ---------------------------------------------------------------- paste tab
with tab_paste:
    st.text_area("Resume text", key="pasted_text", height=320,
                 placeholder="Paste the complete text of a resume here…")
    if st.button("Check this text", type="primary"):
        text = st.session_state.get("pasted_text", "")
        st.session_state["paste_result"] = (text, engine.analyze(text))

    saved = st.session_state.get("paste_result")
    if saved:
        text, verdict = saved
        if text != st.session_state.get("pasted_text", ""):
            st.caption("The text changed since this result — click **Check this text** again.")
        render_verdict(verdict, text)

st.divider()
st.markdown("<div class='foot'>Educational project. The model learned from a small set of resumes, so use results as "
            "a helpful hint — never as the only basis for a hiring decision.</div>", unsafe_allow_html=True)
