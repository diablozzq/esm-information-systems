"""Paths, tag vocabularies, loaders and the journal-type rule shared by the analysis scripts.

The scripts read only the tag tables in data/ and write only results/.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

LITERATURE = {"study": "Study", "literature_review": "Literature Review", "method": "Method", "software": "Software"}
# Figure order; equal counts keep this order on the charts.
TOPICS = {
    "behavioral-health": "Behavioral Health", "user-experience": "User Experience", "context-aware": "Context Aware",
    "wearables": "Wearables", "ml": "ML", "privacy": "Privacy", "software-design": "Software Design",
    "medical": "Medical", "social-media": "Social Media", "productivity": "Productivity",
    "software-eng": "Software Eng", "iot": "IoT", "education": "Education",
    "smart-environments": "Smart Environments", "collaboration": "Collaboration", "gamification": "Gamification",
    "cybersecurity": "Cybersecurity", "hardware-design": "Hardware Design", "virtual-reality": "Virtual Reality",
    "llm": "LLM", "robots": "Robots", "enterprise-systems": "Enterprise Systems",
}
# Prompt order (pipeline/prompts.py).
TOPIC_TAGS = ["cybersecurity", "virtual-reality", "medical", "behavioral-health", "software-eng", "social-media",
              "user-experience", "context-aware", "wearables", "iot", "robots", "ml", "llm", "hardware-design",
              "software-design", "enterprise-systems", "education", "privacy", "collaboration", "productivity",
              "gamification", "smart-environments"]
# Single-choice families take the first category present: least recall first, random sampling first.
RECALL = {"immediate-recall": "Immediate Recall", "hour-recall": "Hour Recall", "day-recall": "Day Recall",
          "week-recall": "Week Recall", "month-recall": "Month Recall"}
SAMPLING = {"random-time": "Random Time", "event-contingent": "Event Contingent", "fixed-time": "Fixed Time",
            "convenience-time": "Convenience Time"}
UNCLASSIFIED = "unclassified"
NOT_SPECIFIED = "not-specified"


def split(value) -> set:
    return {x for x in str(value).split(";") if x and x != "nan"}


def first(tags, order):
    return next((t for t in order if t in tags), UNCLASSIFIED)


def wilson(hits, n):
    """(share, low, high) with a 95% Wilson interval."""
    if not n:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(hits, n, alpha=.05, method="wilson")
    return hits / n, lo, hi


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}_tags.csv", dtype=str, keep_default_na=False).set_index("key")


def qwen() -> pd.DataFrame:
    """The final classification: one row per paper. study / esm_study / applied are derived here."""
    q = read("qwen")
    q["study"] = q["literature_type"].map(lambda v: "study" in split(v))
    q["claims_esm"] = q["claims_esm"].eq("True")
    q["esm_study"] = q["study"] & q["claims_esm"]
    q["applied"] = q["literature_type"].map(lambda v: bool(split(v) & {"study", "software"}))
    return q


def claude(column: str) -> dict:
    """A Claude coding as {key: set of tags}: sonnet_tags, sonnet_rechecked_tags or opus_tags (58 papers)."""
    c = read("claude")
    if column == "opus_tags":
        c = c[c["opus_coded"].eq("True")]
    return {k: split(v) for k, v in c[column].items()}


def claude_fills() -> dict:
    """Claude's full-text classification of the decisions the pipeline left open: {(key, field): label}."""
    return {(k, f): label for k, v in read("claude")["open_decision_fills"].items()
            for f, _, label in (x.partition("=") for x in split(v))}


# ---------- journal type (Figure 6): SCImago categories, not the model ----------

CORE_IS = "Core IS"
CORE_IS_JOURNALS = {"MIS Quarterly", "Information Systems Research", "Information Systems Journal",
                    "Journal of Information Technology", "The Journal of Strategic Information Systems",
                    "Journal of Management Information Systems", "Journal of the Association for Information Systems",
                    "European Journal of Information Systems", "Communications of the Association for Information Systems",
                    "AIS eLibrary"}
IS_PAIR = {"Management Information Systems", "Information Systems and Management"}
# A journal takes the first type it has a category of: specific fields before the broad ones many journals share.
TYPES = {
    "Health & Biomedical Informatics": {"Health Informatics", "Health Information Management", "Biomedical Engineering"},
    "HCI": {"Human-Computer Interaction"},
    "AI & Computer Vision": {"Artificial Intelligence", "Computer Vision and Pattern Recognition"},
    "Sensors & Electronics": {"Instrumentation", "Electrical and Electronic Engineering", "Signal Processing",
                              "Acoustics and Ultrasonics"},
    "Software & CS Applications": {"Software", "Computer Science Applications", "Computer Graphics and Computer-Aided Design"},
    "Networks & Hardware": {"Computer Networks and Communications", "Hardware and Architecture"},
    "Information Science & Data": {"Information Systems", "Information Systems and Management",
                                   "Library and Information Sciences", "Management Information Systems"},
    "General Computer Science": {"Computer Science (miscellaneous)", "Theoretical Computer Science",
                                 "Computational Theory and Mathematics"},
}
NON_COMPUTING = "Non-Computing"
# Journals whose SCImago listing has no category, a wrong match, or a first hit that misses their own field.
BY_JOURNAL = {
    "Journal of the American Society for Information Science and Technology": "Information Science & Data",
    "Journal of the Association for Information Science and Technology": "Information Science & Data",
    "Telecommunications Policy": "Information Science & Data",
    "Big Data & Society": "Information Science & Data",
    "Scientific Data": "Information Science & Data",
    "Data": "Information Science & Data",
    "IEEE Data Descriptions": "Information Science & Data",
    "IEEE Robotics and Automation Letters": "AI & Computer Vision",
    "IEEE Transactions on Visualization and Computer Graphics": "Software & CS Applications",
    "IEEE Engineering in Medicine and Biology Magazine": "Health & Biomedical Informatics",
    "IBM Journal of Research and Development": "General Computer Science",
    "Games: Research and Practice": "HCI",
}


def journal_type(publication: str, categories: str) -> str:
    """Core IS: the AIS Senior Scholars' basket, AIS outlets, and journals SCImago files under both Management
    Information Systems and Information Systems and Management."""
    cats = {re.sub(r"\s*\((Q\d|-)\)$", "", c.strip()) for c in str(categories).split(";") if c.strip()}
    if publication in CORE_IS_JOURNALS or IS_PAIR <= cats:
        return CORE_IS
    if publication in BY_JOURNAL:
        return BY_JOURNAL[publication]
    return next((t for t, members in TYPES.items() if cats & members), NON_COMPUTING)
