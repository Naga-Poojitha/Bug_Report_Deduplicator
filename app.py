
from __future__ import annotations

import difflib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent

REQUIRED_COLUMNS = [
    "bug_id", "module", "reported_on",
    "title", "steps", "reporter_severity",
]

SEVERITY_ORDER = {
    "Critical": 4, "High": 3, "Medium": 2, "Low": 1,
}

DEFAULT_MODEL = "openai/gpt-oss-120b"

st.set_page_config(
    page_title="BugLens | Bug Report Intelligence",
    page_icon="🐞",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. THEME AND CUSTOM STYLING
# ============================================================

def apply_theme(dark_mode: bool):

    if dark_mode:
        colors = {
            "background": "#100D20",
            "surface": "#19152B",
            "surface2": "#241D3B",
            "surface3": "#2C2447",
            "text": "#F7F2FF",
            "muted": "#B9AECF",
            "border": "#3B3156",
            "accent": "#B49AFF",
            "accent_hover": "#9B7BF0",
            "teal": "#83DEC9",
            "pink": "#F2A9D0",
            "red": "#FF8297",
            "orange": "#FFC18A",
            "shadow": "0 10px 30px rgba(0,0,0,0.24)",
            "input": "#211B35",
            "alert": "#2A2242",
        }
        scheme = "dark"

    else:
        colors = {
            "background": "#F8F5FF",
            "surface": "#FFFFFF",
            "surface2": "#F0EAFE",
            "surface3": "#FAF8FF",
            "text": "#302747",
            "muted": "#776D8C",
            "border": "#E8DFF5",
            "accent": "#9575DB",
            "accent_hover": "#805FC8",
            "teal": "#54BFA9",
            "pink": "#E9A3C8",
            "red": "#D85B76",
            "orange": "#D99355",
            "shadow": "0 9px 28px rgba(100,75,145,0.08)",
            "input": "#FFFFFF",
            "alert": "#F3EDFF",
        }
        scheme = "light"

    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {scheme};
            --bg: {colors["background"]};
            --surface: {colors["surface"]};
            --surface2: {colors["surface2"]};
            --surface3: {colors["surface3"]};
            --text: {colors["text"]};
            --muted: {colors["muted"]};
            --border: {colors["border"]};
            --accent: {colors["accent"]};
            --accent-hover: {colors["accent_hover"]};
            --teal: {colors["teal"]};
            --pink: {colors["pink"]};
            --red: {colors["red"]};
            --orange: {colors["orange"]};
            --shadow: {colors["shadow"]};
            --input: {colors["input"]};
            --alert: {colors["alert"]};
        }}

        /* GLOBAL */
        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background: var(--bg) !important;
            color: var(--text) !important;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
        }}

        .block-container {{
            max-width: 1480px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}

        .stApp p, .stApp li, .stApp label,
        .stApp h1, .stApp h2, .stApp h3,
        .stApp h4, .stApp span {{
            color: var(--text);
        }}

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: var(--muted) !important;
        }}

        /* SUBTLE BACKGROUND PARTICLES */
        [data-testid="stAppViewContainer"] {{
            position: relative;
            background-image:
                radial-gradient(circle, rgba(181,151,235,.18) 1.2px, transparent 1.8px),
                radial-gradient(circle, rgba(239,171,207,.16) 1px, transparent 1.8px);
            background-size: 75px 75px, 110px 110px;
            background-position: 0 0, 35px 45px;
            animation: particleDrift 28s linear infinite;
        }}

        @keyframes particleDrift {{
            from {{ background-position: 0 0, 35px 45px; }}
            to {{ background-position: 75px 75px, 145px 155px; }}
        }}

        /* SIDEBAR */
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child {{
            background: var(--surface) !important;
            border-right: 1px solid var(--border);
        }}

        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: var(--text) !important;
        }}

        .sidebar-brand {{
            font-size: 1.85rem;
            font-weight: 900;
            letter-spacing: -1px;
            color: var(--accent) !important;
            display: flex;
            align-items: center;
            gap: 9px;
        }}

        .sidebar-bug {{
            display: inline-block;
            font-size: 1.8rem;
            animation: bugFloat 3s ease-in-out infinite;
            filter: drop-shadow(0 3px 5px rgba(160,120,220,.2));
        }}

        @keyframes bugFloat {{
            0%, 100% {{ transform: translateY(0) rotate(-7deg); }}
            50% {{ transform: translateY(-7px) rotate(7deg); }}
        }}

        .sidebar-caption {{
            font-size: .78rem;
            color: var(--muted) !important;
            margin: 3px 0 20px;
        }}

        [data-testid="stSidebar"] hr {{
            border-color: var(--border);
        }}

        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 7px;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 12px;
            padding: 8px 10px;
            transition: all .25s ease;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: var(--surface2);
            border-color: var(--border);
            transform: translateX(3px);
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label p {{
            font-weight: 650;
        }}

        /* HERO */
        .hero {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(
                120deg, var(--surface2), var(--surface), #F9F2FF
            );
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 34px 36px;
            margin-bottom: 27px;
            box-shadow: var(--shadow);
        }}

        [data-testid="stAppViewContainer"]:has(
            [data-testid="stSidebar"]
        ) .hero {{
            background: linear-gradient(
                120deg, var(--surface2), var(--surface)
            );
        }}

        .hero::before {{
            content: "✦";
            position: absolute;
            right: 145px;
            top: 24px;
            color: var(--pink);
            font-size: 27px;
            animation: sparkle 2.4s ease-in-out infinite;
        }}

        .hero::after {{
            content: "✧";
            position: absolute;
            right: 65px;
            bottom: 25px;
            color: var(--accent);
            font-size: 36px;
            animation: sparkle 3s ease-in-out infinite reverse;
        }}

        @keyframes sparkle {{
            0%, 100% {{ opacity: .35; transform: scale(.8) rotate(0); }}
            50% {{ opacity: 1; transform: scale(1.2) rotate(25deg); }}
        }}

        .hero-label {{
            color: var(--accent) !important;
            font-size: .75rem;
            font-weight: 850;
            letter-spacing: 2px;
            margin-bottom: 12px;
        }}

        .hero-title {{
            color: var(--text) !important;
            font-size: clamp(1.65rem, 3vw, 2.35rem);
            font-weight: 900;
            line-height: 1.2;
            letter-spacing: -1px;
            margin-bottom: 12px;
        }}

        .hero-description {{
            color: var(--muted) !important;
            font-size: .96rem;
            line-height: 1.7;
            max-width: 760px;
            margin: 0;
        }}

        .hero-mascot {{
            position: absolute;
            right: 35px;
            top: 50%;
            transform: translateY(-50%);
            font-size: 76px;
            animation: mascotBob 3.5s ease-in-out infinite;
            filter: drop-shadow(0 8px 10px rgba(130,95,180,.2));
        }}

        @keyframes mascotBob {{
            0%, 100% {{ transform: translateY(-50%) rotate(-5deg); }}
            50% {{ transform: translateY(calc(-50% - 10px)) rotate(5deg); }}
        }}

        /* SECTION HEADINGS */
        .section-heading {{
            color: var(--text) !important;
            font-size: 1.22rem;
            font-weight: 850;
            letter-spacing: -.35px;
            margin-top: 20px;
            margin-bottom: 5px;
        }}

        .section-description {{
            color: var(--muted) !important;
            font-size: .88rem;
            line-height: 1.55;
            margin-bottom: 16px;
        }}

        /* CUSTOM KPI CARDS */
        .info-card {{
            position: relative;
            overflow: hidden;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 19px;
            padding: 20px;
            box-shadow: var(--shadow);
            min-height: 145px;
            transition: transform .3s ease, box-shadow .3s ease,
                        border-color .3s ease;
            animation: cardEnter .55s ease both;
        }}

        .info-card:hover {{
            transform: translateY(-6px);
            border-color: var(--accent);
            box-shadow: 0 14px 32px rgba(145,117,205,.17);
        }}

        .info-card::after {{
            content: "";
            position: absolute;
            width: 85px;
            height: 85px;
            right: -32px;
            bottom: -37px;
            border-radius: 50%;
            background: var(--surface2);
            opacity: .9;
        }}

        @keyframes cardEnter {{
            from {{ opacity: 0; transform: translateY(12px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        .info-card-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
        }}

        .info-card-title {{
            color: var(--muted) !important;
            font-size: .83rem;
            font-weight: 700;
            margin-bottom: 12px;
        }}

        .info-card-icon {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 12px;
            background: var(--surface2);
            font-size: 19px;
        }}

        .info-card-value {{
            color: var(--text) !important;
            font-size: 2rem;
            font-weight: 900;
            line-height: 1.1;
            animation: numberAppear .8s ease both;
        }}

        @keyframes numberAppear {{
            from {{ opacity: 0; transform: scale(.85); }}
            to {{ opacity: 1; transform: scale(1); }}
        }}

        .info-card-subtitle {{
            color: var(--muted) !important;
            font-size: .76rem;
            margin-top: 9px;
        }}

        /* STREAMLIT METRICS */
        [data-testid="stMetric"] {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            border-radius: 16px;
            padding: 19px 21px;
            box-shadow: var(--shadow);
            transition: transform .25s ease, box-shadow .25s ease;
        }}

        [data-testid="stMetric"]:hover {{
            transform: translateY(-4px);
            box-shadow: 0 12px 25px rgba(145,117,205,.15);
        }}

        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {{
            color: var(--muted) !important;
        }}

        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div {{
            color: var(--text) !important;
            font-weight: 850;
            animation: numberAppear .7s ease both;
        }}

        /* BUTTONS */
        .stButton > button,
        .stDownloadButton > button {{
            background: var(--accent) !important;
            color: white !important;
            border: 1px solid var(--accent) !important;
            border-radius: 12px !important;
            min-height: 43px;
            padding: .55rem 1.15rem;
            font-weight: 750 !important;
            transition: all .25s ease;
            box-shadow: 0 4px 13px rgba(149,117,219,.2);
        }}

        .stButton > button p,
        .stDownloadButton > button p,
        .stButton > button span,
        .stDownloadButton > button span {{
            color: white !important;
            font-weight: 750 !important;
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            background: var(--accent-hover) !important;
            border-color: var(--accent-hover) !important;
            transform: translateY(-3px);
            box-shadow: 0 0 20px rgba(170,140,235,.38);
        }}

        .stButton > button:active {{
            transform: scale(.98);
        }}

        /* INPUTS */
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div,
        [data-baseweb="select"] > div {{
            background: var(--input) !important;
            border: 1px solid var(--border) !important;
            border-radius: 11px !important;
        }}

        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea,
        [data-baseweb="select"] input {{
            background: transparent !important;
            color: var(--text) !important;
            -webkit-text-fill-color: var(--text) !important;
        }}

        [data-baseweb="select"] span {{
            color: var(--text) !important;
        }}

        [data-baseweb="select"] svg {{
            fill: var(--muted) !important;
        }}

        [data-baseweb="popover"],
        [data-baseweb="menu"] {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
        }}

        [data-baseweb="menu"] li {{
            color: var(--text) !important;
        }}

        [data-baseweb="menu"] li:hover {{
            background: var(--surface2) !important;
        }}

        [data-baseweb="tag"] {{
            background: var(--surface2) !important;
            border: 1px solid var(--border) !important;
        }}

        [data-baseweb="tag"] span {{
            color: var(--text) !important;
        }}

        /* FILE UPLOADER */
        [data-testid="stFileUploader"] {{
            background: var(--surface) !important;
            border: 1.5px dashed var(--accent) !important;
            border-radius: 17px !important;
            padding: 15px !important;
            transition: border-color .25s ease, box-shadow .25s ease;
        }}

        [data-testid="stFileUploader"]:hover {{
            border-color: var(--pink) !important;
            box-shadow: 0 0 16px rgba(190,150,230,.13);
        }}

        [data-testid="stFileUploader"] section {{
            background: var(--surface) !important;
        }}

        [data-testid="stFileUploader"] p,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] small {{
            color: var(--text) !important;
        }}

        [data-testid="stFileUploader"] button {{
            background: var(--surface2) !important;
            color: var(--accent) !important;
            border: 1px solid var(--border) !important;
            border-radius: 9px !important;
        }}

        [data-testid="stFileUploader"] button span {{
            color: var(--accent) !important;
        }}

        /* ALERTS */
        [data-testid="stAlert"] {{
            border-radius: 13px !important;
            border: 1px solid var(--border) !important;
        }}

        [data-testid="stAlert"] {{
            background-color: var(--surface2) !important;
            border: 1px solid var(--border) !important;
            border-radius: 13px !important;
        }}

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div {{
            color: var(--text) !important;
            opacity: 1 !important;
        }}

        /* DATA TABLES */
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {{
            border: 1px solid var(--border) !important;
            border-radius: 13px !important;
            overflow: hidden;
            background: var(--surface) !important;
        }}

        /* EXPANDERS */
        [data-testid="stExpander"] {{
            background: var(--surface) !important;
            border: 1px solid var(--border) !important;
            border-radius: 13px !important;
            overflow: hidden;
            transition: border-color .2s ease;
        }}

        [data-testid="stExpander"]:hover {{
            border-color: var(--accent) !important;
        }}

        [data-testid="stExpander"] summary {{
            background: var(--surface) !important;
        }}

        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span {{
            color: var(--text) !important;
            font-weight: 650;
        }}

        [data-testid="stExpander"] summary:hover {{
            background: var(--surface2) !important;
        }}

        /* TABS */
        [data-testid="stTabs"] button {{
            color: var(--muted) !important;
            font-weight: 650;
        }}

        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: var(--accent) !important;
            border-bottom-color: var(--accent) !important;
        }}

        /* SLIDER / TOGGLE */
        [data-testid="stSlider"] label,
        [data-testid="stToggle"] label {{
            color: var(--text) !important;
        }}

        [data-testid="stSlider"] [role="slider"] {{
            border-color: var(--accent) !important;
        }}

        /* FOOTER */
        .footer-text {{
            color: var(--muted) !important;
            font-size: .78rem;
            text-align: center;
            padding: 25px 0 8px;
        }}

        .footer-heart {{
            color: var(--pink) !important;
        }}

        /* REDUCED MOTION ACCESSIBILITY */
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation: none !important;
                transition: none !important;
                scroll-behavior: auto !important;
            }}
        }}

        /* SMALL SCREENS */
        @media (max-width: 700px) {{
            .hero {{
                padding: 25px 22px;
            }}
            .hero-mascot {{
                display: none;
            }}
            .hero::before {{
                right: 25px;
            }}
            .hero-title {{
                font-size: 1.65rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 3. API AND PROMPT FUNCTIONS
# ============================================================

def load_prompt(filename: str, fallback: str) -> str:
    path = APP_DIR / "prompts" / filename
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return fallback


def get_api_key() -> str | None:
    try:
        key = st.secrets.get("GROQ_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def get_model() -> str:
    try:
        return str(st.secrets.get("GROQ_MODEL", DEFAULT_MODEL))
    except Exception:
        return DEFAULT_MODEL


def get_client() -> Groq:
    key = get_api_key()
    if not key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY to "
            ".streamlit/secrets.toml."
        )
    return Groq(api_key=key)


def clean_json_response(response_text: str) -> dict:
    response_text = response_text.strip()
    response_text = re.sub(
        r"^```(?:json)?\s*", "", response_text,
        flags=re.IGNORECASE,
    )
    response_text = re.sub(r"\s*```$", "", response_text)

    start = response_text.find("{")
    end = response_text.rfind("}")

    if start < 0 or end < start:
        raise ValueError("The AI response did not contain valid JSON.")

    return json.loads(response_text[start:end + 1])


def call_groq_json(
    client: Groq,
    model: str,
    system_prompt: str,
    user_payload: dict,
) -> dict:

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content or ""
    return clean_json_response(content)


# ============================================================
# 4. CSV VALIDATION
# ============================================================

def validate_csv(uploaded_file):

    try:
        data = pd.read_csv(uploaded_file)
    except Exception as exc:
        return None, f"Could not read this CSV: {exc}"

    if data.empty:
        return None, "The uploaded CSV is empty."

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing:
        return None, "Missing required columns: " + ", ".join(missing)

    data = data[REQUIRED_COLUMNS].copy()

    for col in [
        "bug_id", "module", "title", "steps", "reporter_severity"
    ]:
        data[col] = data[col].fillna("").astype(str).str.strip()

    data["reported_on"] = data["reported_on"].fillna("").astype(str)

    if (data["bug_id"] == "").any():
        return None, "Every row must have a bug_id."

    if data["bug_id"].duplicated().any():
        duplicates = data.loc[
            data["bug_id"].duplicated(), "bug_id"
        ].tolist()
        return None, (
            "bug_id values must be unique. Repeated IDs: "
            + ", ".join(duplicates[:10])
        )

    if (data["module"] == "").any() or (data["title"] == "").any():
        return None, "Module and title cannot contain blank values."

    return data, None


# ============================================================
# 5. PYTHON DUPLICATE CANDIDATE GENERATION
# ============================================================

def build_candidate_pairs(
    data: pd.DataFrame,
    threshold: float,
    max_pairs: int = 250,
) -> list[dict]:

    candidates = []

    for module, group in data.groupby("module", dropna=False):
        records = group.to_dict("records")

        for i in range(len(records)):
            for j in range(i + 1, len(records)):

                title_score = difflib.SequenceMatcher(
                    None,
                    records[i]["title"].lower(),
                    records[j]["title"].lower(),
                ).ratio()

                if title_score >= threshold:
                    candidates.append({
                        "bug_id_1": records[i]["bug_id"],
                        "bug_id_2": records[j]["bug_id"],
                        "module": str(module),
                        "title_1": records[i]["title"],
                        "title_2": records[j]["title"],
                        "steps_1": records[i]["steps"][:700],
                        "steps_2": records[j]["steps"][:700],
                        "similarity": round(title_score, 3),
                    })

    candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )
    return candidates[:max_pairs]


# ============================================================
# 6. DUPLICATE GROUP MANAGEMENT
# ============================================================

class UnionFind:

    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def confirm_duplicates(
    client: Groq,
    model: str,
    candidates: list[dict],
) -> list[dict]:

    if not candidates:
        return []

    prompt = load_prompt(
        "duplicate_detection.txt",
        (
            "For each pair decide if both reports describe the same "
            "underlying defect. Return JSON with a decisions list. "
            "Each decision must contain bug_id_1, bug_id_2, "
            "is_duplicate and reason."
        ),
    )

    confirmed = []

    for start in range(0, len(candidates), 8):
        batch = candidates[start:start + 8]

        result = call_groq_json(
            client, model, prompt, {"pairs": batch}
        )

        decisions = result.get("decisions", [])

        if not isinstance(decisions, list):
            raise ValueError(
                "Duplicate detection JSON must contain a decisions list."
            )

        allowed = {
            (p["bug_id_1"], p["bug_id_2"]): p for p in batch
        }

        for decision in decisions:
            if not isinstance(decision, dict):
                continue

            a = str(decision.get("bug_id_1", ""))
            b = str(decision.get("bug_id_2", ""))

            pair = allowed.get((a, b)) or allowed.get((b, a))

            if pair and decision.get("is_duplicate") is True:
                confirmed.append({
                    "bug_id_1": a,
                    "bug_id_2": b,
                    "module": pair["module"],
                    "is_duplicate": True,
                    "reason": str(
                        decision.get(
                            "reason",
                            "AI identified the same underlying issue.",
                        )
                    )[:500],
                })

    return confirmed


def create_groups(
    data: pd.DataFrame,
    confirmed: list[dict],
) -> list[list[str]]:

    module_by_id = data.set_index("bug_id")["module"].to_dict()
    uf = UnionFind()

    for item in confirmed:
        a, b = item["bug_id_1"], item["bug_id_2"]

        if (
            a in module_by_id
            and b in module_by_id
            and module_by_id[a] == module_by_id[b]
        ):
            uf.union(a, b)

    grouped = defaultdict(list)

    for bug_id in data["bug_id"]:
        grouped[uf.find(bug_id)].append(bug_id)

    return [
        members for members in grouped.values()
        if len(members) > 1
    ]


# ============================================================
# 7. AI SEVERITY AND DEVELOPER SUMMARIES
# ============================================================

def enrich_unique_bugs(
    client: Groq,
    model: str,
    data: pd.DataFrame,
    groups: list[list[str]],
) -> pd.DataFrame:

    id_to_group = {}

    for index, members in enumerate(groups, start=1):
        for bug_id in members:
            id_to_group[bug_id] = f"DUP-{index:03d}"

    drop_ids = set()

    for members in groups:
        representative = members[0]
        drop_ids.update(members[1:])
        id_to_group[representative] = ", ".join(members)

    unique = data.loc[~data["bug_id"].isin(drop_ids)].copy()

    unique["duplicate_group"] = unique["bug_id"].map(
        lambda bug_id: id_to_group.get(bug_id, "Unique")
    )

    unique["ai_severity"] = ""
    unique["severity_reason"] = ""
    unique["developer_summary"] = ""

    severity_prompt = load_prompt(
        "severity_assignment.txt",
        (
            "Assess software bug severity from impact and reproducibility. "
            "Return JSON with a bugs list containing bug_id, severity "
            "(Low, Medium, High, Critical) and justification."
        ),
    )

    summary_prompt = load_prompt(
        "bug_summary.txt",
        (
            "Write a concise developer-ready summary with observed issue, "
            "reproduction context and expected investigation. "
            "Return JSON with a bugs list containing bug_id and summary."
        ),
    )

    records = unique.to_dict("records")

    for start in range(0, len(records), 8):
        batch = records[start:start + 8]

        severity_result = call_groq_json(
            client, model, severity_prompt, {"bugs": batch}
        )

        severity_items = severity_result.get("bugs", [])
        severity_map = {}

        for item in severity_items if isinstance(severity_items, list) else []:
            if isinstance(item, dict) and item.get("bug_id"):
                severity_map[str(item["bug_id"])] = item

        summary_result = call_groq_json(
            client, model, summary_prompt, {"bugs": batch}
        )

        summary_items = summary_result.get("bugs", [])
        summary_map = {}

        for item in summary_items if isinstance(summary_items, list) else []:
            if isinstance(item, dict) and item.get("bug_id"):
                summary_map[str(item["bug_id"])] = item

        for record in batch:
            bug_id = record["bug_id"]
            severity_item = severity_map.get(bug_id, {})

            severity = str(
                severity_item.get("severity", "Medium")
            ).title()

            if severity not in SEVERITY_ORDER:
                severity = "Medium"

            mask = unique["bug_id"] == bug_id

            unique.loc[mask, "ai_severity"] = severity
            unique.loc[mask, "severity_reason"] = str(
                severity_item.get(
                    "justification",
                    "AI did not provide a justification.",
                )
            )[:500]

            unique.loc[mask, "developer_summary"] = str(
                summary_map.get(bug_id, {}).get(
                    "summary",
                    "Summary unavailable; review the original report.",
                )
            )[:1000]

    unique["_priority"] = np.where(
        unique["ai_severity"].isin(SEVERITY_ORDER),
        unique["ai_severity"].map(SEVERITY_ORDER),
        0,
    )

    unique = unique.sort_values(
        by=["_priority", "reported_on"],
        ascending=[False, True],
    ).drop(columns=["_priority"])

    return unique.reset_index(drop=True)


# ============================================================
# 8. DASHBOARD DISPLAY HELPERS
# ============================================================

def section_heading(title: str, description: str = ""):
    st.markdown(
        f"""
        <div class="section-heading">{title}</div>
        <div class="section-description">{description}</div>
        """,
        unsafe_allow_html=True,
    )


def info_card(
    title: str,
    value,
    subtitle: str = "",
    icon: str = "✨",
):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-top">
                <div class="info-card-title">{title}</div>
                <div class="info-card-icon">{icon}</div>
            </div>
            <div class="info-card-value">{value}</div>
            <div class="info-card-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. OVERVIEW PAGE
# ============================================================

def show_overview(data, results):

    section_heading(
        "✦ Dashboard Overview",
        "A quick view of your bug reports and analysis results.",
    )

    total_reports = len(data)
    modules = data["module"].nunique()
    critical_reported = int(
        (data["reporter_severity"].str.lower() == "critical").sum()
    )

    if results:
        unique = results["unique"]
        groups = results["groups"]
        duplicate_reports = sum(len(group) - 1 for group in groups)

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            info_card(
                "Total Reports", total_reports,
                "Uploaded reports", "📋"
            )

        with c2:
            info_card(
                "Unique Bugs", len(unique),
                "After deduplication", "💎"
            )

        with c3:
            info_card(
                "Duplicate Groups", len(groups),
                "AI-confirmed groups", "🔗"
            )

        with c4:
            info_card(
                "Duplicate Reports", duplicate_reports,
                "Additional matching reports", "🧩"
            )

        st.write("")
        left, right = st.columns(2)

        with left:
            section_heading(
                "💜 AI Severity Distribution",
                "Severity assigned to unique bug reports.",
            )

            severity_counts = (
                unique["ai_severity"]
                .value_counts()
                .reindex(
                    ["Critical", "High", "Medium", "Low"],
                    fill_value=0,
                )
            )
            st.bar_chart(severity_counts)

        with right:
            section_heading(
                "🪻 Module Distribution",
                "Number of reports received from each module.",
            )
            st.bar_chart(data["module"].value_counts())

    else:
        c1, c2, c3 = st.columns(3)

        with c1:
            info_card(
                "Total Reports", total_reports,
                "Uploaded reports", "📋"
            )

        with c2:
            info_card(
                "Modules", modules,
                "Different application modules", "🧩"
            )

        with c3:
            info_card(
                "Critical Reports", critical_reported,
                "Original reporter severity", "🚨"
            )

        st.info(
            "Your CSV is ready. Run the analysis to view duplicate "
            "groups, AI severity and prioritised bugs."
        )

    section_heading(
        "📄 Uploaded Data Preview",
        "Review your original reports before processing.",
    )

    st.dataframe(
        data.head(15),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 10. DUPLICATE GROUPS PAGE
# ============================================================

def show_duplicate_groups(data, results):

    section_heading(
        "🔗 Duplicate Groups",
        "Explore AI-confirmed duplicate reports and their explanations.",
    )

    if not results:
        st.info("Run the analysis first to view duplicate groups.")
        return

    groups = results["groups"]
    confirmed = results["confirmed"]
    original = results["original"]

    if not groups:
        st.success("No duplicate groups were confirmed.")
        return

    st.write(f"**{len(groups)} duplicate groups found.**")

    for number, members in enumerate(groups, start=1):
        with st.expander(
            f"🧩 Duplicate Group {number:03d} · {len(members)} reports",
            expanded=(number == 1),
        ):

            group_data = original.loc[
                original["bug_id"].isin(members),
                [
                    "bug_id", "module", "title",
                    "reporter_severity", "steps",
                ],
            ]

            st.dataframe(
                group_data,
                use_container_width=True,
                hide_index=True,
            )

            reasons = [
                item["reason"]
                for item in confirmed
                if (
                    item["bug_id_1"] in members
                    and item["bug_id_2"] in members
                )
                or (
                    item["bug_id_2"] in members
                    and item["bug_id_1"] in members
                )
            ]

            st.markdown("**✨ AI Explanation**")

            if reasons:
                for reason in dict.fromkeys(reasons):
                    st.write(reason)
            else:
                st.caption(
                    "No explanation was returned for this group."
                )


# ============================================================
# 11. PRIORITISED BUGS PAGE
# ============================================================

def show_prioritised_bugs(results):

    section_heading(
        "🎯 Prioritised Bugs",
        "Review unique bugs ranked using AI-assigned severity.",
    )

    if not results:
        st.info("Run the analysis first to view prioritised bugs.")
        return

    unique = results["unique"].copy()

    severity_filter = st.multiselect(
        "Filter by AI severity",
        options=["Critical", "High", "Medium", "Low"],
        default=["Critical", "High", "Medium", "Low"],
    )

    module_options = sorted(unique["module"].unique().tolist())

    selected_modules = st.multiselect(
        "Filter by module",
        options=module_options,
        default=module_options,
    )

    filtered = unique[
        unique["ai_severity"].isin(severity_filter)
        & unique["module"].isin(selected_modules)
    ].copy()

    st.caption(
        f"Showing {len(filtered)} of {len(unique)} unique bugs."
    )

    display_columns = [
        "bug_id", "module", "title",
        "reporter_severity", "ai_severity",
        "severity_reason", "developer_summary",
        "duplicate_group",
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="⬇️ Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="prioritised_unique_bugs.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "Original reporter severity is preserved. AI severity is an "
        "additional recommendation and should be reviewed by developers."
    )


# ============================================================
# 12. ANALYTICS PAGE
# ============================================================

def show_analytics(data, results):

    section_heading(
        "📊 Analytics",
        "Understand bug trends, severity and module-level distribution.",
    )

    left, right = st.columns(2)

    with left:
        section_heading("🪻 Reports by Module")
        st.bar_chart(data["module"].value_counts())

    with right:
        section_heading("🌸 Original Reporter Severity")
        st.bar_chart(data["reporter_severity"].value_counts())

    if results:
        unique = results["unique"]

        st.divider()
        section_heading("💜 AI Severity Analysis")

        severity_counts = (
            unique["ai_severity"]
            .value_counts()
            .reindex(
                ["Critical", "High", "Medium", "Low"],
                fill_value=0,
            )
        )

        st.bar_chart(severity_counts)

        st.write("**Severity Summary**")

        st.dataframe(
            severity_counts.rename("Bug Count").reset_index().rename(
            columns={"index": "AI Severity"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "Run the AI analysis to see the AI severity analytics."
        )


# ============================================================
# 13. MAIN APPLICATION
# ============================================================

def main():

    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False

    apply_theme(st.session_state["dark_mode"])

    # SIDEBAR
    with st.sidebar:

        st.markdown(
            """
            <div class="sidebar-brand">
                <span class="sidebar-bug">🐞</span> BugLens
            </div>
            <div class="sidebar-caption">
                Bug Report Intelligence Platform
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.toggle("Dark Mode", key="dark_mode")

        st.divider()

        st.markdown("### 🧭 Navigation")

        page_options = {
            "🏠 Overview": "Overview",
            "📊 Analytics": "Analytics",
            "🔗 Duplicate Groups": "Duplicate Groups",
            "🎯 Prioritised Bugs": "Prioritised Bugs",
        }

        selected_page = st.radio(
            "Navigate",
            list(page_options.keys()),
            label_visibility="collapsed",
        )

        page = page_options[selected_page]

        st.divider()

        st.markdown("### ✨ AI Configuration")

        model = st.text_input(
            "Groq Model ID",
            value=get_model(),
        )

        threshold = st.slider(
            "Title Similarity Threshold",
            min_value=0.50,
            max_value=0.95,
            value=0.72,
            step=0.01,
        )

        st.caption(
            "Python generates candidate pairs. Groq AI verifies "
            "potential duplicates."
        )

        st.divider()

        st.caption("BugLens · AI-42 Generative AI Project")

    # Reapply theme after toggle state changes.
    apply_theme(st.session_state["dark_mode"])

    # MAIN HERO
    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">
                ✨ AI-POWERED BUG MANAGEMENT
            </div>
            <div class="hero-title">
                Bug Report Deduplicator & Prioritizer
            </div>
            <div class="hero-description">
                Find duplicate issues, understand bug severity and
                generate developer-ready summaries using Python and AI.
            </div>
            <div class="hero-mascot">🐞</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # UPLOAD SECTION
    section_heading(
        "📂 Import Bug Reports",
        "Upload your CSV file or use the included sample dataset.",
    )

    uploaded = st.file_uploader(
        "Choose a bug report CSV file",
        type=["csv"],
        help=(
            "Required columns: bug_id, module, reported_on, "
            "title, steps, reporter_severity."
        ),
    )

    sample_path = APP_DIR / "data" / "bug_reports.csv"

    upload_col, sample_col = st.columns([3, 1])

    with sample_col:
        use_sample = st.button(
            "🧪 Load Sample Data",
            use_container_width=True,
        )

    if use_sample:
        st.session_state["sample_mode"] = True

    if uploaded is not None:
        st.session_state["sample_mode"] = False

        data, error = validate_csv(uploaded)

    elif (
        st.session_state.get("sample_mode", False)
        and sample_path.exists()
    ):
        with sample_path.open("rb") as sample_file:
            data, error = validate_csv(sample_file)

    else:
        data = None
        error = None

    # Stop if no valid data is available.
    if data is None:

        if error:
            st.markdown(
                f'<div class="buglens-alert buglens-alert-error">{error}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="buglens-alert buglens-alert-info">'
                'Upload a CSV file or select Load Sample Data to begin.'
                '</div>',
                unsafe_allow_html=True,
            )

        st.stop()

        st.markdown(
            """
            <div class="footer-text">
                🐞 BugLens · Intelligent bug analysis and prioritisation
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if error:
        st.session_state.pop("results", None)   
        st.session_state.pop("data_signature", None)
        st.markdown(
            f'<div class="buglens-alert buglens-alert-error">{error}</div>',
            unsafe_allow_html=True,
        )
        return

    st.success(f"Successfully loaded {len(data)} bug reports.")

    # CLEAR RESULTS WHEN DATA CHANGES
    data_signature = str(
        pd.util.hash_pandas_object(data, index=True).sum()
    )

    if st.session_state.get("data_signature") != data_signature:
        st.session_state["data_signature"] = data_signature
        st.session_state.pop("results", None)

    # ANALYSIS ACTION
    analysis_col, info_col = st.columns([1, 2])

    with analysis_col:
        run_analysis = st.button(
            "✨ Run AI Analysis",
            type="primary",
            use_container_width=True,
        )

    with info_col:
        st.caption(
            "Different modules are never compared or grouped as duplicates."
        )

    if run_analysis:
        try:
            client = get_client()

            progress = st.progress(0)
            status = st.empty()

            status.info(
                "Step 1/4 · Finding candidate pairs using Python..."
            )

            candidates = build_candidate_pairs(data, threshold)
            progress.progress(25)

            status.info(
                "Step 2/4 · Verifying candidates with Groq AI..."
            )

            confirmed = confirm_duplicates(
                client, model, candidates
            )
            progress.progress(55)

            status.info(
                "Step 3/4 · Creating duplicate groups..."
            )

            groups = create_groups(data, confirmed)
            progress.progress(75)

            status.info(
                "Step 4/4 · Assigning severity and generating summaries..."
            )

            unique = enrich_unique_bugs(
                client, model, data, groups
            )
            progress.progress(100)

            st.session_state["results"] = {
                "confirmed": confirmed,
                "groups": groups,
                "unique": unique,
                "original": data.copy(),
            }

            status.success("✨ Analysis completed successfully!")

            st.success(
                f"Found {len(groups)} duplicate groups and "
                f"{len(unique)} unique bugs."
            )

        except Exception as exc:
            st.error(f"Analysis could not be completed: {exc}")
            st.caption(
                "Check your API key, model ID, internet connection "
                "and Groq account limits."
            )

    # DISPLAY SELECTED PAGE
    results = st.session_state.get("results")

    st.divider()

    if page == "Overview":
        show_overview(data, results)

    elif page == "Analytics":
        show_analytics(data, results)

    elif page == "Duplicate Groups":
        show_duplicate_groups(data, results)

    elif page == "Prioritised Bugs":
        show_prioritised_bugs(results)

    st.markdown(
        """
        <div class="footer-text">
            Made with <span class="footer-heart">♡</span>
            using Python, Streamlit and Groq AI · BugLens
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
