# -*- coding: utf-8 -*-
"""
matcher_core.py
───────────────
Pure-logic module – importable by the Flask app.
No !pip installs, no hardcoded paths, no sys.exit().
"""

import re
import csv
import fitz          # PyMuPDF
import spacy
import os
import pandas as pd
from gliner import GLiNER
from collections import defaultdict

# ── Score / Weight constants ────────────────────────────────────────────────
GLINER_THRESHOLD = 0.4
SCORE_DIRECT     = 1.0
SCORE_DOMAIN     = 0.6
SCORE_TYPE       = 0.3
SECTION_WEIGHTS  = {"experience": 0.5, "projects": 0.3, "skills": 0.2, "background": 0.1}

# ── Model loading (done once at import time) ─────────────────────────────────
print("[matcher_core] Loading GLiNER & spaCy models…")
_model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
_nlp   = spacy.load("en_core_web_sm")
print("[matcher_core] Models ready.\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Load Ontology
# ═══════════════════════════════════════════════════════════════════════════════
def load_ontology(csv_path: str):
    skill_to_domain = {}
    skill_to_type   = {}
    domain_to_type  = defaultdict(set)

    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            skill  = row["skill"].strip().lower()
            domain = row["domain"].strip()
            stype  = row["type"].strip()
            skill_to_domain[skill] = domain
            skill_to_type[skill]   = stype
            domain_to_type[domain].add(stype)

    return skill_to_domain, skill_to_type, domain_to_type


# ═══════════════════════════════════════════════════════════════════════════════
# 1.5. Demographic Data Loading
# ═══════════════════════════════════════════════════════════════════════════════
_BASE = os.path.dirname(os.path.abspath(__file__))
CITIES_CSV      = os.path.join(_BASE, "upd_indian_cities.csv")
UNIS_CSV        = os.path.join(_BASE, "upd_top_200_universities.csv")

CITY_ALIASES = {
    "bangalore": "bengaluru", "gurgaon": "gurugram", "bombay": "mumbai",
    "calcutta": "kolkata", "madras": "chennai", "poona": "pune",
    "trivandrum": "thiruvananthapuram", "mysuru": "mysore", "mangaluru": "mangalore"
}

def normalize_city(city_name):
    c = str(city_name).lower().strip()
    return CITY_ALIASES.get(c, c)

def generate_university_aliases(raw_name):
    aliases = set()
    raw_name = str(raw_name).lower().strip()
    aliases.add(raw_name)
    if "-" in raw_name:
        parts = [p.strip() for p in raw_name.split("-")]
        for p in parts: aliases.add(p)
        if len(parts) == 2:
            left_words = parts[0].split()
            if len(left_words) > 1:
                city = " ".join(left_words[1:])
                aliases.add(f"{parts[1]} {city}")
                aliases.add(f"{parts[1]}, {city}")
    if "," in raw_name:
        aliases.add(raw_name.split(",")[0].strip())
    return aliases

TOP_UNIVERSITIES_DB = set()
try:
    uni_df = pd.read_csv(UNIS_CSV)
    for uni_name in uni_df['name']:
        TOP_UNIVERSITIES_DB.update(generate_university_aliases(uni_name))
except Exception:
    pass

CITY_TO_STATE_DB = {}
try:
    loc_df = pd.read_csv(CITIES_CSV)
    CITY_TO_STATE_DB = dict(zip(
        loc_df['city'].astype(str).str.lower().str.strip(),
        loc_df['state'].astype(str).str.lower().str.strip()
    ))
    for legacy, official in CITY_ALIASES.items():
        if official in CITY_TO_STATE_DB:
            CITY_TO_STATE_DB[legacy] = CITY_TO_STATE_DB[official]
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _normalize(text: str) -> str:
    return text.lower().strip()


def _normalize_entity(raw: str) -> str:
    if raw.isupper() or len(raw) <= 3:
        return raw.upper()
    doc    = _nlp(raw.strip())
    tokens = []
    for t in doc:
        if t.is_stop or t.is_punct or t.is_space:
            continue
        tokens.append(t.text if t.pos_ == "PROPN" else t.lemma_.lower())
    return " ".join(tokens).title() if tokens else raw.title()


def _ontology_lookup(skill_norm: str, skill_to_domain: dict, skill_to_type: dict):
    if skill_norm in skill_to_domain:
        return skill_to_domain[skill_norm], skill_to_type[skill_norm]
    for csv_skill in skill_to_domain:
        pat_csv  = r'\b' + re.escape(csv_skill)  + r'\b'
        pat_norm = r'\b' + re.escape(skill_norm) + r'\b'
        if re.search(pat_csv, skill_norm) or re.search(pat_norm, csv_skill):
            return skill_to_domain[csv_skill], skill_to_type[csv_skill]
    return None, None


def _is_direct_match(a: str, b: str) -> bool:
    if a == b:
        return True
    return bool(
        re.search(r'\b' + re.escape(a) + r'\b', b) or
        re.search(r'\b' + re.escape(b) + r'\b', a)
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. JD Parser  (accepts raw text string, not a file path)
# ═══════════════════════════════════════════════════════════════════════════════
def _parse_jd_text(raw_text: str) -> dict:
    sections = {"required": "", "preferred": "", "background": ""}
    current  = "background"

    for line in raw_text.splitlines():
        stripped   = line.strip()
        clean_line = stripped.lower()
        if not clean_line:
            continue

        if re.search(
            r"(minimum|basic|required|what we are looking for|key)\s+qualifications?"
            r"|technical\s+skills|what\s+we\s+are\s+looking\s+for",
            clean_line,
        ):
            current = "required"
            after   = re.split(r"[:–-]", stripped, maxsplit=1)
            if len(after) > 1 and after[1].strip():
                sections[current] += after[1].strip() + " "
            continue

        elif re.search(
            r"(preferred|desired|additional|plus|nice to have|bonus points?)\s+qualifications?"
            r"|good\s+to\s+have",
            clean_line,
        ):
            current = "preferred"
            after   = re.split(r"[:–-]", stripped, maxsplit=1)
            if len(after) > 1 and after[1].strip():
                sections[current] += after[1].strip() + " "
            continue

        if current:
            sections[current] += stripped + " "

    return sections


def extract_jd_skills(jd_text: str, ontology_path: str) -> dict:
    """
    jd_text: raw JD text (string)
    Returns: {"required": {...}, "preferred": {...}}
    """
    sections_text              = _parse_jd_text(jd_text)
    skill_to_domain, skill_to_type, _ = load_ontology(ontology_path)

    labels = [
        "programming language", "software system", "technical field",
        "cloud platform", "development environment", "machine learning concept",
        "devops tool", "operating system", "version control system",
        "containerization technology", "orchestration tool", "monitoring tool",
        "scripting language", "cloud provider", "database", "networking concept",
        "ci/cd tool", "infrastructure as code", "city", "pedigree requirement"
    ]

    results = {"required": {}, "preferred": {}, "background": {}}
    jd_demographics = {"cities": set(), "requires_top_university": False}
    pedigree_keywords = r"(top university|premier institute|tier 1|esteemed university|reputed institute|prestigious institute)"

    for sec_name, text_content in sections_text.items():
        if not text_content.strip():
            continue

        if re.search(pedigree_keywords, text_content.lower()):
            jd_demographics["requires_top_university"] = True

        entities = _model.predict_entities(text_content, labels, threshold=GLINER_THRESHOLD)
        seen     = set()

        for ent in entities:
            raw  = ent["text"].strip()
            norm = _normalize(raw)
            label = ent["label"].lower()

            if label == "city":
                jd_demographics["cities"].add(raw.title())
                continue
            elif label == "pedigree requirement":
                jd_demographics["requires_top_university"] = True
                continue
            if norm in seen:
                continue
            seen.add(norm)

            doc = _nlp(raw)
            if not any(t.pos_ in {"PROPN", "NOUN", "VERB", "ADJ"} for t in doc):
                continue

            domain, stype = _ontology_lookup(norm, skill_to_domain, skill_to_type)
            if domain is None:
                continue

            results[sec_name][norm] = {
                "display": _normalize_entity(raw),
                "domain" : domain,
                "type"   : stype,
            }

        keys = list(results[sec_name].keys())
        results[sec_name] = {
            k: v for k, v in results[sec_name].items()
            if not any(k != k2 and k in k2 for k2 in keys)
        }

    return results, jd_demographics


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Resume Parser  (accepts a bytes object or file path)
# ═══════════════════════════════════════════════════════════════════════════════
RESUME_STOP_SKILLS = {
    "skill", "skills", "doc", "docx", "pdf", "page", "resume", "curriculum",
    "vitae", "experience", "project", "university", "college", "email", "phone",
    "link", "github", "linkedin", "year", "month", "user", "application",
    "system", "client",
}


def _parse_resume_pdf(pdf_source) -> dict:
    """pdf_source: file path (str) OR bytes."""
    sections = {"experience": "", "projects": "", "skills": "", "background": ""}
    current  = "background"

    if isinstance(pdf_source, (str,)):
        doc = fitz.open(pdf_source)
    else:
        doc = fitz.open(stream=pdf_source, filetype="pdf")

    for page in doc:
        blocks = page.get_text("blocks")
        blocks.sort(key=lambda b: (b[1], b[0]))
        for b in blocks:
            for line in b[4].split("\n"):
                cl = line.strip().lower()
                if not cl:
                    continue
                if re.match(r"^(work\s*)?experience\s*$", cl):
                    current = "experience"; continue
                elif re.match(r"^(academic\s*)?projects\s*$", cl):
                    current = "projects";   continue
                elif re.match(r"^(technical\s*)?skills\s*$", cl):
                    current = "skills";     continue
                elif re.match(
                    r"^(education|certifications|achievements|extracurricular|contact|links)\s*$",
                    cl,
                ):
                    current = "background"; continue
                if current:
                    sections[current] += line.strip() + " "

    return sections


def extract_resume_skills(pdf_source, ontology_path: str) -> dict:
    """
    pdf_source: file path (str) OR raw bytes from an uploaded file.
    Returns dict of norm → {display, domain, type, section_score}
    """
    sections_text              = _parse_resume_pdf(pdf_source)
    skill_to_domain, skill_to_type, _ = load_ontology(ontology_path)

    labels = [
        "programming language", "markup language", "frontend framework",
        "backend framework", "database", "database tool", "data science library",
        "machine learning concept", "ai model", "cloud platform", "cloud service",
        "devops tool", "version control system", "api protocol", "security protocol",
        "operating system", "ide", "python library", "machine learning framework",
        "algorithm", "ai platform", "orm framework", "city", "university"
    ]

    skill_section_score = defaultdict(float)
    skill_meta          = {}
    resume_demographics = {"cities": set(), "universities": set()}

    for sec_name, text_content in sections_text.items():
        if not text_content.strip():
            continue

        entities        = _model.predict_entities(text_content, labels, threshold=GLINER_THRESHOLD)
        seen_in_section = set()

        for ent in entities:
            raw  = ent["text"].strip()
            norm = _normalize(raw)
            label = ent["label"].lower()

            if label == "city":
                resume_demographics["cities"].add(raw.title())
                continue
            elif label == "university":
                resume_demographics["universities"].add(raw.title())
                continue
            doc  = _nlp(raw)

            is_valid   = any(t.pos_ in {"PROPN", "NOUN"} for t in doc)
            is_blocked = any(t.lemma_.lower() in RESUME_STOP_SKILLS for t in doc)

            if not is_valid or is_blocked or len(norm) <= 1:
                continue

            if norm not in seen_in_section:
                seen_in_section.add(norm)
                skill_section_score[norm] += SECTION_WEIGHTS[sec_name]

                if norm not in skill_meta:
                    domain, stype = _ontology_lookup(norm, skill_to_domain, skill_to_type)
                    if domain is None:
                        continue
                    skill_meta[norm] = {
                        "display": _normalize_entity(raw),
                        "domain" : domain,
                        "type"   : stype,
                    }

    resume_skills = {
        norm: {**meta, "section_score": skill_section_score[norm]}
        for norm, meta in skill_meta.items()
    }
    return resume_skills, resume_demographics


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Matching Engine
# ═══════════════════════════════════════════════════════════════════════════════
def match_skills(jd_skills: dict, resume_skills: dict) -> list:
    rows = []

    all_jd = (
        [(norm, meta, "required")  for norm, meta in jd_skills.get("required", {}).items()] +
        [(norm, meta, "required")  for norm, meta in jd_skills.get("background", {}).items()] +
        [(norm, meta, "preferred") for norm, meta in jd_skills.get("preferred", {}).items()]
    )

    for jd_norm, jd_meta, jd_section in all_jd:
        best_match      = None
        best_level      = None
        best_multiplier = 0.0
        best_score      = 0.0

        for res_norm, res_meta in resume_skills.items():
            if _is_direct_match(jd_norm, res_norm):
                multiplier, level = SCORE_DIRECT, "Direct"
            elif (jd_meta["domain"] and res_meta["domain"] and
                  jd_meta["domain"] == res_meta["domain"]):
                multiplier, level = SCORE_DOMAIN, "Domain"
            elif (jd_meta["type"] and res_meta["type"] and
                  jd_meta["type"] == res_meta["type"]):
                multiplier, level = SCORE_TYPE, "Type"
            else:
                continue

            score = multiplier * res_meta["section_score"]
            if score > best_score:
                best_score      = score
                best_match      = res_meta["display"]
                best_level      = level
                best_multiplier = multiplier

        rows.append({
            "jd_skill"        : jd_meta["display"],
            "jd_section"      : jd_section,
            "jd_domain"       : jd_meta["domain"] or "—",
            "matched_skill"   : best_match or "No match",
            "match_level"     : best_level or "None",
            "match_multiplier": best_multiplier,
            "final_score"     : round(best_score, 3),
        })

    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Summary builder  (returns a plain dict for JSON / template rendering)
# ═══════════════════════════════════════════════════════════════════════════════
def build_summary(rows: list) -> dict:
    required_rows  = [r for r in rows if r["jd_section"] == "required"]
    preferred_rows = [r for r in rows if r["jd_section"] == "preferred"]
    matched        = [r for r in rows if r["match_level"] != "None"]
    unmatched      = [r for r in rows if r["match_level"] == "None"]
    req_matched    = [r for r in required_rows if r["match_level"] != "None"]

    max_possible = sum(
        SCORE_DIRECT * max(SECTION_WEIGHTS.values())
        for r in rows if r["jd_section"] == "required"
    )
    actual_score = sum(r["final_score"] for r in required_rows)
    fit_pct      = round((actual_score / max_possible * 100) if max_possible > 0 else 0, 1)

    return {
        "total_jd_skills"      : len(rows),
        "matched_count"        : len(matched),
        "unmatched_count"      : len(unmatched),
        "direct_count"         : len([r for r in matched if r["match_level"] == "Direct"]),
        "domain_count"         : len([r for r in matched if r["match_level"] == "Domain"]),
        "type_count"           : len([r for r in matched if r["match_level"] == "Type"]),
        "req_matched_count"    : len(req_matched),
        "req_total_count"      : len(required_rows),
        "fit_score_pct"        : fit_pct,
        "completely_missing_skills": [
            {"skill": r["jd_skill"], "section": r["jd_section"]}
            for r in unmatched
        ],
        "skill_gaps": [
            {
                "missing": r["jd_skill"],
                "candidate_has": r["matched_skill"],
                "match_level": r["match_level"],
                "section": r["jd_section"]
            }
            for r in rows if r["match_level"] in ("Domain", "Type")
        ],
        "required_rows"        : sorted(required_rows,  key=lambda x: -x["final_score"]),
        "preferred_rows"       : sorted(preferred_rows, key=lambda x: -x["final_score"]),
    }

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Demographic Bias Matcher
# ═══════════════════════════════════════════════════════════════════════════════
def check_demographics(jd_demo: dict, res_demo: dict) -> tuple:
    bias_logs = []
    multiplier = 1.0
    
    if jd_demo.get("requires_top_university"):
        matched_uni = None
        for u in res_demo.get("universities", []):
            if u.lower().strip() in TOP_UNIVERSITIES_DB:
                matched_uni = u
                break
        if matched_uni:
            multiplier *= 1.03
            bias_logs.append(f"University Match: Found Top 200 University ({matched_uni.title()}) (+3%)")
        else:
            multiplier *= 0.99
            bias_logs.append("University Mismatch: JD requires Top 200 University, but none found in resume. (-1%)")

    jd_cities_pool = set(normalize_city(c) for c in jd_demo.get("cities", []))
    candidate_cities = set(normalize_city(c) for c in res_demo.get("cities", []))

    if jd_cities_pool:
        if candidate_cities:
            exact_matches = candidate_cities.intersection(jd_cities_pool)
            if exact_matches:
                matched_city = list(exact_matches)[0]
                multiplier *= 1.02
                bias_logs.append(f"City Match: Candidate city ({matched_city.title()}) matched JD location. (+2%)")
            else:
                candidate_states = {CITY_TO_STATE_DB.get(c) for c in candidate_cities if CITY_TO_STATE_DB.get(c)}
                approved_jd_states = {CITY_TO_STATE_DB.get(c) for c in jd_cities_pool if CITY_TO_STATE_DB.get(c)}
                state_matches = candidate_states.intersection(approved_jd_states)

                if state_matches:
                    matched_state = list(state_matches)[0]
                    multiplier *= 1.01
                    bias_logs.append(f"State Match: Candidate state ({matched_state.title()}) matched JD location. (+1%)")
                else:
                    multiplier *= 0.99
                    bias_logs.append("No Demographic Matched: Neither city nor state matched JD location. (-1%)")
        else:
            multiplier *= 0.99
            bias_logs.append("No Demographic Matched: No cities found in candidate resume. (-1%)")
            
    return multiplier, bias_logs
