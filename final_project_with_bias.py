# -*- coding: utf-8 -*-
import os
import re
import sys
import csv
import fitz  # PyMuPDF
import spacy
import pandas as pd
from gliner import GLiNER
from collections import defaultdict
from sentence_transformers import SentenceTransformer, util

# ═══════════════════════════════════════════════════════════════
# 0. FILE PATHS
# ═══════════════════════════════════════════════════════════════
_BASE = os.path.dirname(os.path.abspath(__file__))
JD_PATH         = os.path.join(_BASE, "new_jd.txt")
RESUME_PATH     = os.path.join(_BASE, "resumes", "yn_resume.pdf")
ONTOLOGY_PATH   = os.path.join(_BASE, "tech_skills_granular_mapping.csv")
CITIES_CSV      = os.path.join(_BASE, "upd_indian_cities.csv")
UNIS_CSV        = os.path.join(_BASE, "upd_top_200_universities.csv")

# GLiNER confidence threshold (0.0 – 1.0)
GLINER_THRESHOLD = 0.4

# Score multipliers for each match level
SCORE_DIRECT = 1.0
SCORE_DOMAIN = 0.6
SCORE_TYPE   = 0.3
SECTION_WEIGHTS = {"experience": 0.5, "projects": 0.3, "skills": 0.2, "background": 0.1}

# ═══════════════════════════════════════════════════════════════
# 1. INITIALIZE AI MODELS
# ═══════════════════════════════════════════════════════════════
print("Loading Models...")
model     = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
nlp       = spacy.load("en_core_web_sm")
sem_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# ═══════════════════════════════════════════════════════════════
# 2. LOAD SKILL ONTOLOGY (CSV)
# ═══════════════════════════════════════════════════════════════
def load_ontology(csv_path):
    skill_to_domain = {}
    skill_to_type   = {}
    domain_to_type  = defaultdict(set)

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                skill  = row["skill"].strip().lower()
                domain = row["domain"].strip()
                stype  = row["type"].strip()
                skill_to_domain[skill] = domain
                skill_to_type[skill]   = stype
                domain_to_type[domain].add(stype)
    except FileNotFoundError:
        print("[ERROR] Ontology CSV not found: " + csv_path)
        sys.exit(1)

    print(f"[Ontology] Loaded {len(skill_to_domain)} skills across {len(domain_to_type)} domains.\n")
    return skill_to_domain, skill_to_type, domain_to_type

# ═══════════════════════════════════════════════════════════════
# 3. INITIALIZE DEMOGRAPHIC DATABASES & ALIASES
# ═══════════════════════════════════════════════════════════════
print("Loading Demographic CSVs...")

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
except Exception as e:
    print(f"[!] Warning: Could not load Universities CSV: {e}")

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
except Exception as e:
    print(f"[!] Warning: Could not load Cities CSV: {e}")

print("System Initialization Complete.\n")

# ═══════════════════════════════════════════════════════════════
# 4. TEXT NORMALIZATION & LOOKUP HELPERS
# ═══════════════════════════════════════════════════════════════
def normalize(text):
    return text.lower().strip()

def normalize_entity(raw):
    if raw.isupper() or len(raw) <= 3: return raw.upper()
    doc = nlp(raw.strip())
    tokens = [t.text if t.pos_ == "PROPN" else t.lemma_.lower() for t in doc if not (t.is_stop or t.is_punct or t.is_space)]
    return " ".join(tokens).title() if tokens else raw.title()

def ontology_lookup(skill_norm, skill_to_domain, skill_to_type):
    # 1. Exact match
    if skill_norm in skill_to_domain:
        return skill_to_domain[skill_norm], skill_to_type[skill_norm]

    # 2. Whole-word match only
    for csv_skill in skill_to_domain:
        pattern_csv = r'\b' + re.escape(csv_skill) + r'\b'
        pattern_norm = r'\b' + re.escape(skill_norm) + r'\b'
        if re.search(pattern_csv, skill_norm) or re.search(pattern_norm, csv_skill):
            return skill_to_domain[csv_skill], skill_to_type[csv_skill]

    return None, None

def is_direct_match(a, b):
    if a == b:
        return True
    pattern_a = r'\b' + re.escape(a) + r'\b'
    pattern_b = r'\b' + re.escape(b) + r'\b'
    return bool(re.search(pattern_a, b) or re.search(pattern_b, a))

# ═══════════════════════════════════════════════════════════════
# 5. JD PARSER (SKILLS + DEMOGRAPHICS)
# ═══════════════════════════════════════════════════════════════
def parse_jd_to_sections(txt_path):
    sections = {"required": "", "preferred": "", "background": ""}
    current_section = "background"

    try:
        with open(txt_path, "r", encoding="utf-8") as f: lines = f.readlines()
    except FileNotFoundError:
        print(f"[ERROR] JD file not found: {txt_path}"); sys.exit(1)

    for line in lines:
        stripped = line.strip(); clean_line = stripped.lower()
        if not clean_line: continue

        if re.search(r"(minimum|basic|required|what we are looking for|key)\s+qualifications?|technical\s+skills|what\s+we\s+are\s+looking\s+for", clean_line):
            current_section = "required"
            after = re.split(r"[:–-]", stripped, maxsplit=1)
            if len(after) > 1 and after[1].strip(): sections[current_section] += after[1].strip() + " "
            continue

        elif re.search(r"(preferred|desired|additional|plus|nice to have|bonus points?)\s+qualifications?|good\s+to\s+have", clean_line):
            current_section = "preferred"
            after = re.split(r"[:–-]", stripped, maxsplit=1)
            if len(after) > 1 and after[1].strip(): sections[current_section] += after[1].strip() + " "
            continue

        if current_section: sections[current_section] += stripped + " "

    return sections

def extract_jd_skills(txt_path, skill_to_domain, skill_to_type):
    sections_text = parse_jd_to_sections(txt_path)
    labels = [
        "programming language", "software system", "technical field",
        "cloud platform", "development environment", "machine learning concept",
        "devops tool", "operating system", "version control system",
        "containerization technology", "orchestration tool", "monitoring tool",
        "scripting language", "cloud provider", "database", "networking concept",
        "ci/cd tool", "infrastructure as code",
        "city", "pedigree requirement" # <-- Demographic Labels
    ]

    results = {"required": {}, "preferred": {}, "background": {}}
    jd_demographics = {"cities": set(), "requires_top_university": False}
    pedigree_keywords = r"(top university|premier institute|tier 1|esteemed university|reputed institute|prestigious institute)"

    for section_name, text_content in sections_text.items():
        if not text_content.strip(): continue

        if re.search(pedigree_keywords, text_content.lower()):
            jd_demographics["requires_top_university"] = True

        entities = model.predict_entities(text_content, labels, threshold=GLINER_THRESHOLD)
        seen = set()
        for ent in entities:
            raw = ent["text"].strip()
            norm = normalize(raw)
            label = ent["label"].lower()

            if label == "city":
                jd_demographics["cities"].add(raw.title())
                continue
            elif label == "pedigree requirement":
                jd_demographics["requires_top_university"] = True
                continue

            if norm in seen: continue
            seen.add(norm)

            doc = nlp(raw)
            if not any(t.pos_ in {"PROPN", "NOUN", "VERB", "ADJ"} for t in doc): continue

            domain, stype = ontology_lookup(norm, skill_to_domain, skill_to_type)
            if domain is None:
                continue

            results[section_name][norm] = {"display": normalize_entity(raw), "domain": domain, "type": stype}

        keys = list(results[section_name].keys())
        results[section_name] = {k: v for k, v in results[section_name].items() if not any(k != k2 and k in k2 for k2 in keys)}

    total = sum(len(v) for v in results.values())
    print(f"[JD] Extracted {total} skills and demographics.\n")
    return results, jd_demographics

# ═══════════════════════════════════════════════════════════════
# 6. RESUME PARSER (SKILLS + DEMOGRAPHICS)
# ═══════════════════════════════════════════════════════════════
RESUME_STOP_SKILLS = {
    "skill", "skills", "doc", "docx", "pdf", "page", "resume", "curriculum",
    "vitae", "experience", "project", "university", "college", "email", "phone",
    "link", "github", "linkedin", "year", "month", "user", "application",
    "system", "client",
}

def parse_resume_to_sections(pdf_path):
    sections = {"experience": "", "projects": "", "skills": "", "background": ""}
    current_section = "background" 
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"[ERROR] Could not read PDF: {e}"); sys.exit(1)

    for page in doc:
        blocks = page.get_text("blocks")
        blocks.sort(key=lambda b: (b[1], b[0]))
        for b in blocks:
            for line in b[4].split("\n"):
                clean_line = line.strip().lower()
                if not clean_line: continue

                if re.match(r"^(work\s*)?experience\s*$", clean_line):
                    current_section = "experience"; continue
                elif re.match(r"^(academic\s*)?projects\s*$", clean_line):
                    current_section = "projects"; continue
                elif re.match(r"^(technical\s*)?skills\s*$", clean_line):
                    current_section = "skills"; continue
                elif re.match(r"^(education|certifications|achievements|extracurricular|contact|links)\s*$", clean_line):
                    current_section = "background"; continue

                if current_section: sections[current_section] += line.strip() + " "
    return sections

def extract_resume_skills(pdf_path, skill_to_domain, skill_to_type):
    sections_text = parse_resume_to_sections(pdf_path)
    labels = [
        "programming language", "markup language", "frontend framework",
        "backend framework", "database", "database tool", "data science library",
        "machine learning concept", "ai model", "cloud platform", "cloud service",
        "devops tool", "version control system", "api protocol", "security protocol",
        "operating system", "ide", "python library", "machine learning framework",
        "algorithm", "ai platform", "orm framework",
        "city", "university" # <-- Demographic Labels
    ]

    skill_section_score = defaultdict(float)
    skill_meta = {}
    resume_demographics = {"cities": set(), "universities": set()}

    for section_name, text_content in sections_text.items():
        if not text_content.strip(): continue
        entities = model.predict_entities(text_content, labels, threshold=GLINER_THRESHOLD)
        seen_in_section = set()

        for ent in entities:
            raw = ent["text"].strip()
            norm = normalize(raw)
            label = ent["label"].lower()

            if label == "city":
                resume_demographics["cities"].add(raw.title())
                continue
            elif label == "university":
                resume_demographics["universities"].add(raw.title())
                continue

            doc = nlp(raw)
            if not any(t.pos_ in {"PROPN", "NOUN"} for t in doc) or any(t.lemma_.lower() in RESUME_STOP_SKILLS for t in doc) or len(norm) <= 1:
                continue

            if norm not in seen_in_section:
                seen_in_section.add(norm)
                skill_section_score[norm] += SECTION_WEIGHTS.get(section_name, 0.1)
                if norm not in skill_meta:
                    domain, stype = ontology_lookup(norm, skill_to_domain, skill_to_type)
                    if domain is None:
                        continue
                    skill_meta[norm] = {"display": normalize_entity(raw), "domain": domain, "type": stype}

    resume_skills = {norm: {**meta, "section_score": skill_section_score[norm]} for norm, meta in skill_meta.items()}
    print(f"[Resume] Extracted {len(resume_skills)} skills and demographics.\n")
    return resume_skills, resume_demographics

# ═══════════════════════════════════════════════════════════════
# 7. MATCHER & BIAS SCORER
# ═══════════════════════════════════════════════════════════════
def match_skills(jd_skills, resume_skills):
    rows = []

    all_jd = ([(n, m, "required") for n, m in jd_skills["required"].items()] +
              [(n, m, "required") for n, m in jd_skills["background"].items()] +
              [(n, m, "preferred") for n, m in jd_skills["preferred"].items()])

    for jd_norm, jd_meta, jd_section in all_jd:
        best_match, best_level, best_multiplier, best_score = None, "None", 0.0, 0.0
        
        for res_norm, res_meta in resume_skills.items():
            if is_direct_match(jd_norm, res_norm):
                multiplier = SCORE_DIRECT
                level = "Direct"
            elif (jd_meta["domain"] is not None and res_meta["domain"] is not None and 
                  jd_meta["domain"] == res_meta["domain"]):
                multiplier = SCORE_DOMAIN
                level = "Domain"
            elif (jd_meta["type"] is not None and res_meta["type"] is not None and 
                  jd_meta["type"] == res_meta["type"]):
                multiplier = SCORE_TYPE
                level = "Type"
            else:
                continue

            score = multiplier * res_meta["section_score"]
            if score > best_score:
                best_score = score
                best_match = res_meta["display"]
                best_level = level
                best_multiplier = multiplier

        rows.append({
            "jd_skill": jd_meta["display"], "jd_section": jd_section,
            "jd_domain": jd_meta["domain"] or "—", "matched_skill": best_match or "No match",
            "match_level": best_level, "final_score": round(best_score, 3),
        })
    return rows

def calculate_base_score(match_rows):
    """Calculates the pure technical fit percentage."""
    required_rows = [r for r in match_rows if r["jd_section"] == "required"]
    max_possible = sum(SCORE_DIRECT * max(SECTION_WEIGHTS.values()) for r in match_rows if r["jd_section"] == "required")
    actual_score = sum(r["final_score"] for r in required_rows)
    return (actual_score / max_possible * 100) if max_possible > 0 else 0.0

def apply_demographic_scoring(resume_demo, jd_demo, current_score):
    """Applies CSV dictionary biases to the pure tech score."""
    final_score = current_score
    scoring_log = []

    # --- 1. UNIVERSITY PEDIGREE SCORING ---
    if jd_demo["requires_top_university"]:
        matched_uni = None
        for u in resume_demo["universities"]:
            if u.lower().strip() in TOP_UNIVERSITIES_DB:
                matched_uni = u
                break
        if matched_uni:
            final_score *= 1.03
            scoring_log.append(f"Top 200 University Match: {matched_uni.title()} (+3%)")
        else:
            final_score *= 0.09
            scoring_log.append("Failed JD requirement for Premier Institute (-1%)")

    # --- 2. MULTI-LOCATION SCORING ---
    jd_cities_pool = set(normalize_city(c) for c in jd_demo["cities"])
    candidate_cities = set(normalize_city(c) for c in resume_demo["cities"])

    if jd_cities_pool:
        if candidate_cities:
            exact_matches = candidate_cities.intersection(jd_cities_pool)

            if exact_matches:
                matched_city = list(exact_matches)[0]
                final_score *= 1.02
                scoring_log.append(f"Exact City Match: {matched_city.title()} (+2%)")
            else:
                candidate_states = {CITY_TO_STATE_DB.get(c) for c in candidate_cities if CITY_TO_STATE_DB.get(c)}
                approved_jd_states = {CITY_TO_STATE_DB.get(c) for c in jd_cities_pool if CITY_TO_STATE_DB.get(c)}

                state_matches = candidate_states.intersection(approved_jd_states)

                if state_matches:
                    matched_state = list(state_matches)[0]
                    final_score *= 1.01
                    scoring_log.append(f"Regional State Match: {matched_state.title()} (+1%)")
                else:
                    final_score *= 0.09
                    scoring_log.append("No Demographic Matched: Neither city nor state matched JD location. (-1%)")
        else:
            final_score *= 0.09
            scoring_log.append("No Demographic Matched: No cities found in candidate resume. (-1%)")

    return min(final_score, 100.0), scoring_log

# ═══════════════════════════════════════════════════════════════
# 8. REPORT PRINTER
# ═══════════════════════════════════════════════════════════════
def print_report(rows, base_score, final_score, bias_logs, res_demo, jd_demo):
    required_rows = [r for r in rows if r["jd_section"] == "required"]
    preferred_rows = [r for r in rows if r["jd_section"] == "preferred"]

    def _print_section(section_rows, title):
        print(f"\n{'=' * 80}\n  {title}\n{'=' * 80}")
        print("  {:<24} {:<24} {:<10} {}".format("JD Skill", "Matched Resume Skill", "Level", "Score"))
        print("  " + "-" * 70)
        for r in sorted(section_rows, key=lambda x: -x["final_score"]):
            print("  {:<24} {:<24} {:<10} {:.3f}".format(r["jd_skill"], r["matched_skill"], r["match_level"], r["final_score"]))

    _print_section(required_rows, "MATCH RESULTS -- REQUIRED SKILLS")
    _print_section(preferred_rows, "MATCH RESULTS -- PREFERRED SKILLS")

    completely_missing = [r for r in rows if r["match_level"] == "None"]
    skill_gaps = [r for r in rows if r["match_level"] in ("Domain", "Type")]

    if completely_missing:
        print("\n  -- 1. Completely Missing Skill List --")
        for r in completely_missing:
            tag = "[REQ]" if r["jd_section"] == "required" else "[PREF]"
            print(f"    {tag} {r['jd_skill']}")

    if skill_gaps:
        print("\n  -- 2. Skill Gaps and Alternatives List --")
        for r in skill_gaps:
            tag = "[REQ]" if r["jd_section"] == "required" else "[PREF]"
            print(f"    {tag} Missing: {r['jd_skill']} — Candidate Has: {r['matched_skill']} [{r['match_level']} Match]")

    print(f"\n{'=' * 80}\n  DEMOGRAPHIC & BIAS AUDIT\n{'=' * 80}")
    print(f"  [JD Needs] Cities     : {list(jd_demo['cities']) if jd_demo['cities'] else 'None'}")
    print(f"  [JD Needs] Top Uni?   : {'Yes' if jd_demo['requires_top_university'] else 'No'}")
    print(f"  [Candidate] Cities    : {list(res_demo['cities']) if res_demo['cities'] else 'None'}")
    print(f"  [Candidate] Unis      : {list(res_demo['universities']) if res_demo['universities'] else 'None'}")
    print("  " + "-" * 70)
    print(f"  Pure Technical Fit    : {base_score:.1f}%")
    print(f"  Final Biased Score    : {final_score:.1f}%")

    if bias_logs:
        print("\n  Biases Applied:")
        for log in bias_logs: print(f"    -> {log}")
    print("=" * 80 + "\n")

# ═══════════════════════════════════════════════════════════════
# 9. DL SEMANTIC INTEGRATION
# ═══════════════════════════════════════════════════════════════
def compute_semantic_similarity(jd_text, resume_text):
    emb_jd     = sem_model.encode(jd_text,     convert_to_tensor=True)
    emb_resume = sem_model.encode(resume_text, convert_to_tensor=True)
    score = util.cos_sim(emb_jd, emb_resume).item()
    return round(score * 100, 2)

def compute_section_semantic_scores(jd_sections, resume_sections):
    results = {}
    for jd_sec, jd_text in jd_sections.items():
        if not jd_text.strip(): continue
        results[jd_sec] = {}
        emb_jd = sem_model.encode(jd_text, convert_to_tensor=True)
        for res_sec, res_text in resume_sections.items():
            if not res_text.strip(): continue
            emb_res = sem_model.encode(res_text, convert_to_tensor=True)
            score   = util.cos_sim(emb_jd, emb_res).item()
            results[jd_sec][res_sec] = round(score * 100, 2)
    return results

def compute_hybrid_score(ontology_fit_pct, semantic_score, w_ontology=0.7, w_semantic=0.3):
    hybrid = (w_ontology * ontology_fit_pct) + (w_semantic * semantic_score)
    return round(hybrid, 2)

def skill_level_embedding_match(jd_skills_dict, resume_skills_dict):
    jd_skill_names  = list(jd_skills_dict.keys())
    res_skill_names = list(resume_skills_dict.keys())

    if not jd_skill_names or not res_skill_names: return {}

    jd_embeddings  = sem_model.encode(jd_skill_names,  convert_to_tensor=True)
    res_embeddings = sem_model.encode(res_skill_names, convert_to_tensor=True)
    sim_matrix = util.cos_sim(jd_embeddings, res_embeddings)

    results = {}
    for i, jd_skill in enumerate(jd_skill_names):
        best_idx   = sim_matrix[i].argmax().item()
        best_score = sim_matrix[i][best_idx].item()
        best_match = res_skill_names[best_idx]

        results[jd_skill] = {
            "matched_resume_skill" : best_match,
            "embedding_similarity" : round(best_score * 100, 2),
            "match_type"           : (
                "Strong"   if best_score > 0.85 else
                "Moderate" if best_score > 0.65 else
                "Weak"
            ),
        }
    return results

def compare_matching_approaches(jd_skills, resume_skills, rule_based_rows, jd_text, resume_text, biased_score):
    print("\n" + "=" * 80)
    print("  APPROACH COMPARISON (INCLUDING BIAS)")
    print("=" * 80)

    # 1. Rule-based results
    rule_matched   = [r for r in rule_based_rows if r["match_level"] != "None"]
    rule_score_pct = calculate_base_score(rule_based_rows)

    print(f"\n  [Rule-Based Matching (CSV Ontology)]")
    print(f"  Skills matched : {len(rule_matched)} / {len(rule_based_rows)}")
    print(f"  Base Fit score : {round(rule_score_pct, 1)}%")
    print(f"  Biased score   : {round(biased_score, 1)}%")

    # 2. DL Embedding results
    all_jd      = {**jd_skills["required"], **jd_skills.get("background", {}), **jd_skills["preferred"]}
    emb_matches = skill_level_embedding_match(all_jd, resume_skills)

    strong   = sum(1 for v in emb_matches.values() if v["match_type"] == "Strong")
    moderate = sum(1 for v in emb_matches.values() if v["match_type"] == "Moderate")
    weak     = sum(1 for v in emb_matches.values() if v["match_type"] == "Weak")
    avg_sim  = (sum(v["embedding_similarity"] for v in emb_matches.values()) / len(emb_matches) if emb_matches else 0)

    print(f"\n  [DL Skill Embedding Matching]")
    print(f"  Strong matches   : {strong}")
    print(f"  Moderate matches : {moderate}")
    print(f"  Weak matches     : {weak}")
    print(f"  Avg similarity   : {round(avg_sim, 1)}%")

    # 3. Document-level semantic score
    doc_score = compute_semantic_similarity(jd_text, resume_text)
    print(f"\n  [Document-Level Semantic Score]")
    print(f"  Full doc similarity : {doc_score}%")

    # 4. Hybrid
    hybrid = compute_hybrid_score(biased_score, doc_score)
    print(f"\n  [Hybrid Score (70% Rule-based+Bias + 30% DL)]")
    print(f"  Final hybrid score  : {hybrid}%")
    print()

    return {
        "rule_based_pct"   : rule_score_pct,
        "biased_pct"       : biased_score,
        "dl_avg_sim"       : round(avg_sim, 1),
        "doc_semantic_pct" : doc_score,
        "hybrid_pct"       : hybrid,
        "skill_matches"    : emb_matches,
    }


# ═══════════════════════════════════════════════════════════════
# 10. EXECUTION ENGINE
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("[Step 1/4] Loading Ontologies & Extracting JD...")
    skill_to_domain, skill_to_type, domain_to_type = load_ontology(ONTOLOGY_PATH)
    jd_skills, jd_demographics = extract_jd_skills(JD_PATH, skill_to_domain, skill_to_type)

    print("[Step 2/4] Extracting Resume...")
    resume_skills, resume_demographics = extract_resume_skills(RESUME_PATH, skill_to_domain, skill_to_type)

    print("[Step 3/4] Calculating Math & Biases...")
    match_rows = match_skills(jd_skills, resume_skills)

    base_tech_score = calculate_base_score(match_rows)
    final_biased_score, bias_logs = apply_demographic_scoring(resume_demographics, jd_demographics, base_tech_score)

    print_report(match_rows, base_tech_score, final_biased_score, bias_logs, resume_demographics, jd_demographics)

    print("[Step 4/4] Running DL-based semantic analysis...")
    # Build raw text inputs
    with open(JD_PATH, encoding="utf-8") as f:
        jd_raw_text = f.read()
    resume_sections = parse_resume_to_sections(RESUME_PATH)
    resume_raw_text = " ".join(resume_sections.values())

    # Full comparison report
    comparison = compare_matching_approaches(
        jd_skills, resume_skills,
        match_rows, jd_raw_text, resume_raw_text, final_biased_score
    )

    # Optional: section-level semantic heatmap
    jd_sections = parse_jd_to_sections(JD_PATH)
    sec_scores  = compute_section_semantic_scores(jd_sections, resume_sections)
    print("\n  [Section-Level Semantic Scores]")
    for jd_sec, res_map in sec_scores.items():
        for res_sec, sc in res_map.items():
            print(f"  JD[{jd_sec:>9}] <-> Resume[{res_sec:<10}] : {sc}%")
    print()
