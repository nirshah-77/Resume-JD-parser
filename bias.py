import re
import sys
import fitz  # PyMuPDF
import spacy
import pandas as pd
from gliner import GLiNER
from collections import defaultdict
import networkx as nx



# ═══════════════════════════════════════════════════════════════
# 0. FILE PATHS  ← fill these in before running
# ═══════════════════════════════════════════════════════════════
JD_PATH         = "JD.txt"
RESUME_PATH     = "Resume_yn.pdf"
GRAPH_PATH      = "skills_kg.graphml"
CITIES_CSV      = "upd_indian_cities.csv"  # Ensure this matches your filename
UNIS_CSV        = "upd_top_200_universities.csv" # Ensure this matches your filename

# GLiNER confidence threshold (0.0 – 1.0)
GLINER_THRESHOLD = 0.4

# Score multipliers for each match level
SCORE_DIRECT = 1.0
SCORE_DOMAIN = 0.6
SCORE_TYPE   = 0.3
SECTION_WEIGHTS = {"experience": 0.5, "projects": 0.3, "skills": 0.2, "background": 0.1}


# ═══════════════════════════════════════════════════════════════
# 1. INITIALIZE AI & GRAPH MODELS
# ═══════════════════════════════════════════════════════════════
print("Loading Models & Graph Engine...")
model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
nlp   = spacy.load("en_core_web_sm")

class GraphEngine:
    def __init__(self, path):
        try:
            self.G = nx.read_graphml(path)
        except Exception as e:
            print(f"[!] Warning: Could not load GraphML ({e}). Using empty graph.")
            self.G = nx.DiGraph()

        self.nodes_lower = {n.lower(): n for n in self.G.nodes()}
        self.node_attrs = {n.lower(): self.G.nodes[n] for n in self.G.nodes()}

    def find_node(self, term):
        term = term.lower().strip()
        if term in self.nodes_lower: return self.nodes_lower[term]
        for nid, original in self.nodes_lower.items():
            if term in nid or nid in term: return original
        return None

    def get_match_strength(self, r_skill, jd_req):
        r_node = self.find_node(r_skill)
        j_node = self.find_node(jd_req)
        if not r_node or not j_node: return 0.0

        if r_node.lower() == j_node.lower(): return 1.0

        r_attr = self.node_attrs.get(r_node.lower(), {})
        j_attr = self.node_attrs.get(j_node.lower(), {})

        if j_node == r_attr.get('domain') or j_node == r_attr.get('type'): return 0.8
        if r_attr.get('domain') and r_attr.get('domain') == j_attr.get('domain'): return 0.5
        if r_attr.get('type') and r_attr.get('type') == j_attr.get('type'): return 0.4

        return 0.0

graph_engine = GraphEngine(GRAPH_PATH)


# ═══════════════════════════════════════════════════════════════
# 2. INITIALIZE DEMOGRAPHIC DATABASES & ALIASES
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
# 3. TEXT NORMALIZATION HELPERS
# ═══════════════════════════════════════════════════════════════
def normalize(text):
    return text.lower().strip()

def normalize_entity(raw):
    if raw.isupper() or len(raw) <= 3: return raw.upper()
    doc = nlp(raw.strip())
    tokens = [t.text if t.pos_ == "PROPN" else t.lemma_.lower() for t in doc if not (t.is_stop or t.is_punct or t.is_space)]
    return " ".join(tokens).title() if tokens else raw.title()

def get_graph_metadata(skill_norm):
    node = graph_engine.find_node(skill_norm)
    if node:
        attr = graph_engine.node_attrs.get(node.lower(), {})
        return attr.get('domain'), attr.get('type')
    return None, None


# ═══════════════════════════════════════════════════════════════
# 4. JD PARSER (SKILLS + DEMOGRAPHICS)
# ═══════════════════════════════════════════════════════════════
def parse_jd_to_sections(txt_path):
    # ADDED: "background" section to catch the header and location
    sections = {"required": "", "preferred": "", "background": ""}

    # ADDED: Start in the background section so line 1 isn't thrown away!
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

def extract_jd_skills(txt_path):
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

    # FIX: Added "background" to the dictionary!
    results = {"required": {}, "preferred": {}, "background": {}}
    jd_demographics = {"cities": set(), "requires_top_university": False}
    pedigree_keywords = r"(top university|premier institute|tier 1|esteemed university|reputed institute|prestigious institute)"

    for section_name, text_content in sections_text.items():
        if not text_content.strip(): continue

        # Check for university pedigree requirements
        if re.search(pedigree_keywords, text_content.lower()):
            jd_demographics["requires_top_university"] = True

        entities = model.predict_entities(text_content, labels, threshold=GLINER_THRESHOLD)
        seen = set()
        for ent in entities:
            raw = ent["text"].strip()
            norm = normalize(raw)
            label = ent["label"].lower()

            # Intercept Demographics before graph logic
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

            domain, stype = get_graph_metadata(norm)
            results[section_name][norm] = {"display": normalize_entity(raw), "domain": domain, "type": stype}

        # Deduplication
        keys = list(results[section_name].keys())
        results[section_name] = {k: v for k, v in results[section_name].items() if not any(k != k2 and k in k2 for k2 in keys)}

    return results, jd_demographics


# ═══════════════════════════════════════════════════════════════
# 5. RESUME PARSER (SKILLS + DEMOGRAPHICS)
# ═══════════════════════════════════════════════════════════════
RESUME_STOP_SKILLS = {
    "skill", "skills", "doc", "docx", "pdf", "page", "resume", "curriculum",
    "vitae", "experience", "project", "university", "college", "email", "phone",
    "link", "github", "linkedin", "year", "month", "user", "application",
    "system", "client",
}

def parse_resume_to_sections(pdf_path):
    sections = {"experience": "", "projects": "", "skills": "", "background": ""}
    current_section = "background" # Start here to catch headers/locations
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

                # Routing logic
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

def extract_resume_skills(pdf_path):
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

            # Intercept Demographics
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
                    domain, stype = get_graph_metadata(norm)
                    skill_meta[norm] = {"display": normalize_entity(raw), "domain": domain, "type": stype}

    resume_skills = {norm: {**meta, "section_score": skill_section_score[norm]} for norm, meta in skill_meta.items()}
    return resume_skills, resume_demographics


# ═══════════════════════════════════════════════════════════════
# 6. GRAPH MATCHER & BIAS SCORER
# ═══════════════════════════════════════════════════════════════
def match_skills(jd_skills, resume_skills):
    rows = []

    # FIX: We now grab skills from the "background" section and treat them as "required"
    all_jd = ([(n, m, "required") for n, m in jd_skills["required"].items()] +
              [(n, m, "required") for n, m in jd_skills["background"].items()] +
              [(n, m, "preferred") for n, m in jd_skills["preferred"].items()])

    for jd_norm, jd_meta, jd_section in all_jd:
        best_match, best_level, best_multiplier, best_score = None, "None", 0.0, 0.0
        for res_norm, res_meta in resume_skills.items():
            strength = graph_engine.get_match_strength(res_norm, jd_norm)
            if strength <= 0: continue
            score = strength * res_meta["section_score"]
            if score > best_score:
                best_score, best_match, best_multiplier = score, res_meta["display"], strength
                best_level = "Direct" if strength == 1.0 else ("Domain" if strength >= 0.5 else "Type")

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
            final_score *= 1.20
            scoring_log.append(f"Top 200 University Match: {matched_uni.title()} (+20%)")
        else:
            final_score *= 0.90
            scoring_log.append("Failed JD requirement for Premier Institute (-10%)")

    # --- 2. MULTI-LOCATION SCORING ---
    jd_cities_pool = set(normalize_city(c) for c in jd_demo["cities"])
    candidate_cities = set(normalize_city(c) for c in resume_demo["cities"])

    if jd_cities_pool and candidate_cities:
        # Case A: Exact Match Intersection
        exact_matches = candidate_cities.intersection(jd_cities_pool)

        if exact_matches:
            matched_city = list(exact_matches)[0]
            final_score *= 1.15
            scoring_log.append(f"Exact City Match: {matched_city.title()} (+15%)")
        else:
            # Case B: Regional (State) Match Intersection
            candidate_states = {CITY_TO_STATE_DB.get(c) for c in candidate_cities if CITY_TO_STATE_DB.get(c)}
            approved_jd_states = {CITY_TO_STATE_DB.get(c) for c in jd_cities_pool if CITY_TO_STATE_DB.get(c)}

            state_matches = candidate_states.intersection(approved_jd_states)

            if state_matches:
                matched_state = list(state_matches)[0]
                final_score *= 1.05
                scoring_log.append(f"Regional State Match: {matched_state.title()} (+5%)")
            else:
                final_score *= 0.95
                scoring_log.append("Out of State Candidate (-5%)")

    return min(final_score, 100.0), scoring_log


# ═══════════════════════════════════════════════════════════════
# 7. REPORT PRINTER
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
# 8. EXECUTION ENGINE
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("[Step 1/3] Extracting JD...")
    jd_skills, jd_demographics = extract_jd_skills(JD_PATH)

    print("[Step 2/3] Extracting Resume...")
    resume_skills, resume_demographics = extract_resume_skills(RESUME_PATH)

    print("[Step 3/3] Calculating Math & Biases...")
    match_rows = match_skills(jd_skills, resume_skills)

    base_tech_score = calculate_base_score(match_rows)
    final_biased_score, bias_logs = apply_demographic_scoring(resume_demographics, jd_demographics, base_tech_score)

    print_report(match_rows, base_tech_score, final_biased_score, bias_logs, resume_demographics, jd_demographics)