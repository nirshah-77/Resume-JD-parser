# -*- coding: utf-8 -*-
"""
app.py  –  Flask web UI for the Resume-JD Skill Matcher
"""

import os
import json
import traceback
import tempfile

from flask import Flask, request, jsonify, render_template_string

# ── Path to the ontology CSV (same folder as this script) ───────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
ONTOLOGY_PATH = os.path.join(BASE_DIR, "tech_skills_granular_mapping.csv")

# ── Lazy-import the heavy core so Flask starts quickly ──────────────────────
from matcher_core import extract_jd_skills, extract_resume_skills, match_skills, build_summary, check_demographics

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB upload limit


# ══════════════════════════════════════════════════════════════════════════════
# HTML Template (inline — no separate templates/ folder needed)
# ══════════════════════════════════════════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Resume–JD Skill Matcher</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg:        #0d1117;
      --surface:   #161b22;
      --surface2:  #21262d;
      --border:    #30363d;
      --accent:    #58a6ff;
      --accent2:   #79c0ff;
      --green:     #3fb950;
      --yellow:    #d29922;
      --orange:    #f0883e;
      --red:       #f85149;
      --muted:     #8b949e;
      --text:      #e6edf3;
      --text-sub:  #c9d1d9;
      --radius:    12px;
      --shadow:    0 8px 32px rgba(0,0,0,.5);
    }

    body {
      font-family: 'Inter', system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      padding: 0 0 60px;
    }

    /* ── Header ── */
    header {
      background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d2137 100%);
      border-bottom: 1px solid var(--border);
      padding: 32px 24px 28px;
      text-align: center;
      position: relative;
      overflow: hidden;
    }
    header::before {
      content: '';
      position: absolute; inset: 0;
      background: radial-gradient(ellipse 80% 60% at 50% -20%, rgba(88,166,255,.15), transparent);
      pointer-events: none;
    }
    header h1 {
      font-size: clamp(1.6rem, 4vw, 2.4rem);
      font-weight: 800;
      background: linear-gradient(90deg, var(--accent), var(--accent2), #a5d6ff);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
      letter-spacing: -.5px;
    }
    header p {
      margin-top: 8px;
      font-size: .95rem;
      color: var(--muted);
    }

    /* ── Layout ── */
    .container { max-width: 1100px; margin: 0 auto; padding: 0 20px; }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 28px 32px;
      margin-top: 28px;
      box-shadow: var(--shadow);
    }

    .card h2 {
      font-size: 1.05rem;
      font-weight: 700;
      color: var(--accent);
      margin-bottom: 20px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .card h2 .icon {
      font-size: 1.2rem;
    }

    /* ── Form ── */
    .form-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 24px;
    }
    @media (max-width: 700px) { .form-grid { grid-template-columns: 1fr; } }

    label {
      display: block;
      font-size: .85rem;
      font-weight: 600;
      color: var(--text-sub);
      margin-bottom: 8px;
      letter-spacing: .3px;
    }

    /* File upload zone */
    .upload-zone {
      border: 2px dashed var(--border);
      border-radius: var(--radius);
      padding: 32px 20px;
      text-align: center;
      cursor: pointer;
      transition: border-color .25s, background .25s;
      background: var(--surface2);
      position: relative;
    }
    .upload-zone:hover, .upload-zone.drag-over {
      border-color: var(--accent);
      background: rgba(88,166,255,.06);
    }
    .upload-zone input[type="file"] {
      position: absolute; inset: 0; opacity: 0; cursor: pointer;
    }
    .upload-zone .up-icon { font-size: 2.2rem; margin-bottom: 8px; }
    .upload-zone .up-label {
      font-size: .9rem; color: var(--muted);
    }
    .upload-zone .up-label span {
      color: var(--accent); font-weight: 600;
    }
    .file-name {
      margin-top: 10px;
      font-size: .8rem;
      color: var(--green);
      font-weight: 500;
    }

    textarea {
      width: 100%;
      min-height: 200px;
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      color: var(--text);
      font-family: inherit;
      font-size: .875rem;
      padding: 14px 16px;
      resize: vertical;
      transition: border-color .2s;
      line-height: 1.6;
    }
    textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(88,166,255,.15);
    }
    textarea::placeholder { color: var(--muted); }

    /* ── Button ── */
    .btn-run {
      margin-top: 24px;
      width: 100%;
      padding: 15px 24px;
      background: linear-gradient(135deg, #1f6feb, #388bfd);
      border: none;
      border-radius: var(--radius);
      color: #fff;
      font-family: inherit;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      letter-spacing: .3px;
      transition: transform .15s, box-shadow .15s, opacity .15s;
      box-shadow: 0 4px 18px rgba(31,111,235,.4);
    }
    .btn-run:hover:not(:disabled) {
      transform: translateY(-2px);
      box-shadow: 0 8px 28px rgba(31,111,235,.55);
    }
    .btn-run:disabled {
      opacity: .55; cursor: not-allowed; transform: none;
    }

    /* ── Spinner ── */
    .loader {
      display: none;
      margin: 32px auto 0;
      text-align: center;
      color: var(--muted);
    }
    .loader.active { display: block; }
    .spinner {
      width: 44px; height: 44px;
      border: 4px solid var(--border);
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin .8s linear infinite;
      margin: 0 auto 14px;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* ── Score Badge ── */
    .score-hero {
      display: flex;
      align-items: center;
      justify-content: center;
      flex-direction: column;
      gap: 6px;
      padding: 36px 20px;
      background: radial-gradient(ellipse at 50% 0%, rgba(88,166,255,.15), transparent 70%);
      border-radius: var(--radius);
      border: 1px solid var(--border);
      margin-bottom: 24px;
    }
    .score-ring {
      font-size: 4.5rem;
      font-weight: 800;
      background: linear-gradient(135deg, var(--accent), #a5d6ff);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
      line-height: 1;
    }
    .score-label {
      font-size: .9rem;
      color: var(--muted);
      font-weight: 500;
    }
    .score-bar-wrap {
      width: 100%; max-width: 380px;
      height: 10px;
      background: var(--surface2);
      border-radius: 99px;
      overflow: hidden;
      margin-top: 10px;
    }
    .score-bar {
      height: 100%;
      border-radius: 99px;
      background: linear-gradient(90deg, var(--accent), #a5d6ff);
      transition: width 1.2s cubic-bezier(.22,1,.36,1);
    }

    /* ── Stat pills ── */
    .stats-row {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      margin-bottom: 24px;
    }
    .stat-pill {
      flex: 1 1 140px;
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
      text-align: center;
    }
    .stat-pill .num {
      font-size: 1.7rem;
      font-weight: 800;
      display: block;
    }
    .stat-pill .desc {
      font-size: .77rem;
      color: var(--muted);
      font-weight: 500;
      margin-top: 2px;
    }
    .col-green  { color: var(--green);  }
    .col-yellow { color: var(--yellow); }
    .col-orange { color: var(--orange); }
    .col-red    { color: var(--red);    }
    .col-blue   { color: var(--accent); }
    .col-muted  { color: var(--muted);  }

    /* ── Skill table ── */
    .section-title {
      font-size: .95rem;
      font-weight: 700;
      color: var(--text);
      margin: 24px 0 12px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      font-size: .7rem;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 99px;
      letter-spacing: .4px;
      text-transform: uppercase;
    }
    .badge-req  { background: rgba(248,81,73,.18);  color: var(--red);    border: 1px solid rgba(248,81,73,.35); }
    .badge-pref { background: rgba(210,153,34,.18); color: var(--yellow); border: 1px solid rgba(210,153,34,.35); }

    .table-wrap {
      overflow-x: auto;
      border-radius: var(--radius);
      border: 1px solid var(--border);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: .85rem;
    }
    th {
      background: var(--surface2);
      color: var(--muted);
      text-align: left;
      font-weight: 600;
      font-size: .77rem;
      text-transform: uppercase;
      letter-spacing: .5px;
      padding: 12px 16px;
      white-space: nowrap;
      border-bottom: 1px solid var(--border);
    }
    td {
      padding: 11px 16px;
      border-bottom: 1px solid rgba(48,54,61,.7);
      vertical-align: middle;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(88,166,255,.04); }

    .level-pill {
      display: inline-block;
      padding: 2px 9px;
      font-size: .72rem;
      font-weight: 700;
      border-radius: 99px;
      letter-spacing: .3px;
    }
    .level-Direct  { background: rgba(63,185,80,.2);  color: var(--green);  border: 1px solid rgba(63,185,80,.4); }
    .level-Domain  { background: rgba(88,166,255,.2); color: var(--accent); border: 1px solid rgba(88,166,255,.4); }
    .level-Type    { background: rgba(210,153,34,.2); color: var(--yellow); border: 1px solid rgba(210,153,34,.4); }
    .level-None    { background: rgba(248,81,73,.15); color: var(--red);    border: 1px solid rgba(248,81,73,.35); }

    .score-cell { font-weight: 700; font-variant-numeric: tabular-nums; }

    /* ── Unmatched ── */
    .unmatched-list {
      display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px;
    }
    .unmatched-chip {
      padding: 5px 12px;
      border-radius: 99px;
      font-size: .8rem;
      font-weight: 500;
    }
    .chip-req  { background: rgba(248,81,73,.12); color: var(--red);    border: 1px solid rgba(248,81,73,.3); }
    .chip-pref { background: rgba(210,153,34,.12); color: var(--yellow); border: 1px solid rgba(210,153,34,.3); }

    /* ── Error ── */
    .error-box {
      background: rgba(248,81,73,.12);
      border: 1px solid rgba(248,81,73,.4);
      border-radius: var(--radius);
      padding: 18px 20px;
      color: var(--red);
      font-size: .9rem;
      margin-top: 20px;
      display: none;
    }

    /* ── Results container ── */
    #results { display: none; }
    #results.visible { display: block; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: var(--surface); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
  </style>
</head>
<body>

<header>
  <h1>📄 Resume – JD Skill Matcher</h1>
  <p>Upload a resume PDF and paste a Job Description to get a weighted skill‑match analysis</p>
</header>

<div class="container">

  <!-- ── Input Card ── -->
  <div class="card">
    <h2><span class="icon">⚙️</span> Input</h2>

    <div class="form-grid">
      <!-- Resume upload -->
      <div>
        <label for="resumeFile">Resume (PDF)</label>
        <div class="upload-zone" id="uploadZone">
          <input type="file" id="resumeFile" accept=".pdf" />
          <div class="up-icon">📂</div>
          <div class="up-label">Drag & drop or <span>browse file</span></div>
          <div class="file-name" id="fileName"></div>
        </div>
      </div>

      <!-- JD textarea -->
      <div>
        <label for="jdText">Job Description (paste text)</label>
        <textarea id="jdText"
          placeholder="Paste the full job description here.&#10;&#10;Make sure it includes sections like:&#10;  • Minimum Qualifications / Required Skills&#10;  • Preferred Qualifications&#10;  • Technical Skills&#10;…for best results."></textarea>
      </div>
    </div>

    <button class="btn-run" id="runBtn" onclick="runAnalysis()">
      ▶ Run Skill Matching
    </button>
  </div>

  <!-- ── Loading ── -->
  <div class="loader" id="loader">
    <div class="spinner"></div>
    <div id="loaderMsg">Extracting skills from resume &amp; JD… this may take 30–90 seconds.</div>
  </div>

  <!-- ── Error ── -->
  <div class="error-box" id="errorBox"></div>

  <!-- ── Results ── -->
  <div id="results">

    <!-- Score hero -->
    <div class="card">
      <div class="score-hero">
        <div class="score-ring" id="scorePct">—</div>
        <div class="score-label">Overall Fit Score (Required Skills)</div>
        <div class="score-bar-wrap">
          <div class="score-bar" id="scoreBar" style="width:0%"></div>
        </div>
      </div>

      <div class="stats-row" id="statsRow"></div>
    </div>

    <!-- Required match table -->
    <div class="card" id="requiredCard">
      <h2>Required Skill Matches</h2>
      <div class="table-wrap">
        <table id="requiredTable">
          <thead>
            <tr>
              <th>JD Skill</th>
              <th>Domain</th>
              <th>Matched Resume Skill</th>
              <th>Match Level</th>
              <th>Score</th>
            </tr>
          </thead>
          <tbody id="requiredBody"></tbody>
        </table>
      </div>
    </div>

    <!-- Preferred match table -->
    <div class="card" id="preferredCard">
      <h2>Preferred Skill Matches</h2>
      <div class="table-wrap">
        <table id="preferredTable">
          <thead>
            <tr>
              <th>JD Skill</th>
              <th>Domain</th>
              <th>Matched Resume Skill</th>
              <th>Match Level</th>
              <th>Score</th>
            </tr>
          </thead>
          <tbody id="preferredBody"></tbody>
        </table>
      </div>
    </div>

    <!-- Completely Missing skills -->
    <div class="card" id="completelyMissingCard" style="display:none">
      <h2>Completely Missing Skills</h2>
      <div class="unmatched-list" id="completelyMissingList"></div>
    </div>

    <!-- Skill Gaps and Alternatives -->
    <div class="card" id="skillGapsCard" style="display:none">
      <h2>Skill Gaps and Alternatives</h2>
      <div class="unmatched-list" id="skillGapsList" style="display: flex; flex-direction: column; gap: 8px;"></div>
    </div>

    <!-- Demographic Bias Logs -->
    <div class="card" id="biasCard" style="display:none">
      <h2>Bias Quantifier</h2>
      <div class="unmatched-list" id="biasList" style="display: flex; flex-direction: column; gap: 8px;"></div>
    </div>

  </div><!-- /#results -->
</div>

<script>
  // ── Drag & drop styling ──────────────────────────────────────────────────
  const zone = document.getElementById('uploadZone');
  const fileInput = document.getElementById('resumeFile');
  const fileName  = document.getElementById('fileName');

  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) {
      fileInput.files = e.dataTransfer.files;
      fileName.textContent = e.dataTransfer.files[0].name;
    }
  });
  fileInput.addEventListener('change', () => {
    fileName.textContent = fileInput.files[0]?.name || '';
  });

  // ── Main analysis function ────────────────────────────────────────────────
  async function runAnalysis() {
    const file   = fileInput.files[0];
    const jdText = document.getElementById('jdText').value.trim();
    const btn    = document.getElementById('runBtn');
    const loader = document.getElementById('loader');
    const errBox = document.getElementById('errorBox');
    const results = document.getElementById('results');

    // Validation
    if (!file)   { showError('Please upload a resume PDF.'); return; }
    if (!jdText) { showError('Please paste a Job Description.'); return; }

    // Reset UI
    errBox.style.display = 'none';
    results.classList.remove('visible');
    loader.classList.add('active');
    btn.disabled = true;

    // Build form data
    const fd = new FormData();
    fd.append('resume', file);
    fd.append('jd_text', jdText);

    try {
      const resp = await fetch('/analyze', { method: 'POST', body: fd });
      const data = await resp.json();

      if (!resp.ok || data.error) {
        showError(data.error || 'Server returned an error.');
        return;
      }

      renderResults(data);
    } catch (err) {
      showError('Network error: ' + err.message);
    } finally {
      loader.classList.remove('active');
      btn.disabled = false;
    }
  }

  function showError(msg) {
    const box = document.getElementById('errorBox');
    box.textContent = '⚠ ' + msg;
    box.style.display = 'block';
    document.getElementById('loader').classList.remove('active');
    document.getElementById('runBtn').disabled = false;
  }

  // ── Render results ────────────────────────────────────────────────────────
  function renderResults(d) {
    const s = d.summary;

    // Score hero
    document.getElementById('scorePct').textContent = s.fit_score_pct + '%';
    setTimeout(() => {
      document.getElementById('scoreBar').style.width = Math.min(s.fit_score_pct, 100) + '%';
    }, 100);

    // Stat pills
    document.getElementById('statsRow').innerHTML = `
      <div class="stat-pill">
        <span class="num col-blue">${s.total_jd_skills}</span>
        <span class="desc">Total JD Skills</span>
      </div>
      <div class="stat-pill">
        <span class="num col-green">${s.matched_count}</span>
        <span class="desc">Matched</span>
      </div>
      <div class="stat-pill">
        <span class="num col-red">${s.unmatched_count}</span>
        <span class="desc">Unmatched</span>
      </div>
      <div class="stat-pill">
        <span class="num col-green">${s.direct_count}</span>
        <span class="desc">Direct Matches</span>
      </div>
      <div class="stat-pill">
        <span class="num col-blue">${s.domain_count}</span>
        <span class="desc">Domain Matches</span>
      </div>
      <div class="stat-pill">
        <span class="num col-yellow">${s.type_count}</span>
        <span class="desc">Type Matches</span>
      </div>
      <div class="stat-pill">
        <span class="num col-green">${s.req_matched_count}/${s.req_total_count}</span>
        <span class="desc">Required Covered</span>
      </div>
    `;

    // Tables
    fillTable('requiredBody',  s.required_rows);
    fillTable('preferredBody', s.preferred_rows);

    // Completely Missing
    if (s.completely_missing_skills && s.completely_missing_skills.length > 0) {
      const cml = document.getElementById('completelyMissingList');
      document.getElementById('completelyMissingCard').style.display = 'block';
      cml.innerHTML = s.completely_missing_skills.map(u =>
        `<span class="unmatched-chip ${u.section === 'required' ? 'chip-req' : 'chip-pref'}">${u.skill}</span>`
      ).join('');
    } else {
      document.getElementById('completelyMissingCard').style.display = 'none';
    }

    // Skill Gaps
    if (s.skill_gaps && s.skill_gaps.length > 0) {
      const sgl = document.getElementById('skillGapsList');
      document.getElementById('skillGapsCard').style.display = 'block';
      sgl.innerHTML = s.skill_gaps.map(g =>
        `<div style="font-size:0.85rem; padding: 6px 10px; background: var(--surface2); border: 1px solid var(--border); border-radius: var(--radius);">
           <span style="color: var(--muted);">Missing:</span> <strong>${g.missing}</strong> &mdash; 
           <span style="color: var(--muted);">Candidate Has:</span> <strong>${g.candidate_has}</strong> 
           <span class="level-pill level-${g.match_level}" style="margin-left: 8px;">${g.match_level} Match</span>
         </div>`
      ).join('');
    } else {
      document.getElementById('skillGapsCard').style.display = 'none';
    }

    // Bias Logs
    if (s.bias_logs && s.bias_logs.length > 0) {
      const bl = document.getElementById('biasList');
      document.getElementById('biasCard').style.display = 'block';
      bl.innerHTML = s.bias_logs.map(log => {
        let color = 'var(--text)';
        if (log.includes('Mismatch') || log.includes('No Demographic Matched')) color = 'var(--red)';
        else if (log.includes('Match')) color = 'var(--green)';
        return `<div style="font-size:0.85rem; padding: 6px 10px; background: var(--surface2); border: 1px solid var(--border); border-radius: var(--radius); color: ${color}; font-weight: 500;">
           ${log}
         </div>`;
      }).join('');
    } else {
      document.getElementById('biasCard').style.display = 'none';
    }

    document.getElementById('results').classList.add('visible');
    document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function fillTable(tbodyId, rows) {
    const tbody = document.getElementById(tbodyId);
    if (!rows || rows.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:24px">No skills in this section</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map(r => {
      const scoreColor = r.final_score >= 0.4 ? 'col-green' : r.final_score >= 0.15 ? 'col-yellow' : r.match_level === 'None' ? 'col-red' : 'col-muted';
      return `<tr>
        <td><strong>${r.jd_skill}</strong></td>
        <td style="color:var(--muted);font-size:.82rem">${r.jd_domain}</td>
        <td>${r.matched_skill}</td>
        <td><span class="level-pill level-${r.match_level}">${r.match_level}</span></td>
        <td class="score-cell ${scoreColor}">${r.final_score.toFixed(3)}</td>
      </tr>`;
    }).join('');
  }
</script>
</body>
</html>
"""


# ══════════════════════════════════════════════════════════════════════════════
# Routes
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        # ── 1. Validate inputs ──────────────────────────────────────────────
        if "resume" not in request.files:
            return jsonify({"error": "No resume file uploaded."}), 400
        resume_file = request.files["resume"]
        if not resume_file.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Resume must be a PDF file."}), 400

        jd_text = request.form.get("jd_text", "").strip()
        if not jd_text:
            return jsonify({"error": "Job Description text is empty."}), 400

        # ── 2. Read the PDF bytes (no temp file needed) ─────────────────────
        pdf_bytes = resume_file.read()

        # ── 3. Extract skills ────────────────────────────────────────────────
        jd_skills, jd_demo     = extract_jd_skills(jd_text, ONTOLOGY_PATH)
        resume_skills, res_demo = extract_resume_skills(pdf_bytes, ONTOLOGY_PATH)

        # ── 4. Match & summarise ─────────────────────────────────────────────
        rows    = match_skills(jd_skills, resume_skills)
        summary = build_summary(rows)
        multiplier, bias_logs = check_demographics(jd_demo, res_demo)
        
        biased_score = summary["fit_score_pct"] * multiplier
        summary["fit_score_pct"] = round(min(biased_score, 100.0), 1)
        summary["bias_logs"] = bias_logs

        return jsonify({"summary": summary})

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(debug=True, port=5001)
