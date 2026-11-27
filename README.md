# ResumeAid: An AI-Powered Resume Screening and Job Matching System Using NLP and Semantic Matching

ResumeAid is a full-stack semantic resume-to-job matching platform built for Filipino and international job seekers. Instead of relying on brittle keyword or substring overlap, ResumeAid evaluates the **entire candidate profile**—**Work Experience**, **Skills**, **Education**, **Role Title**, **Granular Job Requirements**, and **O\*NET 31.0 Hierarchical Ontology concepts**—using dense vector embeddings (`sentence-transformers/all-MiniLM-L6-v2`) fused with Wu-Palmer Lowest Common Ancestor (LCA) taxonomy similarity.

> **Important Note for AI Agents & Developers:** This `README.md` serves as the complete architectural, mathematical, and operational specification of the system. Every module, data structure, scoring equation, threshold rationale, API schema, and deployment configuration is documented below.

---

## Table of Contents

1. [System Architecture & End-to-End Pipeline](#1-system-architecture--end-to-end-pipeline)
2. [Complete Repository File Map](#2-complete-repository-file-map)
3. [O\*NET 31.0 Hierarchical Ontology & Knowledge Base](#3-onet-310-hierarchical-ontology--knowledge-base)
4. [Mathematical & Algorithmic Specification (`matching_engine.py`)](#4-mathematical--algorithmic-specification-matching_enginepy)
5. [Hyperparameter & Threshold Reference Table](#5-hyperparameter--threshold-reference-table)
6. [Module-by-Module Technical Breakdown](#6-module-by-module-technical-breakdown)
7. [Core Data Schemas](#7-core-data-schemas)
8. [REST API Specification (`backend/api.py`)](#8-rest-api-specification-backendapipy)
9. [Standalone Defense-Ready Session Logger (`backend/session_logger.py`)](#9-standalone-defense-ready-session-logger-backendsession_loggerpy)
10. [Setup, Local Execution & Live Hybrid Deployment](#10-setup-local-execution--live-hybrid-deployment)
11. [Environment Variables & Configuration](#11-environment-variables--configuration)
12. [Troubleshooting & Privacy Notes](#12-troubleshooting--privacy-notes)

---

## 1. System Architecture & End-to-End Pipeline

```mermaid
flowchart TD
    A["User Uploads PDF/DOCX Resume or Edits Profile in Web UI"] --> B["Stage 1: Resume Parser (backend/resume_parser.py)"]
    B --> C["Stage 2: Resume Health Check & Skill Suggestions (backend/resume_improver.py)"]
    C --> D["Stage 3: 2-Stage O*NET Occupation & Search Query Inference (backend/matching_engine.py)"]
    D --> E["Stage 4: Multi-Source Job Retrieval & SQLite WAL Cache (backend/pipeline.py + job_cache.py)"]
    E --> E1["PhilJobNet Scraper"]
    E --> E2["OnlineJobs.ph Scraper"]
    E --> E3["JSearch RapidAPI (PH/Global)"]
    E --> E4["Adzuna API (15 Countries)"]
    E1 & E2 & E3 & E4 --> F["Stage 5: Holistic 5-Pillar SBERT + O*NET 31.0 Ontology Matcher + Education Penalty"]
    F --> G["Stage 6: Standalone Session Logger (logs/latest_session.txt)"]
    F --> H["Stage 7: Interactive Web UI (Matches Grid, 5-Bar Breakdown Modal, O*NET Concept Links)"]
```

### How a Request Flows Through the System

1. **Ingestion (`api.py` $\to$ `pipeline.py`):**
   - On file upload (`POST /api/analyze`), the uploaded `.pdf` or `.docx` (up to 10 MB) is saved to an isolated temporary directory, parsed, analyzed, and deleted immediately in a `finally` block.
   - On profile edit (`POST /api/rematch`), the user's edited JSON profile (`name`, `email`, `phone`, `skills`, `experience`, `education`) bypasses file parsing via `profile_to_parsed_resume()` and re-ranks jobs directly.
2. **Parsing (`resume_parser.py`):**
   - Extracts text via `pdfplumber` (for PDFs, including multi-column layout handling) or `python-docx` (for DOCX paragraphs and tables).
   - Splits the resume into structured sections (`skills`, `experience`, `education`, `certifications`, `projects`, `summary`, etc.) using `SECTION_HEADER_INDICATORS`.
   - Extracts contact metadata (`name` via header heuristics + spaCy `en_core_web_sm` `PERSON` NER, `email`, `phone`).
   - Separates **high-confidence explicit skills** (`explicit_skills` from dedicated Skills/Highlights sections) from **low-confidence inline mentions** (`inline_skills` spotted in experience/education prose).
3. **Diagnostics & Auto-Enrichment (`resume_improver.py`):**
   - Evaluates a 5-item completeness checklist (`contact`, `skills`, `experience`, `education`, `length`).
   - Scans raw resume text against 9,470 terms from `skill_tree.json` to surface `suggested_skills` (skills mentioned in experience/projects that the candidate forgot to list in their Skills section).
   - If the resume has fewer than 5 explicit skills, `run_pipeline()` temporarily supplements `explicit_skills` with `suggested_skills` (up to 15 items) for that matching run without altering the original file.
4. **Two-Stage Occupation Query Inference (`matching_engine.py` $\to$ `infer_job_title()`):**
   - **Stage 3a:** Encodes a truncation-proof holistic 384-d resume vector (`_build_holistic_resume_query_embedding()`, placing Summary, Experience, and Education ahead of skill lists) and compares it against **1,016 O\*NET SOC occupation profile embeddings** (`title + top occupational skills`).
   - **Stage 3b:** Once the best O\*NET SOC code is selected (if $\cos \ge 0.25$), selects the closest concise (2–3 word), real-world searchable job title for that SOC from **55,283 O\*NET occupation/alternate titles**, stripping bureaucratic Census qualifiers (e.g., *"All Other"*, *"Except"*).
   - Falls back to the top O\*NET-mapped resume skills if occupation confidence is below `0.25`.
5. **Parallel Job Scraping & Caching (`pipeline.py`, `job_cache.py`, `job_attributes.py`, scrapers):**
   - Checks `backend/.cache/job_cache.sqlite3` (SQLite with WAL mode, 12-hour default TTL) per source (`philjobnet`, `onlinejobs`, `adzuna`, `jsearch`).
   - Missing or refreshed sources are scraped concurrently via `ThreadPoolExecutor`.
   - All scrapers implement **automatic 2-word fallback query broadening**: if a 3+ word inferred query returns 0 results, they retry with the first 2 core words.
   - Listings are normalized (work mode, employment type, ISO date, and monthly PHP salary conversion via `job_attributes.py`) and deduplicated by URL and `(title, company)`.
6. **Holistic Multi-Pillar + O\*NET Ontology Matching (`matching_engine.py`):**
   - Pre-computes all resume embeddings once per session (`precompute_resume_embeddings()`).
   - Enriches each job description with O\*NET occupational skills when the job title matches an O\*NET occupation ($\cos \ge 0.55$).
   - Scores every job across **5 resume pillars** (Requirements `35%`, Experience `25%`, Skills `20%`, Education `12%`, Role Title `8%`), fuses the resulting Holistic SBERT score (`70%`) with the **O\*NET 31.0 Wu-Palmer Ontology Score** (`30%` scaled by concept confidence), and applies the **Education Qualification Penalty Multiplier** ($M_{\text{edu}} = 0.45^{\Delta}$ when $\text{req\_edu} > \text{res\_edu}$).
7. **Session Logging (`session_logger.py`):**
   - Writes a human- and defense-readable report to `logs/latest_session.txt` and `logs/session_YYYYMMDD_HHMMSS_<id>.txt`, including an ASCII/Unicode visualization of the candidate's activated O\*NET 31.0 skill tree and step-by-step scoring math.

---

## 2. Complete Repository File Map

```text
ResumeAid/
├── backend/
│   ├── api.py                           # Flask REST API (/api/health, /api/analyze, /api/rematch)
│   ├── pipeline.py                      # End-to-end orchestrator (parsing, query inference, scraping, caching, ranking, logging)
│   ├── matching_engine.py               # Core 3-layer matcher: O*NET grounding, Holistic 5-pillar SBERT, Wu-Palmer ontology, education penalty
│   ├── resume_parser.py                 # PDF (pdfplumber) & DOCX (python-docx) extraction, section splitting, NER contact & skill extraction
│   ├── resume_improver.py               # Resume health check, 6-point checklist, and missing-skill detector (9,470 O*NET terms)
│   ├── session_logger.py                # Standalone defense-ready session report & ASCII O*NET skill tree visualizer
│   ├── build_skill_tree_from_onet.py    # Offline builder that compiles backend/onet_data/*.txt into skill_tree.json, skill_tree_embeddings.pt, occupation_profiles.json
│   ├── philjobnet_scraper.py            # Live scraper for PhilJobNet (philjobnet.gov.ph)
│   ├── onlinejobs_scraper.py            # Live scraper for OnlineJobs.ph (onlinejobs.ph)
│   ├── jsearch_scraper.py               # RapidAPI JSearch client (Google for Jobs aggregator; active for PH searches)
│   ├── job_scraper.py                   # Adzuna REST API client (15 countries)
│   ├── job_attributes.py                # Currency/period salary parser, monthly PHP converter, work mode & employment type detector
│   ├── job_cache.py                     # Thread-safe SQLite WAL job listing cache (12-hour default TTL + stale fallback)
│   ├── build_occupation_profiles.py     # Offline builder that compiles O*NET occupation profiles and title embeddings
│   ├── skill_tree.json                  # Compiled O*NET 31.0 hierarchical skill ontology (11,620 nodes, 12,188 lookup aliases)
│   ├── skill_tree_embeddings.pt         # Pre-computed 11,615 x 384 float32 SBERT tensor for all non-domain O*NET nodes
│   ├── occupation_profiles.json         # Compiled O*NET 31.0 occupation profiles (1,016 SOCs, 55,283 searchable/alternate titles)
│   ├── occupation_title_embeddings.pt   # Pre-computed 55,283 x 384 float32 SBERT tensor for O*NET occupation titles
│   ├── occupation_profile_text_embeddings.pt # Pre-computed 1,016 x 384 float32 SBERT tensor for O*NET SOC profiles
│   ├── .cache/job_cache.sqlite3         # Local SQLite WAL database storing cached job listings (auto-created at runtime)
│   ├── onet_data/                       # Raw O*NET 31.0 tab-delimited database tables (15 files)
│   ├── requirements.txt                 # Python dependencies
│   └── .env.example                     # Template for backend/.env
├── logs/
│   ├── latest_session.txt               # Most recent session computational & ontology log
│   └── session_YYYYMMDD_HHMMSS_<id>.txt # Timestamped session archives
├── fonts/                               # Self-hosted Plus Jakarta Sans & Fraunces web fonts
├── index.html                           # Single-Page Application (Upload, Matches, Resume Editor, Settings, Match Detail Modal)
├── app.js                               # Frontend state, client-side filters/sorting, live profile editor, modal breakdown animations
├── style.css                            # Responsive UI styling with light/dark theme variables
├── start.bat                            # One-click Windows local launcher (creates venv, installs deps, starts API, opens browser)
├── start_live.bat                       # Windows launcher for hybrid live hosting (starts local API + static ngrok tunnel)
├── vercel.json                          # Vercel static frontend configuration & security headers
├── .vercelignore                        # Excludes backend/ and heavy ML files from Vercel static deployment
├── Dockerfile                           # Container image definition (Python 3.11 + CPU PyTorch + Gunicorn on port 7860)
├── .dockerignore                        # Excludes local venvs, caches, and logs from Docker builds
└── README.md                            # Complete system documentation (this file)
```

---

## 3. O\*NET 31.0 Hierarchical Ontology & Knowledge Base

Unlike flat keyword lists, ResumeAid grounds both resumes and job descriptions in a **5-domain, 11,620-node hierarchical ontology** compiled from the **O\*NET 31.0 Database** (`backend/onet_data/`) by `backend/build_skill_tree_from_onet.py`.

### O\*NET 31.0 Tables Used (`backend/onet_data/`)

| O\*NET File | Role in ResumeAid |
| :--- | :--- |
| `Content Model Reference.txt` | Provides hierarchy names and descriptions for domain, category, and element codes (`2.A.*`, `2.B.*`, `2.C.*`, `2.E.*`, `4.A.*`). |
| `Skills.txt` & `Abilities.txt` | Populates `2.A` (Essential Skills) and `2.B` (Transferable Skills) and ranks top skills per SOC occupation. |
| `Knowledge.txt` | Populates `2.C` (Knowledge domains such as Computer & Electronics, Medicine, Accounting, Law). |
| `Work Activities.txt`, `IWA Reference.txt`, `DWA Reference.txt` | Builds the 4-level Work Activities hierarchy: `4.A` Domain $\to$ Category $\to$ Element (Generalized Work Activity) $\to$ IWA (Intermediate Work Activity) $\to$ DWA (Detailed Work Activity). |
| `Technology Skills.txt` & `Tools Used.txt` | Populates `2.E` (Software Skills) and attaches UNSPSC commodity classes and software/tool example leaves (`type: "example"`). |
| `UNSPSC Reference.txt` | Groups software and physical tools under their official UNSPSC category hierarchy. |
| `Task Statements.txt` | Extracts high-frequency occupational action phrases as additional lookup aliases. |
| `Occupation Data.txt`, `Alternate Titles.txt`, `Sample of Reported Titles.txt` | Compiles **1,016 SOC occupation profiles** and **55,127 real-world job titles** into `occupation_profiles.json`. |
| `Education, Training, and Experience.txt` | Provides occupational context during offline taxonomy compilation. |

### Structure of `backend/skill_tree.json`

- **Total Nodes:** `11,620` across 5 top-level domains:
  - `2.A` — **Essential Skills** (Basic content, process, and cognitive abilities)
  - `2.B` — **Transferable Skills** (Cross-functional, social, systems, resource management, and technical skills)
  - `2.C` — **Knowledge** (Academic and professional subject areas)
  - `2.E` — **Software Skills** (UNSPSC technology categories and specific software product leaves)
  - `4.A` — **Work Activities** (Generalized, Intermediate, and Detailed Work Activities performed across occupations)
- **Node Types & Depths:**
  - `domain` (depth `0`; virtual root is depth `-1`, so `_ontology_depth(node_id) = depth + 1` gives `domain = 1`, `category = 2`, `element = 3`, `iwa = 4`, `dwa/example = 4–5`).
  - Each node in `SKILL_TREE_NODES[node_id]` has:
    ```json
    {
      "name": "Data base user interface and query software",
      "type": "skill",
      "domain": "2.E",
      "parent": "2.E.1.b",
      "depth": 2
    }
    ```
- **Alias Index (`SKILL_TREE_INDEX`):** `12,188` normalized lowercase phrases mapping to lists of `node_id`s.
- **Pre-Computed Node Embeddings (`backend/skill_tree_embeddings.pt`):**
  - Stores a `dict` with `"node_ids"` (`list[str]` of length `11,615`, all non-domain nodes) and `"embeddings"` (`torch.FloatTensor` of shape `[11615, 384]`), encoded with `all-MiniLM-L6-v2` using `"<node name>: <parent category name>"` for disambiguation.
  - Loaded via `torch.load(..., weights_only=True)` in ~15 ms at backend startup.

---

## 4. Mathematical & Algorithmic Specification (`matching_engine.py`)

ResumeAid uses the **`sentence-transformers/all-MiniLM-L6-v2`** bi-encoder model (384-dimensional dense vectors) combined with the O\*NET 31.0 tree ontology and an education qualification evaluator.

### Layer 1: O\*NET Skill Tree Grounding & Occupation Inference

1. **Mapping Resume Skills to O\*NET Nodes (`map_skills_to_tree`):**
   - **Exact Lookup:** Checks if the normalized skill exists in `SKILL_TREE_INDEX` (weight `1.0`).
   - **Semantic Fallback:** Encodes unmapped skills with SBERT and computes cosine similarity against all `11,615` node embeddings in `skill_tree_embeddings.pt`.
     - Non-product nodes (`type != "example"`) match if $\cos \ge 0.62$ (`SKILL_TREE_SEMANTIC_THRESHOLD`).
     - Software product leaves (`type == "example"`, e.g., *"Chef"*, *"React"*, *"Go"*) require a stricter $\cos \ge 0.75$ (`SKILL_TREE_SEMANTIC_EXAMPLE_THRESHOLD`) so ordinary English words like *"Cooking"* ($\cos = 0.711$ with DevOps tool *"Chef"*) are never misclassified as software brands.
2. **Upward Category Expansion (`expand_skills_with_categories`):**
   - For every matched O\*NET node, walks up its `parent` pointers and appends ancestor skill/category names (excluding top-level `domain` nodes) to the candidate's skill list. For example, `"MySQL"` automatically expands to include `"Data base user interface and query software"`.
3. **Two-Stage Occupation Query Inference (`infer_job_title`):**
   - Encodes all resume segments (Skills + Experience + Education + Other sections) into $v_{\text{resume}} \in \mathbb{R}^{384}$.
   - Computes $\cos(v_{\text{resume}}, v_{\text{occ}})$ against all 1,016 SOC profiles in `occupation_profiles.json`.
   - If the top SOC has $\cos \ge 0.25$ (`JOB_TITLE_INFERENCE_THRESHOLD`), `_select_searchable_title()` selects the closest 2–3 word real-world alternate title within that SOC and singularizes plural nouns (e.g., *"Web Developers"* $\to$ *"Web Developer"*).
4. **Job Description Occupational Enrichment (`expand_job_description_with_occupation`):**
   - Compares a job listing's title against all 55,127 O\*NET titles. If $\cos \ge 0.55$ (`OCCUPATION_MATCH_THRESHOLD`), appends:
     `Related occupational skills: <top_element_1> / <top_element_2> / ...`
     so terse job posts still carry occupational context.

---

### Layer 2a: Holistic 5-Pillar SBERT Semantic Score ($S_{\text{semantic}}$)

To evaluate the **entire resume** rather than isolated keywords, ResumeAid computes five distinct pillar scores (each on a `0–100` scale):

#### Pillar 1: Granular Requirement-to-Resume Alignment ($S_{\text{req}}$, weight `0.35`)
- The job description is split into requirement clauses $R = \{r_1, \dots, r_m\}$ via `split_into_requirements()`.
- The resume is split into segments $S = \{s_1, \dots, s_n\}$ across **Skills (expanded) + Experience lines + Education lines + Other sections** (`build_resume_segments(parsed_resume, include_education=True)`).
- For each job requirement $r_i$, its best-matching resume segment score is:
  $$s_i = \max_{j \in \{1,\dots,n\}} \cos\big(\mathbf{e}(r_i), \mathbf{e}(s_j)\big)$$
- Instead of averaging $\text{mean}(s_i)$ with $\max(s_i)$ (which would allow a single 1-word overlap to pull the score halfway to 100%), ResumeAid blends the **overall requirement mean (`65%`)** with the **Top-3 requirement mean (`35%`)**:
  $$S_{\text{req}} = \text{clip}_{[0, 100]}\!\left(\Big(0.65 \cdot \frac{1}{m}\sum_{i=1}^{m} s_i + 0.35 \cdot \frac{1}{k}\sum_{r \in \text{TopK}(s, k=\min(3, m))} r\Big) \times 100\right)$$

#### Pillar 2: Work Experience Alignment ($S_{\text{exp}}$, weight `0.25`)
- Evaluates the candidate's dedicated **Experience** section at both the document level and the individual bullet/line level:
  - $D_{\text{exp}} = \text{clip}_{[0,100]}\big(\cos(\mathbf{e}(\text{experience\_full}), \mathbf{e}(\text{job\_description})) \times 100\big)$
  - $C_{\text{exp}} = \text{ReqCoverage}(\mathbf{E}_{\text{exp\_bullets}}, \mathbf{E}_{\text{job\_requirements}})$ using the same $0.65 \cdot \text{mean} + 0.35 \cdot \text{Top3}$ coverage operator over experience bullets.
  $$S_{\text{exp}} = 0.45 \cdot D_{\text{exp}} + 0.55 \cdot C_{\text{exp}} \quad (\text{or } 0.0 \text{ if no experience is listed})$$

#### Pillar 3: Skills Alignment ($S_{\text{skills}}$, weight `0.20`)
- Evaluates the candidate's O\*NET-expanded **Skills** section at both the whole-profile level and individual skill-to-requirement coverage level:
  - $D_{\text{skills}} = \text{clip}_{[0,100]}\big(\cos(\mathbf{e}(\text{expanded\_skills\_text}), \mathbf{e}(\text{job\_description})) \times 100\big)$
  - $C_{\text{skills}} = \text{ReqCoverage}(\mathbf{E}_{\text{expanded\_skill\_items}}, \mathbf{E}_{\text{job\_requirements}})$
  $$S_{\text{skills}} = 0.45 \cdot D_{\text{skills}} + 0.55 \cdot C_{\text{skills}} \quad (\text{or } 0.0 \text{ if no skills are listed})$$

#### Pillar 4: Education Alignment ($S_{\text{edu}}$, weight `0.12`)
- Computes **Academic Field Semantic Similarity** ($F_{\text{edu}} \in [0, 100]$) by blending full education section similarity and best education line similarity against the job description:
  $$F_{\text{edu}} = 0.50 \cdot \cos\big(\mathbf{e}(\text{edu\_full}), \mathbf{e}(\text{jd})\big)\times 100 + 0.50 \cdot \max_{\ell} \cos\big(\mathbf{e}(\text{edu\_line}_\ell), \mathbf{e}(\text{jd})\big)\times 100$$
- Combines $F_{\text{edu}}$ with qualification level satisfaction (`req_edu_level` vs. `res_edu_level`):
  - If `req_edu_level == 0` (no education level specified by job):
    $$S_{\text{edu}} = \begin{cases} 0.40 \times 100 + 0.60 \cdot F_{\text{edu}} & \text{if resume has education text} \\ 60.0 & \text{if resume lists no education} \end{cases}$$
  - If `req_edu_level > 0` and `res_edu_level >= req_edu_level` (candidate meets/exceeds required education):
    $$S_{\text{edu}} = 0.45 \times 100 + 0.55 \cdot F_{\text{edu}}$$
  - If `req_edu_level > res_edu_level` (deficit $\Delta = \text{req\_edu\_level} - \text{res\_edu\_level} \ge 1$):
    $$S_{\text{edu}} = \big(0.30 \times 100 + 0.70 \cdot F_{\text{edu}}\big) \times 0.45^{\Delta}$$

#### Pillar 5: Role Title Alignment ($S_{\text{title}}$, weight `0.08`)
- Measures how closely the candidate's complete resume vector aligns with the target job title:
  $$S_{\text{title}} = \text{clip}_{[0, 100]}\!\Big(\cos\big(\mathbf{e}(\text{full\_resume\_segments}), \mathbf{e}(\text{job\_title})\big) \times 100\Big)$$

#### Combining the 5 Pillars into $S_{\text{semantic}}$
$$S_{\text{semantic}} = 0.35 \cdot S_{\text{req}} + 0.25 \cdot S_{\text{exp}} + 0.20 \cdot S_{\text{skills}} + 0.12 \cdot S_{\text{edu}} + 0.08 \cdot S_{\text{title}}$$
*(If `job_title` is empty, the remaining four weights are normalized by $1 / 0.92$ so they sum to $1.00$.)*

---

### Layer 2b: O\*NET 31.0 Ontology-Guided Scoring ($S_{\text{ontology}}$)

1. **Concept Extraction (`extract_resume_concepts` & `extract_job_concepts`):**
   - Maps resume skills, experience lines, and education lines onto O\*NET tree nodes $C_{\text{res}} = \{(c, w_c)\}$.
   - Maps job requirement clauses onto O\*NET tree nodes $C_{\text{job}} = \{(q, w_q)\}$.
   - In free-text clauses, single-word software brand leaves (`type == "example"`) are masked out (`-1.0`) from semantic matching and greedy phrase scans so ordinary words inside sentences never trigger software product nodes.
   - Appended O\*NET occupation profile skills carry reduced weight $w_q = 0.25$ (`ONTOLOGY_ENRICHMENT_WEIGHT`) and skip `type == "example"` nodes.
2. **Wu-Palmer Hierarchical Similarity (`wu_palmer_similarity`):**
   - For any job concept $q$ and resume concept $c$, finds their **Lowest Common Ancestor ($\text{LCA}(q, c)$)** in the O\*NET tree:
     $$\text{WuP}(q, c) = \begin{cases} 1.0 & \text{if } q = c \\ \dfrac{2 \cdot \text{depth}(\text{LCA}(q, c))}{\text{depth}(q) + \text{depth}(c)} & \text{if } \text{depth}(\text{LCA}(q, c)) \ge 2 \\ 0.0 & \text{if } \text{depth}(\text{LCA}(q, c)) < 2 \end{cases}$$
   - Requiring $\text{depth}(\text{LCA}) \ge 2$ (`ONTOLOGY_MIN_LCA_DEPTH = 2`, i.e., at least a shared Category rather than just a broad Domain like *"Software Skills"*) prevents two unrelated tools (such as *PostgreSQL* and *Adobe Photoshop*) from receiving similarity credit just for both being software.
3. **Weighted Ontology Score & Confidence (`compute_ontology_score`):**
   $$S_{\text{ontology}} = \frac{\sum_{(q, w_q) \in C_{\text{job}}} w_q \cdot \max_{(c, w_c) \in C_{\text{res}}} \big(\text{WuP}(q, c) \cdot w_c\big)}{\sum_{(q, w_q) \in C_{\text{job}}} w_q} \times 100$$
   $$\text{confidence} = \min\!\left(1.0,\; \frac{\sum_{q \in C_{\text{job}}^{\text{own\_text}}} w_q}{3.0}\right)$$
4. **Confidence-Weighted Score Fusion (`fuse_scores`):**
   $$w_{\text{eff}} = 0.30 \times \text{confidence}, \qquad S_{\text{pre-penalty}} = (1 - w_{\text{eff}}) \cdot S_{\text{semantic}} + w_{\text{eff}} \cdot S_{\text{ontology}}$$

---

### Layer 3: Education Qualification Gate & Drastic Deficit Penalty ($M_{\text{edu}}$)

ResumeAid classifies both the candidate's highest completed education (`detect_resume_education_level`) and the job listing's required education (`detect_required_education`) into a 5-tier ordinal scale:

| Level Integer | Constant | Label | Examples |
| :---: | :--- | :--- | :--- |
| `0` | `EDU_NONE` | `None` | Job does not specify an education requirement, or resume has no education section |
| `1` | `EDU_HIGH_SCHOOL` | `"High School Graduate"` | High school diploma, Senior High School (SHS), K-12, STEM/ABM/HUMSS/GAS/TVL |
| `2` | `EDU_VOCATIONAL_OR_UNDERGRAD` | `"Vocational / College Undergraduate"` | TESDA NC I–IV, Associate/Diploma, College Level, `"3rd Year"`, `"2023–Present"`, ongoing degree |
| `3` | `EDU_BACHELOR` | `"Bachelor's / College Graduate"` | Completed BS/BA/AB degree, 4-year college graduate, licensed CPA/RN/Engineer/LET |
| `4` | `EDU_POSTGRAD` | `"Master's / Postgraduate"` | Master's (MS, MA, MBA), Doctorate (PhD, EdD, MD) |

#### Rules & Penalty Formula (`compute_education_evaluation`)

1. **No Education Requirement in Job Listing ($\text{req\_edu} = 0$):**
   - **Included in matches** (`education_qualified = True`, $\Delta = 0$, $M_{\text{edu}} = 1.00$, `0%` penalty).
2. **Candidate Meets or Exceeds Job Education Requirement ($\text{req\_edu} > 0$ and $\text{res\_edu} \ge \text{req\_edu}$):**
   - **Included in matches** (`education_qualified = True`, $\Delta = 0$, $M_{\text{edu}} = 1.00$, `0%` penalty).
3. **Job Education Requirement $>$ Resume Education Level ($\Delta = \text{req\_edu} - \text{res\_edu} \ge 1$):**
   - **Still included in matches** (`education_qualified = False`), never dropped or hidden, but receives an exponential decay penalty ($M_{\text{edu}} = 0.45^{\Delta}$):

| Deficit $\Delta = \text{req\_edu} - \text{res\_edu}$ | Example Scenario | Multiplier $M_{\text{edu}} = 0.45^{\Delta}$ | Match Reduction | Example (`60.0%` Pre-Penalty $\to$ Final) |
| :---: | :--- | :---: | :---: | :---: |
| $\Delta = 0$ | No degree required, or Resume meets/exceeds required degree | `1.0000x` | **0.0%** (No penalty) | `60.0%` $\to$ **`60.0%`** |
| $\Delta = 1$ | Bachelor's required (`3`) vs. Undergrad/Vocational resume (`2`) | `0.4500x` | **-55.0% reduction** | `60.0%` $\to$ **`27.0%`** |
| $\Delta = 2$ | Bachelor's required (`3`) vs. High School resume (`1`), or Master's (`4`) vs. Undergrad (`2`) | `0.2025x` | **-79.8% reduction** | `60.0%` $\to$ **`12.2%`** |
| $\Delta = 3$ | Bachelor's required (`3`) vs. No education listed (`0`), or Master's (`4`) vs. High School (`1`) | `0.0911x` | **-90.9% reduction** | `60.0%` $\to$ **`5.5%`** |
| $\Delta = 4$ | Master's/PhD required (`4`) vs. No education listed (`0`) | `0.0410x` | **-95.9% reduction** | `60.0%` $\to$ **`2.5%`** |

$$\boxed{S_{\text{final}} = \text{round}\big(S_{\text{pre-penalty}} \times M_{\text{edu}},\; 1\big)}$$

---

## 5. Hyperparameter & Threshold Reference Table

Every constant in `backend/matching_engine.py` has been empirically calibrated for `all-MiniLM-L6-v2` (384-d cosine space):

| Constant | Value | Purpose & Calibration Rationale |
| :--- | :---: | :--- |
| `SKILL_TREE_SEMANTIC_THRESHOLD` | `0.62` | Minimum cosine similarity to map an unindexed resume skill phrase to a non-product O\*NET node. True 1–3 word skill synonyms fall in `0.62–0.86`, while unrelated pairs fall below `0.55`. |
| `SKILL_TREE_SEMANTIC_EXAMPLE_THRESHOLD` | `0.75` | Stricter threshold for software product leaves (`type == "example"`) so ordinary words (e.g., *"Cooking"* vs. DevOps tool *"Chef"* at `0.711`) are never mapped to software brands. |
| `SKILL_TREE_SEMANTIC_TOP_K` | `2` | Maximum O\*NET nodes attached per semantic skill lookup (captures a specific node and its immediate parent/sibling without noise). |
| `OCCUPATION_MATCH_THRESHOLD` | `0.55` | Minimum title-to-title cosine similarity to match a job listing title to one of the 55,127 O\*NET titles for occupational skill enrichment. |
| `JOB_TITLE_INFERENCE_THRESHOLD` | `0.25` | Minimum cosine similarity between the multi-sentence resume paragraph embedding and a compact O\*NET SOC profile blurb (`title + top skills`). Asymmetric text lengths naturally produce cosines in `0.30–0.65` for valid matches. |
| `HOLISTIC_WEIGHT_REQUIREMENTS` | `0.35` | Share of $S_{\text{semantic}}$ from clause-by-clause requirement alignment ($S_{\text{req}}$). |
| `HOLISTIC_WEIGHT_EXPERIENCE` | `0.25` | Share of $S_{\text{semantic}}$ from work experience alignment ($S_{\text{exp}}$). |
| `HOLISTIC_WEIGHT_SKILLS` | `0.20` | Share of $S_{\text{semantic}}$ from O\*NET-expanded skills alignment ($S_{\text{skills}}$). |
| `HOLISTIC_WEIGHT_EDUCATION` | `0.12` | Share of $S_{\text{semantic}}$ from academic field relevance and qualification attainment ($S_{\text{edu}}$). |
| `HOLISTIC_WEIGHT_TITLE` | `0.08` | Share of $S_{\text{semantic}}$ from role title alignment ($S_{\text{title}}$). |
| `ONTOLOGY_WEIGHT` | `0.30` | Maximum weight of the O\*NET Wu-Palmer ontology score ($S_{\text{ontology}}$) in final fusion (`70%` SBERT / `30%` Ontology at full confidence). |
| `ONTOLOGY_CONCEPT_THRESHOLD` | `0.60` | Minimum cosine similarity to map a free-text experience or requirement clause to a non-product O\*NET node. |
| `ONTOLOGY_CONCEPT_TOP_K` | `2` | Top-$K$ O\*NET concepts extracted per free-text segment. |
| `ONTOLOGY_MIN_LCA_DEPTH` | `2` | Minimum tree depth of the Lowest Common Ancestor (`0=root`, `1=domain`, `2=category`). Prevents unrelated concepts that only share a top-level domain from scoring $>0$. |
| `ONTOLOGY_ENRICHMENT_WEIGHT` | `0.25` | Relative weight of O\*NET occupational enrichment skills compared to explicit job description requirements (`1.0`). |
| `ONTOLOGY_FULL_CONFIDENCE_WEIGHT` | `3.0` | Total own-text job concept weight required for `confidence = 1.0` (full `0.30` ontology fusion weight). |
| `EDU_DEFICIT_DECAY` | `0.45` | Multiplicative penalty base per education level deficit ($M_{\text{edu}} = 0.45^{\Delta}$ when $\text{req\_edu} > \text{res\_edu}$). |

---

## 6. Module-by-Module Technical Breakdown

### `backend/resume_parser.py`
- **Supported Formats:** `.pdf` (`pdfplumber`) and `.docx` (`python-docx`, reading both document paragraphs and table cells).
- **Layout & Column Reconstruction:** Detects multi-column PDF layouts by analyzing horizontal word gaps and clusters words into left/right columns before line assembly.
- **Section Splitting (`split_into_sections`):** Matches standalone section headers against `SECTION_PATTERNS` (`education`, `experience`, `skills`, `certifications`, `projects`, `summary`, `awards`, `references`, `personal`, `languages`, `interests`). Strips dates and noise tokens from headers before matching.
- **Two-Tier Skill Extraction (`extract_skills`):**
  - `explicit_skills`: Delimiter-split items (`comma`, `pipe`, `bullet`, `newline`, `semicolon`) from the dedicated `skills` section, filtered against narrative sentences (`> 6` words or `> 48` chars), job-history fragments, and `NON_SKILL_PHRASES`.
  - `inline_skills`: Dictionary scan over the full resume text for UI suggestions only (`Found elsewhere in your resume`).

### `backend/resume_improver.py`
- **Vocabulary (`_load_skill_vocabulary`):** Loads 9,470 normalized skill and tool terms from `backend/skill_tree.json` (`type in {"skill", "example", "dwa"}`, 1–4 words) plus `EXTRA_COMMON_SKILLS`.
- **`analyze_parsed_resume(parsed_resume, filepath)`:** Returns `(issues, suggestions, suggested_skills)`. Checks for missing contact fields, missing sections, low skill count (`< 5`), short experience descriptions (`< 20` words), and unpromoted skills found in experience prose.
- **`build_checklist(parsed_resume)`:** Builds the 6-item status list (`ok`, `warn`, `missing`) for `name`, `email`, `phone`, `skills`, `experience`, and `education` rendered in the UI's Resume Check card.

### `backend/philjobnet_scraper.py`, `onlinejobs_scraper.py`, `jsearch_scraper.py`, `job_scraper.py`
- **`philjobnet_scraper.py`:** Scrapes `https://philjobnet.gov.ph/job-vacancies/` via `BeautifulSoup`. Extracts job title, company, location, salary, work mode, employment type, posted date, and detail text.
- **`onlinejobs_scraper.py`:** Scrapes `https://www.onlinejobs.ph/jobseekers/jobsearch` (respecting crawl delays, max 6 detailed fetches per query).
- **`jsearch_scraper.py`:** Queries `https://jsearch.p.rapidapi.com/search` (Google for Jobs aggregator) when `JSEARCH_API_KEY` is set in `backend/.env`. Automatically included for Philippines (`country="ph"`) searches since Adzuna does not cover PH.
- **`job_scraper.py`:** Queries the Adzuna API (`https://api.adzuna.com/v1/api/jobs/{country}/search/1`) across 15 supported countries (`gb`, `us`, `au`, `ca`, `de`, `fr`, `in`, `nl`, `nz`, `sg`, `za`, `br`, `pl`, `it`, `at`) and provides shared metadata normalizers (`infer_work_mode`, `infer_employment_type`, `normalize_date`).
- **2-Word Fallback Broadening:** Every scraper automatically retries with `' '.join(query.split()[:2])` if a 3+ word search query returns 0 listings.

### `backend/job_attributes.py`
- Parses free-text salary strings (e.g., `"₱25,000 - ₱35,000/month"`, `"$8/hr"`, `"USD 1,200/mo"`) and structured API salary fields into a standardized dictionary with `currency`, `min`, `max`, `period` (`hour`, `day`, `week`, `month`, `year`), `is_estimate`, and approximate **`monthly_php_min` / `monthly_php_max`**, and normalizes `work_mode`, `employment_type`, and ISO `posted_at` dates.

### `backend/job_cache.py`
- Stores scraped listings in `backend/.cache/job_cache.sqlite3` (SQLite with `PRAGMA journal_mode=WAL`).
- **Cache Key:** `v2:{source_lower}:{query_lower}:{country_lower}`.
- **Freshness TTL:** `12.0` hours (`DEFAULT_TTL_HOURS`, configurable via `JOB_CACHE_TTL_HOURS`). If a live scrape fails or returns 0 results, `get_job_listings()` falls back to stale cached entries (`allow_stale=True`) before falling back to `SAMPLE_JOB_LISTINGS`.

---

## 7. Core Data Schemas

### `parsed_resume` Dictionary
```json
{
  "name": "Juan Dela Cruz",
  "email": "juan@example.com",
  "phone": "0917 123 4567",
  "skills": ["Python", "React", "SQL", "Docker", "Agile"],
  "explicit_skills": ["Python", "React", "SQL", "Docker", "Agile"],
  "inline_skills": ["Git", "Linux"],
  "education": "Cavite State University, BS Computer Science (2023)",
  "experience": "Software Engineer at TechCorp Manila. Built web dashboards with React and Python.",
  "detected_section_names": ["skills", "education", "experience"],
  "raw_sections": {
    "header": "Juan Dela Cruz\njuan@example.com",
    "skills": "Python, React, SQL, Docker, Agile",
    "education": "Cavite State University, BS Computer Science (2023)",
    "experience": "Software Engineer at TechCorp Manila. Built web dashboards with React and Python."
  }
}
```

### Ranked Job Match Object (`matches[i]` in API Response)
```json
{
  "title": "Full-Stack Web Developer",
  "company": "Acme Digital",
  "location": "Makati, Metro Manila",
  "description": "Looking for a web developer experienced in React, Python, SQL, and Docker...",
  "url": "https://...",
  "source": "onlinejobs",
  "work_mode": "remote",
  "employment_type": "full_time",
  "posted_at": "2026-11-20",
  "salary": {
    "currency": "PHP",
    "min": 35000,
    "max": 50000,
    "period": "month",
    "is_estimate": false,
    "monthly_php_min": 35000,
    "monthly_php_max": 50000
  },
  "match_score": 68.4,
  "relative_score": 100.0,
  "education_qualified": true,
  "required_education": "Bachelor's / College Graduate",
  "comment": "Good match — solid overlap across skills, experience, and qualifications. Directly mentioned skills that match the listing: Python, React, SQL, Docker. O*NET-related strengths: React, Python, Data management and query software.",
  "breakdown": {
    "requirement_score": 72.1,
    "experience_score": 64.5,
    "skills_score": 69.0,
    "education_score": 74.2,
    "title_score": 55.8,
    "semantic_score": 68.6,
    "ontology_score": 67.9,
    "ontology_confidence": 1.0,
    "pre_penalty_score": 68.4,
    "edu_multiplier": 1.0,
    "edu_deficit": 0,
    "edu_penalty_pct": 0.0,
    "edu_field_sim": 62.2,
    "resume_education": "Bachelor's / College Graduate",
    "required_education": "Bachelor's / College Graduate",
    "matched_skills": ["Python", "React", "SQL", "Docker"],
    "ontology_links": [
      {
        "resume_concept": "React",
        "job_concept": "React",
        "shared_concept": "React",
        "relation": "same concept",
        "similarity": 100.0,
        "resume_evidence": "React",
        "job_evidence": "experienced in React"
      }
    ]
  }
}
```

---

## 8. REST API Specification (`backend/api.py`)

| Method | Endpoint | Content-Type | Description |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/health` | `application/json` | Health probe. Returns `{"status": "ok"}`. |
| `GET` | `/api/session-log` | `text/plain` | Returns or downloads (`?download=1`) the latest computational session log (`logs/latest_session.txt`). |
| `POST` | `/api/analyze` | `multipart/form-data` | Uploads a PDF/DOCX resume, parses it, runs diagnostics, fetches/caches jobs, ranks matches, and writes a session log. |
| `POST` | `/api/rematch` | `application/json` | Re-runs query inference, job retrieval (cached), and holistic ranking from an in-browser edited profile without re-uploading the file. |

### `POST /api/analyze` Form Fields
- `resume` *(required)*: `.pdf` or `.docx` file (max 10 MB).
- `country` *(optional)*: 2-letter ISO country code (`ph`, `gb`, `us`, `au`, `ca`, `sg`, `nz`, `in`, `de`, `fr`, `nl`, `it`, `pl`, `at`, `za`, `br`). Defaults to `gb` in backend or user's selected setting in frontend.
- `source` *(optional)*: `"all"` (default), `"philjobnet"`, `"onlinejobs"`, `"adzuna"`, or `"jsearch"`.
- `query` *(optional)*: Explicit search query override (if omitted, inferred automatically from the resume).
- `refresh` *(optional)*: `"true"` or `"false"` (bypasses the 6-hour SQLite job cache when `"true"`).

### `POST /api/rematch` JSON Request Body
```json
{
  "profile": {
    "name": "Juan Dela Cruz",
    "email": "juan@example.com",
    "phone": "0917 123 4567",
    "skills": ["Python", "React", "SQL", "Docker"],
    "experience": "Software Engineering Intern at TechCorp...",
    "education": "BS Computer Science, Cavite State University"
  },
  "country": "ph",
  "source": "all",
  "refresh": false
}
```

---

## 9. Standalone Defense-Ready Session Logger (`backend/session_logger.py`)

Every call to `run_pipeline()` or `run_pipeline_from_profile()` invokes `session_logger.write_session_log()`, which generates two UTF-8 report files in `logs/`:
- `logs/latest_session.txt` (always overwritten with the most recent run)
- `logs/session_YYYYMMDD_HHMMSS_<session_id>.txt` (permanent archive per run)

The session log is completely decoupled from `matching_engine.py` and contains **7 defense-ready sections**:
1. **Parsed Resume & Candidate Profile:** Candidate name, detected education level (`0..4`), detected sections, explicit skills, inline mentions, and health issues.
2. **Resume O\*NET 31.0 Skill Tree Visualization:** An ASCII/Unicode hierarchical tree (`├──`, `└──`, `│`) showing every O\*NET domain, category, skill, IWA/DWA, and tool activated by the candidate's resume, annotated with the exact resume evidence and similarity score (`<== Resume: "React" [EXACT, sim=1.00]`).
3. **Occupation Inference & Job Retrieval:** Top-3 closest O\*NET SOC occupations with cosine scores, inferred search query, and cache vs. live scraper hit breakdown.
4. **Computational Scoring Formulas:** Full mathematical reference for the 5-pillar Holistic SBERT score, Wu-Palmer LCA ontology similarity, confidence-weighted fusion, and education deficit penalty $M_{\text{edu}} = 0.45^{\Delta}$.
5. **Final Ranked Job Leaderboard:** Compact table comparing `Final%`, `SBERT%`, `Onto%`, `Req%`, `Exp%`, `Skl%`, `Edu%`, and `EduMult` across all ranked jobs.
6. **Detailed Scoring Breakdown (Top 5 Jobs):** Exact step-by-step arithmetic substitution for each top job, matched O\*NET occupation enrichment, top Wu-Palmer LCA concept links, and top requirement-to-resume SBERT alignments.
7. **System Self-Evaluation & Threshold Justification:** Automated audit explaining why `#1` outranked `#N`, score discrimination spread, and theoretical justification for every threshold constant.

---

## 10. Setup, Local Execution & Live Hybrid Deployment

### Option A: One-Click Local Launch on Windows (`start.bat`)
1. Clone or extract the `ResumeAid` folder on **Windows 10 / 11** with **Python 3.10–3.13** installed.
2. Double-click **`start.bat`**.
3. On first launch, `start.bat` automatically creates `.venv`, installs `backend/requirements.txt`, downloads `en_core_web_sm` and `all-MiniLM-L6-v2`, creates `backend/.env` from `backend/.env.example`, starts the Flask server on `http://127.0.0.1:5000`, and opens `index.html`.

### Option B: Manual CLI Setup
```powershell
cd backend
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
Copy-Item .env.example .env
.\.venv\Scripts\python.exe api.py
```

### Option C: Rebuilding the O\*NET 31.0 Skill Tree & Embeddings (Optional)
`backend/skill_tree.json`, `backend/skill_tree_embeddings.pt`, and `backend/occupation_profiles.json` are already pre-compiled and committed. If you modify `backend/build_skill_tree_from_onet.py` or update `backend/onet_data/`, rebuild them with:
```powershell
.\.venv\Scripts\python.exe backend\build_skill_tree_from_onet.py
```

### Option D: Hybrid Live Deployment (Vercel Frontend + Static ngrok Tunnel)
Because PyTorch + Sentence-BERT + live scrapers run best on a full machine without serverless cold-start limits:
1. **Frontend (Vercel):** Hosted as a static site via `vercel.json` and `.vercelignore`. In `app.js`, when `window.location.hostname` is not `localhost` / `127.0.0.1`, API requests automatically route to `https://undoing-eligible-canal.ngrok-free.dev` with the `'ngrok-skip-browser-warning': '1'` header.
2. **Backend + Tunnel (`start_live.bat`):** Double-clicking `start_live.bat` starts `backend/api.py` on port `5000` and launches `ngrok http --domain=undoing-eligible-canal.ngrok-free.dev 5000`.

---

## 11. Environment Variables & Configuration (`backend/.env`)

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `ADZUNA_APP_ID` | Optional Adzuna API Application ID (<https://developer.adzuna.com/>) | Empty |
| `ADZUNA_APP_KEY` | Optional Adzuna API Application Key | Empty |
| `JSEARCH_API_KEY` | Optional RapidAPI key for JSearch (used for PH & global Google-for-Jobs listings) | Empty |
| `CORS_ORIGINS` | Comma-separated allowed origins for Flask-CORS | `*` |
| `HOST` | Flask bind address | `127.0.0.1` |
| `PORT` | Flask port | `5000` |
| `FLASK_DEBUG` | Enables Flask debug mode when set to `1` | `0` |

---

## 12. Troubleshooting & Privacy Notes

- **Backend unreachable in browser:** Verify the terminal running `api.py` is open and `http://localhost:5000/api/health` returns `{"status": "ok"}`.
- **Scanned / Image-only PDFs:** ResumeAid extracts embedded digital text via `pdfplumber` and does not run OCR on scanned images; export a text-based PDF or DOCX for accurate parsing.
- **Privacy by Design:** Uploaded resume files are written to an ephemeral `tempfile.mkdtemp()` directory and deleted immediately in a `finally` block after parsing. The SQLite database (`backend/job_cache.db`) only caches public job listings—never uploaded resumes.
