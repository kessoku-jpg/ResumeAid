"""
Semantic Matching Engine
------------------------
Compares a parsed resume against a job description using a 3-layer architecture:
1. DATA GROUNDING (O*NET skill tree + occupation enrichment)
2. SCORING
   2a. Semantic (Sentence-BERT embeddings + cosine similarity)
   2b. Ontology-guided (resume & job mapped onto O*NET tree concepts,
       compared by Wu-Palmer similarity), fused with 2a
3. EXPLANATION (Human-readable comments + ontology links)
"""

import json
import os
import re

from sentence_transformers import SentenceTransformer, util


# =======================================================================
# MODEL — loaded once at import time (loading it repeatedly is slow).
# 'all-MiniLM-L6-v2' is a good default: small, fast, and accurate
# enough for this kind of matching.
# =======================================================================

MODEL_NAME = "all-MiniLM-L6-v2"


def _load_model(name):
    """
    Loads from the local Hugging Face cache first so startup works offline
    and doesn't ping the Hub. Only downloads (one-time, ~90 MB) if the
    model isn't cached yet.
    """
    try:
        return SentenceTransformer(name, local_files_only=True)
    except Exception:
        print(f"[matching_engine] '{name}' not cached locally — downloading (one-time, needs internet)...")
        return SentenceTransformer(name)


model = _load_model(MODEL_NAME)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


# =======================================================================
# LAYER 1a: SKILL TREE — specific skill -> full O*NET ancestor path
# =======================================================================
#
# Primary source: skill_tree.json, built by build_skill_tree_from_onet.py
# from the O*NET 31.0 database in ../onet. It keeps O*NET's Content Model
# hierarchy (Domain -> Category -> Element -> Example, and for work
# activities GWA -> IWA -> DWA), so a resume skill expands into its whole
# path instead of a single flat category:
#
#   "jira" -> project management software -> business function specific
#             software -> software skills
#
# Skills that aren't an exact key in the tree are placed in it by
# embedding similarity against every node name (SKILL_TREE_SEMANTIC_*).
#
# Fallback: the small hand-typed dictionary below, which fills gaps for
# generic phrasing like "computer skills".

_SKILL_TREE_PATH = os.path.join(_THIS_DIR, "skill_tree.json")
_SKILL_TREE_EMBEDDINGS_PATH = os.path.join(_THIS_DIR, "skill_tree_embeddings.pt")

# Minimum cosine similarity for placing an unknown skill on a tree node,
# and how many nodes it may attach to. Skill names are short, so this is
# calibrated like OCCUPATION_MATCH_THRESHOLD rather than document scoring.
SKILL_TREE_SEMANTIC_THRESHOLD = 0.62
SKILL_TREE_SEMANTIC_TOP_K = 2
# Software "example" leaves are product names (e.g. "Chef" is DevOps
# software, not cooking), so semantic hits on them need to be stronger.
SKILL_TREE_SEMANTIC_EXAMPLE_THRESHOLD = 0.75

# Depth 0 = domain ("Software Skills", "Knowledge"...). Domains are very
# generic, so they're only added for exact hits, never semantic ones.
_SKILL_TREE_SEMANTIC_MIN_DEPTH = 1

try:
    with open(_SKILL_TREE_PATH, encoding="utf-8") as f:
        _skill_tree = json.load(f)
    SKILL_TREE_NODES = _skill_tree["nodes"]
    SKILL_TREE_INDEX = _skill_tree["index"]
    del _skill_tree
except FileNotFoundError:
    SKILL_TREE_NODES, SKILL_TREE_INDEX = {}, {}

FALLBACK_SKILL_TAXONOMY = {
    "computer skills": [
        "java", "python", "c++", "c#", "javascript", "html", "css", "sql",
        "kotlin", "swift", "php", "typescript", "programming", "coding",
        "software development", "excel",
    ],
    "technical skills": [
        "java", "python", "c++", "c#", "javascript", "sql", "docker",
        "kubernetes", "aws", "azure", "git", "linux", "networking",
    ],
    "programming": [
        "java", "python", "c++", "c#", "javascript", "kotlin", "swift",
        "php", "typescript", "ruby", "go",
    ],
    "communication skills": [
        "public speaking", "presentation", "writing", "documentation",
        "customer service", "interpersonal skills",
    ],
    "leadership": [
        "team lead", "project management", "mentoring", "supervised",
        "managed a team", "led a team",
    ],
}


def get_skill_tree_path(node_id, include_self=True):
    """Returns node names from node_id up to its domain root, lowercase."""
    path = []
    node = SKILL_TREE_NODES.get(node_id)
    if node and not include_self:
        parent_id = node.get("parent")
        node = SKILL_TREE_NODES.get(parent_id) if parent_id else None
    while node:
        path.append(node["name"].lower())
        parent_id = node.get("parent")
        node = SKILL_TREE_NODES.get(parent_id) if parent_id else None
    return path


_SKILL_TREE_NODE_IDS = None
_SKILL_TREE_NODE_EMBEDDINGS = None


def _get_skill_tree_embeddings():
    """Lazily builds/caches one embedding per tree node name (first call only)."""
    global _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS
    if _SKILL_TREE_NODE_IDS is not None:
        return _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS

    node_ids = [nid for nid, n in SKILL_TREE_NODES.items()
                if n.get("depth", 0) >= _SKILL_TREE_SEMANTIC_MIN_DEPTH]
    if not node_ids:
        _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS = [], None
        return _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS

    import torch
    if os.path.exists(_SKILL_TREE_EMBEDDINGS_PATH):
        try:
            cached = torch.load(_SKILL_TREE_EMBEDDINGS_PATH, weights_only=False)
            if cached.get("node_ids") == node_ids:
                _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS = node_ids, cached["embeddings"]
                return _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS
        except Exception:
            pass  # stale/unreadable cache — rebuild below

    print(f"[matching_engine] Embedding {len(node_ids)} skill tree nodes (one-time, cached)...")
    names = [SKILL_TREE_NODES[nid]["name"] for nid in node_ids]
    embeddings = model.encode(names, convert_to_tensor=True, show_progress_bar=False, batch_size=256)
    try:
        torch.save({"node_ids": node_ids, "embeddings": embeddings}, _SKILL_TREE_EMBEDDINGS_PATH)
    except Exception:
        pass

    _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS = node_ids, embeddings
    return _SKILL_TREE_NODE_IDS, _SKILL_TREE_NODE_EMBEDDINGS


# skill (lowercase) -> list of implied category names; avoids re-encoding
# the same skill for every resume / every call.
_SKILL_EXPANSION_CACHE = {}


def _normalize_skill(skill):
    return re.sub(r"\s+", " ", skill.lower()).strip(" .,;:-•*")


def map_skills_to_tree(skills):
    """
    Places each skill on the O*NET skill tree.
    Returns {skill_lower: [(node_id, score, how)]} where how is
    'exact' (alias lookup) or 'semantic' (embedding nearest neighbours).
    """
    placements = {}
    unknown = []
    for skill in skills:
        key = _normalize_skill(skill)
        if not key or key in placements:
            continue
        node_ids = SKILL_TREE_INDEX.get(key)
        if node_ids:
            placements[key] = [(nid, 1.0, "exact") for nid in node_ids]
        else:
            placements[key] = []
            unknown.append(key)

    if unknown:
        node_ids, node_embeddings = _get_skill_tree_embeddings()
        if node_embeddings is not None:
            query = model.encode(unknown, convert_to_tensor=True, show_progress_bar=False)
            sims = util.cos_sim(query, node_embeddings)
            k = min(SKILL_TREE_SEMANTIC_TOP_K, len(node_ids))
            top_scores, top_idx = sims.topk(k, dim=1)
            for row, key in enumerate(unknown):
                for score, idx in zip(top_scores[row].tolist(), top_idx[row].tolist()):
                    node_id = node_ids[idx]
                    threshold = (SKILL_TREE_SEMANTIC_EXAMPLE_THRESHOLD
                                 if SKILL_TREE_NODES[node_id]["type"] == "example"
                                 else SKILL_TREE_SEMANTIC_THRESHOLD)
                    if score >= threshold:
                        placements[key].append((node_id, round(score, 3), "semantic"))

    return placements


def _expand_with_skill_tree(skills_lower):
    implied = set()
    todo = [s for s in skills_lower if s not in _SKILL_EXPANSION_CACHE]
    if todo:
        for key, hits in map_skills_to_tree(todo).items():
            names = []
            for node_id, _score, how in hits:
                # Exact hit: the skill IS the node, so add its canonical
                # name + ancestors. Semantic hit: the node is a nearby
                # concept, so add it + ancestors (minus the generic domain).
                path = get_skill_tree_path(node_id)
                if how == "semantic":
                    path = path[:-1] or path
                names.extend(path)
            _SKILL_EXPANSION_CACHE[key] = list(dict.fromkeys(names))
    for key in skills_lower:
        implied.update(_SKILL_EXPANSION_CACHE.get(key, []))
    return implied


def expand_skills_with_categories(skills):
    """
    Expands resume skills with their O*NET skill-tree ancestors (exact alias
    hits + semantic placement of unknown skills) and generic fallback categories.
    """
    skills_lower = {_normalize_skill(s) for s in skills if s and s.strip()}
    skills_lower.discard("")

    implied = _expand_with_skill_tree(skills_lower) if SKILL_TREE_NODES else set()

    for category, related_terms in FALLBACK_SKILL_TAXONOMY.items():
        if category in implied:
            continue
        if any(term in skills_lower for term in related_terms):
            implied.add(category)

    implied -= skills_lower  # don't duplicate skills already listed
    return list(skills) + sorted(implied)


# =======================================================================
# LAYER 1b: OCCUPATION PROFILES — job title -> real important skills
# =======================================================================
#
# Loaded from occupation_profiles.json, built by running
# build_occupation_profiles.py against O*NET's Occupation Data /
# Alternate Titles / Skills / Knowledge / Abilities files.

_OCCUPATION_PROFILES_PATH = os.path.join(_THIS_DIR, "occupation_profiles.json")
_OCCUPATION_TITLE_CACHE_PATH = os.path.join(_THIS_DIR, "occupation_title_embeddings.pt")

try:
    with open(_OCCUPATION_PROFILES_PATH, encoding="utf-8") as f:
        OCCUPATION_PROFILES = json.load(f)
except FileNotFoundError:
    OCCUPATION_PROFILES = {}

# Minimum title-to-title similarity required before trusting an
# occupation match enough to inject its skills. Titles are short, so
# this is calibrated differently than the main document matching —
# print real similarity scores from find_best_occupation() on your own
# job titles and adjust this if it's rejecting good matches or
# accepting bad ones.
OCCUPATION_MATCH_THRESHOLD = 0.55


def _build_occupation_title_index():
    """Builds a cached flat list of (title, soc_code) pairs and their embeddings."""
    if not OCCUPATION_PROFILES:
        return [], None

    title_entries = []
    for soc_code, profile in OCCUPATION_PROFILES.items():
        title_entries.append((profile["title"], soc_code))
        for alt_title in profile.get("alt_titles", []):
            title_entries.append((alt_title, soc_code))

    if os.path.exists(_OCCUPATION_TITLE_CACHE_PATH):
        try:
            import torch
            cached = torch.load(_OCCUPATION_TITLE_CACHE_PATH, weights_only=False)
            if cached.get("count") == len(title_entries):
                return title_entries, cached["embeddings"]
        except Exception:
            pass  # cache unreadable/stale — rebuild below

    titles_only = [t[0] for t in title_entries]
    embeddings = model.encode(titles_only, convert_to_tensor=True, show_progress_bar=False)

    try:
        import torch
        torch.save({"count": len(title_entries), "embeddings": embeddings}, _OCCUPATION_TITLE_CACHE_PATH)
    except Exception:
        pass  # caching is a nice-to-have, not required

    return title_entries, embeddings


_OCCUPATION_TITLE_ENTRIES, _OCCUPATION_TITLE_EMBEDDINGS = _build_occupation_title_index()


def find_best_occupation(job_title):
    """Returns the best matching O*NET occupation for a job title, or None."""
    if not job_title or _OCCUPATION_TITLE_EMBEDDINGS is None:
        return None

    query_embedding = model.encode(job_title, convert_to_tensor=True)
    similarities = util.cos_sim(query_embedding, _OCCUPATION_TITLE_EMBEDDINGS)[0]

    best_idx = int(similarities.argmax())
    best_score = similarities[best_idx].item()
    if best_score < OCCUPATION_MATCH_THRESHOLD:
        return None

    _title_text, soc_code = _OCCUPATION_TITLE_ENTRIES[best_idx]
    return soc_code, OCCUPATION_PROFILES[soc_code], best_score


# =======================================================================
# RESUME -> JOB TITLE inference (the other direction from find_best_occupation)
# =======================================================================
#
# find_best_occupation goes: job title -> matching occupation.
# infer_job_title goes: resume -> likely occupation -> a search query.
# This is what makes job search actually automatic instead of requiring
# a manually-typed query — the resume's own skills/experience tell us
# what to search for.

_OCCUPATION_PROFILE_TEXT_CACHE_PATH = os.path.join(_THIS_DIR, "occupation_profile_text_embeddings.pt")

# Lower than OCCUPATION_MATCH_THRESHOLD on purpose: this compares a
# whole resume's worth of skills/experience text against a short
# "title + top skills" profile blurb — structurally different text
# lengths naturally score lower than title-vs-title comparisons even
# for a good match. Print real scores via infer_job_title() on your
# own resumes and adjust this if it's too strict/loose.
JOB_TITLE_INFERENCE_THRESHOLD = 0.25


def _build_occupation_profile_text_index():
    """Builds and caches one embedding per occupation representing its title and top skills."""
    if not OCCUPATION_PROFILES:
        return [], None

    soc_codes = list(OCCUPATION_PROFILES.keys())
    profile_texts = []
    for soc_code in soc_codes:
        profile = OCCUPATION_PROFILES[soc_code]
        elements_text = ", ".join(profile.get("top_elements", []))
        profile_texts.append(f"{profile['title']}. Skills: {elements_text}")

    if os.path.exists(_OCCUPATION_PROFILE_TEXT_CACHE_PATH):
        try:
            import torch
            cached = torch.load(_OCCUPATION_PROFILE_TEXT_CACHE_PATH, weights_only=False)
            if cached.get("count") == len(soc_codes):
                return soc_codes, cached["embeddings"]
        except Exception:
            pass

    embeddings = model.encode(profile_texts, convert_to_tensor=True, show_progress_bar=False)

    try:
        import torch
        torch.save({"count": len(soc_codes), "embeddings": embeddings}, _OCCUPATION_PROFILE_TEXT_CACHE_PATH)
    except Exception:
        pass

    return soc_codes, embeddings


_OCCUPATION_PROFILE_SOC_CODES, _OCCUPATION_PROFILE_TEXT_EMBEDDINGS = _build_occupation_profile_text_index()


_CENSUS_QUALIFIER_RE = re.compile(
    r",|\band\b|\bor\b|\ball other\b|\bfirst-line\b|\bexcept\b|\bincluding\b|/",
    re.IGNORECASE,
)
_PLURAL_ROLE_WORDS = {
    "developers": "Developer",
    "specialists": "Specialist",
    "analysts": "Analyst",
    "representatives": "Representative",
    "engineers": "Engineer",
    "managers": "Manager",
    "clerks": "Clerk",
    "technicians": "Technician",
    "nurses": "Nurse",
    "accountants": "Accountant",
    "auditors": "Auditor",
    "designers": "Designer",
    "programmers": "Programmer",
    "administrators": "Administrator",
    "architects": "Architect",
    "coordinators": "Coordinator",
    "assistants": "Assistant",
    "officers": "Officer",
    "supervisors": "Supervisor",
    "operators": "Operator",
    "workers": "Worker",
    "teachers": "Teacher",
    "instructors": "Instructor",
    "directors": "Director",
    "consultants": "Consultant",
    "scientists": "Scientist",
    "keyers": "Encoder",
}


def _singularize_job_title(title: str) -> str:
    """Converts O*NET plural occupation titles ('Software Developers') into singular search queries."""
    words = title.strip().split()
    if not words:
        return title
    last_lower = words[-1].lower()
    if last_lower in _PLURAL_ROLE_WORDS:
        words[-1] = _PLURAL_ROLE_WORDS[last_lower]
    return " ".join(words)


def _select_searchable_title(soc_code: str, query_embedding) -> str:
    """
    Two-stage semantic title selection:
    Once Stage 1 identifies the O*NET SOC occupation, Stage 2 selects a
    concise, real-world singular job title from that occupation so external
    job board search bars aren't fed verbose census category names like
    'Bookkeeping, Accounting, and Auditing Clerks'.
    """
    profile = OCCUPATION_PROFILES.get(soc_code, {})
    official = profile.get("title", "")
    clean_official = _singularize_job_title(official)
    official_words = clean_official.split()

    # If the official title is already a clean 1-2 word industry title
    # (e.g. "Software Developer", "Graphic Designer", "Civil Engineer"), use it.
    if (
        1 <= len(official_words) <= 2
        and not _CENSUS_QUALIFIER_RE.search(clean_official)
        and "keyers" not in official.lower()
    ):
        return clean_official

    # Otherwise, rank concise (2-3 word) real-world alternate titles for this SOC
    # against the resume embedding and pick the closest one.
    if _OCCUPATION_TITLE_EMBEDDINGS is not None:
        candidate_idxs = [
            i for i, (t, s) in enumerate(_OCCUPATION_TITLE_ENTRIES)
            if s == soc_code
            and "(" not in t
            and not _CENSUS_QUALIFIER_RE.search(t)
            and 2 <= len(t.split()) <= 3
        ]
        if candidate_idxs:
            sims = util.cos_sim(query_embedding, _OCCUPATION_TITLE_EMBEDDINGS[candidate_idxs])[0]
            best_local = int(sims.argmax())
            best_alt = _OCCUPATION_TITLE_ENTRIES[candidate_idxs[best_local]][0]
            return _singularize_job_title(best_alt)

    # Fallback: strip anything after a comma and singularize
    short_official = official.split(",")[0].strip()
    return _singularize_job_title(short_official)


def _build_holistic_resume_query_embedding(parsed_resume):
    """
    Builds a truncation-proof 384-d resume vector for occupation inference and
    holistic document matching. Because all-MiniLM-L6-v2 truncates at 256 tokens,
    placing verbose O*NET software category expansions at the start of a single
    string would cut off Experience and Education. Instead, we put Summary,
    Experience, and Education first, and blend the full-text embedding with
    dedicated section embeddings so no resume section is ever lost to truncation.
    """
    import torch
    import torch.nn.functional as F

    raw_sections = parsed_resume.get("raw_sections") or {}
    summary = (raw_sections.get("summary") or raw_sections.get("professional summary") or "").strip()
    experience = (parsed_resume.get("experience") or "").strip()
    education = (parsed_resume.get("education") or "").strip()
    explicit_skills = parsed_resume.get("explicit_skills") or parsed_resume.get("skills") or []
    skills_str = ", ".join(explicit_skills[:25])

    ordered_parts = [p for p in (summary[:400], experience[:900], education[:350], skills_str) if p]
    if not ordered_parts:
        segments = build_resume_segments(parsed_resume)
        if not segments:
            return None
        ordered_parts = [". ".join(segments[:30])]

    primary_emb = model.encode("\n".join(ordered_parts), convert_to_tensor=True, show_progress_bar=False)

    section_vecs = [primary_emb]
    section_weights = [0.45]
    if experience:
        section_vecs.append(model.encode(experience[:1200], convert_to_tensor=True, show_progress_bar=False))
        section_weights.append(0.25)
    if education:
        section_vecs.append(model.encode(education[:600], convert_to_tensor=True, show_progress_bar=False))
        section_weights.append(0.15)
    if skills_str:
        section_vecs.append(model.encode(skills_str, convert_to_tensor=True, show_progress_bar=False))
        section_weights.append(0.15)

    stacked = torch.stack(section_vecs, dim=0)
    w_tensor = torch.tensor(section_weights, dtype=stacked.dtype, device=stacked.device).unsqueeze(1)
    combined = (stacked * w_tensor).sum(dim=0)
    return F.normalize(combined, p=2, dim=0)


def rank_occupations_for_resume(parsed_resume, k=5):
    """Top-k O*NET occupations for a resume as [(soc_code, title, cosine_score)]."""
    if _OCCUPATION_PROFILE_TEXT_EMBEDDINGS is None:
        return []

    query_embedding = _build_holistic_resume_query_embedding(parsed_resume)
    if query_embedding is None:
        return []

    similarities = util.cos_sim(query_embedding, _OCCUPATION_PROFILE_TEXT_EMBEDDINGS)[0]
    top_vals, top_idxs = similarities.topk(min(k, len(_OCCUPATION_PROFILE_SOC_CODES)))
    ranked = []
    for val, idx in zip(top_vals.tolist(), top_idxs.tolist()):
        soc_code = _OCCUPATION_PROFILE_SOC_CODES[int(idx)]
        ranked.append((soc_code, OCCUPATION_PROFILES[soc_code]["title"], float(val)))
    return ranked


def infer_job_title(parsed_resume):
    """
    Infers the most likely job title to search for based on resume content.
    Uses 2-stage semantic inference:
      1. Matches truncation-proof holistic resume vector against O*NET occupation profiles (SOC).
      2. Selects the closest concise real-world job title within that SOC.
    """
    if _OCCUPATION_PROFILE_TEXT_EMBEDDINGS is None:
        return None

    query_embedding = _build_holistic_resume_query_embedding(parsed_resume)
    if query_embedding is None:
        return None

    similarities = util.cos_sim(query_embedding, _OCCUPATION_PROFILE_TEXT_EMBEDDINGS)[0]
    best_idx = int(similarities.argmax())
    best_score = float(similarities[best_idx].item())
    if best_score < JOB_TITLE_INFERENCE_THRESHOLD:
        return None

    soc_code = _OCCUPATION_PROFILE_SOC_CODES[best_idx]
    searchable_title = _select_searchable_title(soc_code, query_embedding)
    return searchable_title, best_score


def expand_job_description_with_occupation(job_title, job_description):
    """Appends top occupational skills to the job description if the title matches O*NET."""
    match = find_best_occupation(job_title)
    if match is None:
        return job_description

    _soc_code, profile, _score = match
    top_elements = profile.get("top_elements", [])
    if not top_elements:
        return job_description

    enrichment = "Related occupational skills: " + " / ".join(top_elements)
    return job_description + "\n" + enrichment


# =======================================================================
# LAYER 2: SEMANTIC SCORING — embeddings + cosine similarity ONLY.
# No keyword/substring matching happens anywhere below this point.
# =======================================================================

def _is_noise_segment(segment):
    """Filters out noise segments (e.g., bare numbers) before embedding."""
    stripped = segment.strip(" -•*\t")
    if not stripped:
        return True
    if re.fullmatch(r'\d+(\s*(and|to|-|–|—)\s*\d+)?', stripped, re.IGNORECASE):
        return True
    return False


# =======================================================================
# EDUCATION QUALIFICATION & PENALTY COMPUTATION
# - If a job listing does NOT specify an education level (EDU_NONE), it is
#   included normally with no penalty (multiplier = 1.0).
# - If a job listing requires a higher education level than the resume has
#   (req_edu_level > resume_edu_level), the job is STILL included in matches
#   (never hard-excluded), but its final match percentage is drastically
#   reduced by EDU_DEFICIT_DECAY ** (req_edu_level - resume_edu_level).
# - The candidate's Education section is always included in semantic and
#   ontology matching so their degree/field of study informs every match.
# =======================================================================

EDU_NONE = 0
EDU_HIGH_SCHOOL = 1
EDU_VOCATIONAL_OR_UNDERGRAD = 2
EDU_BACHELOR = 3
EDU_POSTGRAD = 4

# Multiplicative decay per education level deficit (delta = req_level - resume_level):
#   delta = 1 -> 0.45x (-55.0% reduction)
#   delta = 2 -> 0.2025x (-79.8% reduction)
#   delta = 3 -> 0.0911x (-90.9% reduction)
#   delta = 4 -> 0.0410x (-95.9% reduction)
EDU_DEFICIT_DECAY = 0.45

# Holistic Resume Matching Pillar Weights (sum = 1.00):
# Balances the whole resume across Requirements, Experience, Skills, Education, and Role Title.
HOLISTIC_WEIGHT_REQUIREMENTS = 0.35
HOLISTIC_WEIGHT_EXPERIENCE = 0.25
HOLISTIC_WEIGHT_SKILLS = 0.20
HOLISTIC_WEIGHT_EDUCATION = 0.12
HOLISTIC_WEIGHT_TITLE = 0.08

EDU_LABELS = {
    EDU_NONE: None,
    EDU_HIGH_SCHOOL: "High School Graduate",
    EDU_VOCATIONAL_OR_UNDERGRAD: "Vocational / College Undergraduate",
    EDU_BACHELOR: "Bachelor's / College Graduate",
    EDU_POSTGRAD: "Master's / Postgraduate",
}

_RESUME_POSTGRAD_RE = re.compile(
    r"\b(master\s+of|master'?s\b|m\.s\.|m\.a\.|\bmba\b|ph\.?d\.?\b|doctor\s+of|doctorate)\b",
    re.IGNORECASE,
)
_RESUME_BACHELOR_RE = re.compile(
    r"\b("
    r"bachelor|baccalaureate|b\.s\.|b\.a\.|"
    r"bs\s+(?:in\s+)?[a-z]|ba\s+(?:in\s+)?[a-z]|ab\s+(?:in\s+)?[a-z]|"
    r"bscs|bsit|bsis|bsba|bsa|bsn|bsee|bsme|bsce|bsece|bsed|beed|bshm|bstm|"
    r"college\s+graduate|university\s+graduate|degree\s+holder|"
    r"cum\s+laude|magna\s+cum\s+laude|summa\s+cum\s+laude"
    r")\b",
    re.IGNORECASE,
)
_RESUME_UNDERGRAD_MARKER_RE = re.compile(
    r"\b("
    r"undergraduate|college\s+level|currently\s+enrolled|ongoing|in\s+progress|"
    r"currently\s+(?:a\s+)?(?:full[- ]?time\s+|part[- ]?time\s+)?student|"
    r"expected\s+graduation|expected\s+to\s+graduate|incomplete|"
    r"1st\s+year|2nd\s+year|3rd\s+year|4th\s+year|"
    r"first\s+year|second\s+year|third\s+year|fourth\s+year"
    r")\b|"
    r"\b20\d{2}\s*[-–—]\s*(?:present|current|ongoing)\b",
    re.IGNORECASE,
)
_RESUME_VOCATIONAL_RE = re.compile(
    r"\b(associate|diploma|vocational|tesda|nc\s*[i1234v]+|national\s+certificate|college\s+level|undergraduate)\b",
    re.IGNORECASE,
)
_RESUME_HIGH_SCHOOL_RE = re.compile(
    r"\b(high\s+school|senior\s+high|junior\s+high|\bshs\b|\bjhs\b|secondary|k-?12|\bstem\b|\babm\b|\bhumss\b|\bgas\b|\btvl\b)\b",
    re.IGNORECASE,
)

# Job description patterns for required education level
_JOB_NO_DEGREE_RE = re.compile(
    r"\b(no\s+degree\s+required|degree\s+not\s+required|without\s+a\s+degree|regardless\s+of\s+educational|any\s+educational\s+attainment)\b",
    re.IGNORECASE,
)
_JOB_HIGH_SCHOOL_OK_RE = re.compile(
    r"\b(high\s+school\s+(?:or\s+vocational\s+)?graduate|senior\s+high\s+school|\bshs\s+graduate|at\s+least\s+high\s+school|open\s+to\s+high\s+school|high\s+school\s+diploma)\b",
    re.IGNORECASE,
)
_JOB_UNDERGRAD_OR_VOC_OK_RE = re.compile(
    r"\b("
    r"college\s+level|college\s+undergraduate|undergraduates?\s+(?:are\s+)?welcome|open\s+to\s+undergrad|"
    r"at\s+least\s+(?:1st|2nd|3rd|first|second|third)\s+year|completed\s+at\s+least\s+\d+\s+years?\s+in\s+college|"
    r"vocational\s+(?:or\s+high\s+school\s+)?graduate|associate'?s?\s+degree|tesda\s+[a-z0-9\s]*nc\s*[i1234v]+"
    r")\b",
    re.IGNORECASE,
)
_JOB_POSTGRAD_REQ_RE = re.compile(
    r"\b(master'?s\s+degree|master\s+of\s+[a-z]+|\bmba\s+required|ph\.?d\.?\s+required|doctorate\s+degree|post[- ]?graduate\s+degree)\b",
    re.IGNORECASE,
)
_JOB_BACHELOR_REQ_RE = re.compile(
    r"\b("
    r"bachelor'?s?(?:\s+degree|\s+of\b)|baccalaureate|b\.s\.\s+in|b\.a\.\s+in|"
    r"bs\s+in\s+[a-z]+|ba\s+in\s+[a-z]+|bs/ba\b|"
    r"college\s+graduate|university\s+graduate|degree\s+holder|college\s+degree|university\s+degree|"
    r"(?<!associate\s)(?<!associate's\s)(?<!master\s)(?<!master's\s)(?<!doctorate\s)(?<!no\s)degree\s+in\s+[a-z]{2,}|"
    r"4[- ]year\s+(?:college\s+)?(?:course|degree)|four[- ]year\s+(?:college\s+)?(?:course|degree)|"
    r"graduate\s+of\s+(?:any\s+)?(?:a\s+)?(?:4[- ]year|four[- ]year|bachelor|college|bs\b|ba\b|ab\b)|"
    r"(?:accountancy|accounting|finance|business|marketing|engineering|computer\s+science|information\s+technology|"
    r"nursing|medical\s+technology|pharmacy|psychology|education|hospitality|tourism|architecture|hrm)\s+graduate|"
    r"licensed\s+(?:civil|mechanical|electrical|electronics|chemical)\s+engineer|"
    r"licensed\s+registered\s+nurse|registered\s+nurse\b|licensed\s+rmt\b|"
    r"\bcpa\b|certified\s+public\s+accountant|\blet\s+passer\b|licensed\s+professional\s+teacher"
    r")\b",
    re.IGNORECASE,
)


def detect_resume_education_level(parsed_resume):
    """
    Infers the candidate's highest completed education level from parsed_resume['education'].
    Returns (level_int, label_str).
    """
    edu_text = (parsed_resume.get("education") or "").strip()
    if not edu_text:
        return EDU_NONE, EDU_LABELS[EDU_NONE]

    if _RESUME_POSTGRAD_RE.search(edu_text):
        return EDU_POSTGRAD, EDU_LABELS[EDU_POSTGRAD]

    if _RESUME_BACHELOR_RE.search(edu_text):
        # Check each bachelor's entry together with its immediately following school/date line
        # (resumes frequently put "Bachelor of Science in CS" on line 1 and "University | 2024-Present" on line 2).
        lines = [ln.strip() for ln in edu_text.split("\n") if ln.strip()]
        bachelor_indices = [i for i, ln in enumerate(lines) if _RESUME_BACHELOR_RE.search(ln)]
        if not bachelor_indices:
            if _RESUME_UNDERGRAD_MARKER_RE.search(edu_text):
                return EDU_VOCATIONAL_OR_UNDERGRAD, EDU_LABELS[EDU_VOCATIONAL_OR_UNDERGRAD]
            return EDU_BACHELOR, EDU_LABELS[EDU_BACHELOR]

        for idx in bachelor_indices:
            entry_window = lines[idx]
            if idx + 1 < len(lines) and not _RESUME_BACHELOR_RE.search(lines[idx + 1]):
                entry_window += " " + lines[idx + 1]
            if not _RESUME_UNDERGRAD_MARKER_RE.search(entry_window):
                # If there is only a single bachelor entry and an undergrad marker appears
                # elsewhere in the education block (e.g., "currently a full-time student"),
                # treat the candidate as a current undergraduate rather than a graduate.
                if len(bachelor_indices) == 1 and _RESUME_UNDERGRAD_MARKER_RE.search(edu_text):
                    continue
                return EDU_BACHELOR, EDU_LABELS[EDU_BACHELOR]
        return EDU_VOCATIONAL_OR_UNDERGRAD, EDU_LABELS[EDU_VOCATIONAL_OR_UNDERGRAD]

    if _RESUME_VOCATIONAL_RE.search(edu_text):
        return EDU_VOCATIONAL_OR_UNDERGRAD, EDU_LABELS[EDU_VOCATIONAL_OR_UNDERGRAD]

    if _RESUME_HIGH_SCHOOL_RE.search(edu_text):
        return EDU_HIGH_SCHOOL, EDU_LABELS[EDU_HIGH_SCHOOL]

    # Non-empty education section without specific keywords defaults to high school / undergrad
    return EDU_VOCATIONAL_OR_UNDERGRAD, EDU_LABELS[EDU_VOCATIONAL_OR_UNDERGRAD]


def detect_required_education(job_description, job_title=""):
    """
    Checks whether a job listing requires a specific education level.
    Returns (level_int, label_str). Returns (0, None) if the listing does not
    specify an education requirement.
    """
    text = f"{job_title or ''}\n{job_description or ''}"
    if not text.strip() or _JOB_NO_DEGREE_RE.search(text):
        return EDU_NONE, None

    # Explicit openness to high school or vocational/undergrad sets the floor
    if _JOB_HIGH_SCHOOL_OK_RE.search(text):
        return EDU_HIGH_SCHOOL, EDU_LABELS[EDU_HIGH_SCHOOL]
    if _JOB_UNDERGRAD_OR_VOC_OK_RE.search(text) and not _JOB_BACHELOR_REQ_RE.search(text):
        return EDU_VOCATIONAL_OR_UNDERGRAD, EDU_LABELS[EDU_VOCATIONAL_OR_UNDERGRAD]

    if _JOB_BACHELOR_REQ_RE.search(text):
        return EDU_BACHELOR, EDU_LABELS[EDU_BACHELOR]

    if _JOB_POSTGRAD_REQ_RE.search(text):
        return EDU_POSTGRAD, EDU_LABELS[EDU_POSTGRAD]

    return EDU_NONE, None


def _extract_education_segments(parsed_resume):
    """Returns cleaned lines from the resume's Education section."""
    edu_text = (parsed_resume.get("education") or "").strip()
    if not edu_text:
        return []
    segments = []
    for line in edu_text.split("\n"):
        line = line.strip(" -\t•")
        if line and len(line) > 3 and not _is_noise_segment(line):
            segments.append(line)
    return segments


def _extract_experience_segments(parsed_resume):
    """Returns cleaned lines/bullets from the resume's Experience section."""
    exp_text = (parsed_resume.get("experience") or "").strip()
    if not exp_text:
        return []
    segments = []
    for line in exp_text.split("\n"):
        line = line.strip(" -\t•")
        if line and len(line) > 3 and not _is_noise_segment(line):
            segments.append(line)
    return segments


def _resume_text_lines(parsed_resume, include_education=True):
    """Experience, education, and other free-text section lines (everything except the skills list)."""
    text_blocks = []
    if parsed_resume.get("experience"):
        text_blocks.append(parsed_resume["experience"])
    if include_education and parsed_resume.get("education"):
        text_blocks.append(parsed_resume["education"])
    covered_keys = {"skills", "explicit_skills", "inline_skills", "education", "experience"}
    for section_name, content in parsed_resume.get("raw_sections", {}).items():
        if section_name in ("header",) or not content or section_name in covered_keys:
            continue
        text_blocks.append(content)

    lines = []
    for block in text_blocks:
        for line in block.split("\n"):
            line = line.strip(" -\t•")
            if line and len(line) > 3 and not _is_noise_segment(line):
                lines.append(line)
    return lines


def build_resume_segments(parsed_resume, include_education=True):
    """Extracts resume segments for matching from explicit skills, experience, education, and other sections."""
    segments = []

    explicit_skills = parsed_resume.get("explicit_skills")
    if explicit_skills is None:
        explicit_skills = parsed_resume.get("skills", [])  # backward compatibility

    if explicit_skills:
        expanded_skills = expand_skills_with_categories(explicit_skills)
        segments.extend(s for s in expanded_skills if not _is_noise_segment(s))

    segments.extend(_resume_text_lines(parsed_resume, include_education))
    return segments


def split_into_requirements(job_description):
    """Splits job description into individual requirement chunks."""
    sentence_parts = re.split(r'[.\n;•]+', job_description)

    chunks = []
    for sentence in sentence_parts:
        for piece in sentence.split(","):
            cleaned = piece.strip()
            cleaned = re.sub(r'^(and|or|with|using|including)\s+', '', cleaned, flags=re.IGNORECASE)
            if len(cleaned) > 3:
                chunks.append(cleaned)

    return chunks


# In-memory LRU-like caches for job requirements and job descriptions
_REQUIREMENT_EMBEDDINGS_CACHE = {}
_JD_EMBEDDINGS_CACHE = {}


def precompute_resume_embeddings(parsed_resume):
    """
    Pre-computes all Sentence-BERT embeddings for a parsed resume once across
    every resume pillar (Skills, Experience, Education, Holistic Segments, and O*NET Ontology).
    """
    resume_segments_with_edu = build_resume_segments(parsed_resume, include_education=True)
    segment_embeddings_with_edu = (
        model.encode(resume_segments_with_edu, convert_to_tensor=True)
        if resume_segments_with_edu else None
    )

    edu_level, edu_label = detect_resume_education_level(parsed_resume)
    edu_text = (parsed_resume.get("education") or "").strip()
    edu_segments = _extract_education_segments(parsed_resume)
    edu_emb = model.encode(edu_text, convert_to_tensor=True) if edu_text else None
    edu_line_embs = model.encode(edu_segments, convert_to_tensor=True) if edu_segments else None

    explicit_skills = list(parsed_resume.get("explicit_skills") or [])
    if not explicit_skills:
        explicit_skills = list(parsed_resume.get("skills") or [])
    elif len(explicit_skills) < 5 and parsed_resume.get("inline_skills"):
        seen_low = {s.lower() for s in explicit_skills}
        for inl in parsed_resume.get("inline_skills") or []:
            if inl.lower() not in seen_low:
                explicit_skills.append(inl)
                seen_low.add(inl.lower())
            if len(explicit_skills) >= 15:
                break

    skills_emb = None
    skill_seg_embs = None
    if explicit_skills:
        expanded = [s for s in expand_skills_with_categories(explicit_skills) if not _is_noise_segment(s)]
        if expanded:
            skills_text = ", ".join(expanded)
            skills_emb = model.encode(skills_text, convert_to_tensor=True)
            skill_seg_embs = model.encode(expanded, convert_to_tensor=True)

    experience = (parsed_resume.get("experience") or "").strip()
    if not experience:
        raw_secs = parsed_resume.get("raw_sections") or {}
        experience = "\n".join(
            str(v).strip() for k, v in raw_secs.items()
            if any(w in k for w in ("project", "accomplishment", "achievement", "summary", "work")) and v
        ).strip()
    exp_segments = _extract_experience_segments({**parsed_resume, "experience": experience})
    exp_emb = model.encode(experience, convert_to_tensor=True) if experience else None
    exp_line_embs = model.encode(exp_segments, convert_to_tensor=True) if exp_segments else None

    resume_text_emb = _build_holistic_resume_query_embedding(parsed_resume)
    if resume_text_emb is None and resume_segments_with_edu:
        resume_text = ". ".join(resume_segments_with_edu)
        resume_text_emb = model.encode(resume_text, convert_to_tensor=True)

    return {
        "resume_segments": resume_segments_with_edu,
        "segment_embeddings": segment_embeddings_with_edu,
        "resume_segments_with_edu": resume_segments_with_edu,
        "segment_embeddings_with_edu": segment_embeddings_with_edu,
        "edu_level": edu_level,
        "edu_label": edu_label,
        "edu_text": edu_text,
        "edu_emb": edu_emb,
        "edu_line_embs": edu_line_embs,
        "skills": explicit_skills,
        "skills_emb": skills_emb,
        "skill_seg_embs": skill_seg_embs,
        "experience": experience,
        "exp_emb": exp_emb,
        "exp_line_embs": exp_line_embs,
        "resume_text_emb": resume_text_emb,
        "ontology_concepts": extract_resume_concepts(parsed_resume, include_education=True),
    }


def _get_requirement_embeddings(requirements):
    """Encodes job requirement chunks, reusing the in-memory cache."""
    req_cache_key = " || ".join(requirements)
    requirement_embeddings = _REQUIREMENT_EMBEDDINGS_CACHE.get(req_cache_key)
    if requirement_embeddings is None:
        requirement_embeddings = model.encode(requirements, convert_to_tensor=True)
        if len(_REQUIREMENT_EMBEDDINGS_CACHE) < 2000:
            _REQUIREMENT_EMBEDDINGS_CACHE[req_cache_key] = requirement_embeddings
    return requirement_embeddings


def _requirement_coverage_score(requirement_embeddings, target_embeddings) -> float:
    """
    Computes how well a set of resume section embeddings covers the job's requirements.
    Uses 0.65 * mean(best_per_req) + 0.35 * top3_mean(best_per_req) so single-word
    hits cannot spike the score while strong core matches are rewarded.
    """
    if requirement_embeddings is None or target_embeddings is None:
        return 0.0
    grid = util.cos_sim(requirement_embeddings, target_embeddings)
    best_per_req = grid.max(dim=1).values
    mean_score = best_per_req.mean().item()
    top_k = min(3, int(best_per_req.numel()))
    top_k_score = best_per_req.topk(top_k).values.mean().item()
    blended = 0.65 * mean_score + 0.35 * top_k_score
    return round(max(0.0, min(100.0, blended * 100.0)), 1)


def compute_semantic_match_score(resume_segments, job_description, return_details=False,
                                 precomputed_segment_embeddings=None):
    """
    Computes granular requirement-to-resume semantic match score using Sentence-BERT.
    Aggregates requirement scores via 0.65 * mean + 0.35 * top_3_mean to prevent
    a single keyword overlap from inflating the overall requirement match.
    """
    requirements = split_into_requirements(job_description)
    if not requirements or (not resume_segments and precomputed_segment_embeddings is None):
        return (0.0, []) if return_details else 0.0

    requirement_embeddings = _get_requirement_embeddings(requirements)

    if precomputed_segment_embeddings is not None:
        segment_embeddings = precomputed_segment_embeddings
    else:
        segment_embeddings = model.encode(resume_segments, convert_to_tensor=True)

    similarity_grid = util.cos_sim(requirement_embeddings, segment_embeddings)
    best_per_requirement = similarity_grid.max(dim=1).values
    best_segment_idx_per_requirement = similarity_grid.argmax(dim=1)

    average_score = best_per_requirement.mean().item()
    top_k = min(3, int(best_per_requirement.numel()))
    top_k_score = best_per_requirement.topk(top_k).values.mean().item()
    blended_score = 0.65 * average_score + 0.35 * top_k_score

    percentage = round(max(0, min(100, blended_score * 100)), 1)

    if not return_details:
        return percentage

    details = []
    for i, requirement in enumerate(requirements):
        segment_idx = int(best_segment_idx_per_requirement[i].item())
        details.append({
            "requirement": requirement,
            "best_segment": resume_segments[segment_idx] if resume_segments and segment_idx < len(resume_segments) else "",
            "score": round(best_per_requirement[i].item() * 100, 1),
        })
    return percentage, details


# =======================================================================
# LAYER 2b: ONTOLOGY-GUIDED SCORING — O*NET skill tree as the ontology
# =======================================================================
#
# SBERT compares raw text. This layer instead maps BOTH the resume and the
# job onto concepts (nodes) of the O*NET skill tree and compares them by
# their position in the hierarchy:
#
#   1. Concept extraction  text -> tree nodes
#        exact:    the skill / phrase is a known alias of a node
#        semantic: SBERT nearest node above ONTOLOGY_CONCEPT_THRESHOLD
#   2. Concept similarity  Wu-Palmer on the tree
#        wup(a, b) = 2 * depth(LCA) / (depth(a) + depth(b))
#        (same node = 1.0, parent/child ~0.86, siblings 0.75 ...)
#   3. Ontology score      for every job concept, the best-matching
#        resume concept; weighted mean over job concepts (0-100)
#   4. Fusion              final = (1 - w) * SBERT + w * ontology
#
# Every ontology match carries its path ("Excel <-> spreadsheet
# proficiency via Spreadsheet software"), which makes scores explainable.

ONTOLOGY_WEIGHT = 0.30               # max share of the final score given to the ontology
ONTOLOGY_CONCEPT_THRESHOLD = 0.60    # free text -> concept (semantic)
ONTOLOGY_CONCEPT_TOP_K = 2
ONTOLOGY_MIN_LCA_DEPTH = 2           # must share at least a category (root=0, domain=1, category=2)
ONTOLOGY_ENRICHMENT_WEIGHT = 0.25    # O*NET occupation skills appended to the job count less
# The ontology's influence scales with how much of the job it recognised:
# full ONTOLOGY_WEIGHT once the job's own text yields this much concept weight.
ONTOLOGY_FULL_CONFIDENCE_WEIGHT = 3.0
ONTOLOGY_MAX_LINKS = 8

_ENRICHMENT_PREFIX = "Related occupational skills:"
_LEAD_IN_RE = re.compile(
    r"^(?:(?:must\s+(?:be|have)|should\s+have|has|have|with|a|an)\s+)?"
    r"(?:(?:strong|good|excellent|basic|advanced|working|solid|proven|hands[- ]on)\s+)?"
    r"(?:knowledge|experience|proficiency|proficient|skilled|skills?|familiarity|familiar|"
    r"expertise|background|competence|competent)\s+(?:in|with|of|on|using)\s+",
    re.IGNORECASE,
)
_PHRASE_TOKEN_RE = re.compile(r"[a-z0-9][\w+#]*(?:\.[a-z0-9]+)*")

_ONTOLOGY_ANCESTORS = {}
_ONTOLOGY_PHRASES = None
_ONTOLOGY_MAX_PHRASE_LEN = 6
_JOB_CONCEPTS_CACHE = {}
_ONTOLOGY_EXAMPLE_MASK = None


def _ontology_example_mask(node_ids):
    """Boolean tensor over embedded nodes: True for software product leaves."""
    global _ONTOLOGY_EXAMPLE_MASK
    if _ONTOLOGY_EXAMPLE_MASK is None or len(_ONTOLOGY_EXAMPLE_MASK) != len(node_ids):
        import torch
        _ONTOLOGY_EXAMPLE_MASK = torch.tensor(
            [SKILL_TREE_NODES[nid]["type"] == "example" for nid in node_ids], dtype=torch.bool
        )
    return _ONTOLOGY_EXAMPLE_MASK


def _ontology_ancestors(node_id):
    """Node id followed by all its ancestors up to the domain (nearest first)."""
    chain = _ONTOLOGY_ANCESTORS.get(node_id)
    if chain is None:
        chain, cur = [], node_id
        while cur:
            chain.append(cur)
            cur = SKILL_TREE_NODES[cur].get("parent")
        chain = tuple(chain)
        _ONTOLOGY_ANCESTORS[node_id] = chain
    return chain


def _ontology_depth(node_id):
    return SKILL_TREE_NODES[node_id].get("depth", 0) + 1  # virtual root = 0


def wu_palmer_similarity(node_a, node_b):
    """Wu-Palmer similarity of two tree nodes. Returns (similarity, lca_node_id)."""
    if node_a == node_b:
        return 1.0, node_a
    ancestors_b = set(_ontology_ancestors(node_b))
    lca = next((n for n in _ontology_ancestors(node_a) if n in ancestors_b), None)
    if lca is None:
        return 0.0, None
    lca_depth = _ontology_depth(lca)
    if lca_depth < ONTOLOGY_MIN_LCA_DEPTH:
        return 0.0, None  # only share a broad domain like "Software Skills"
    return 2 * lca_depth / (_ontology_depth(node_a) + _ontology_depth(node_b)), lca


def _ontology_phrase_index():
    """
    Aliases safe to spot inside free text: multi-word aliases of any node,
    and single-word aliases of skill/knowledge elements. Single-word product
    names ("Chef", "Go", "React") are excluded — inside a sentence they are
    usually ordinary words. They still match when they ARE the whole chunk.
    """
    global _ONTOLOGY_PHRASES
    if _ONTOLOGY_PHRASES is None:
        phrases = {}
        for alias, node_ids in SKILL_TREE_INDEX.items():
            n_tokens = len(alias.split())
            if n_tokens > _ONTOLOGY_MAX_PHRASE_LEN:
                continue
            keep = [nid for nid in node_ids
                    if n_tokens >= 2 or SKILL_TREE_NODES[nid]["type"] != "example"]
            if keep:
                phrases[alias] = keep
        _ONTOLOGY_PHRASES = phrases
    return _ONTOLOGY_PHRASES


def _scan_text_for_concepts(text):
    """Greedy longest-match scan of a sentence for known tree aliases."""
    phrases = _ontology_phrase_index()
    tokens = _PHRASE_TOKEN_RE.findall(text.lower())
    found, i = [], 0
    while i < len(tokens):
        step = 1
        for length in range(min(_ONTOLOGY_MAX_PHRASE_LEN, len(tokens) - i), 0, -1):
            node_ids = phrases.get(" ".join(tokens[i:i + length]))
            if node_ids:
                found.extend(node_ids)
                step = length
                break
        i += step
    return found


def _strip_lead_in(text):
    return _LEAD_IN_RE.sub("", _normalize_skill(text)).strip()


# Splits "proficient in spreadsheets and MS Office" into "spreadsheets",
# "ms office" so each skill mention can be mapped on its own.
_SUB_PHRASE_SPLIT_RE = re.compile(
    r"\s*(?:\band\b|\bor\b|\bin\b|\bwith\b|\busing\b|\bincluding\b|\bsuch as\b|"
    r"\blike\b|\bvia\b|\bthrough\b|\bfor\b|\bto\b|[/()&])\s*",
    re.IGNORECASE,
)


def _sub_phrases(text):
    whole = _strip_lead_in(text)
    phrases = []
    for part in _SUB_PHRASE_SPLIT_RE.split(text):
        part = _strip_lead_in(part)
        if part and len(part) > 2 and part != whole and part not in phrases:
            phrases.append(part)
    return phrases


def extract_ontology_concepts(texts, embeddings=None, weight=1.0):
    """
    Maps free-text segments onto tree concepts.
    Returns {node_id: {"weight": float, "evidence": text, "how": "exact"|"semantic"}}.

    Exact: the whole segment / a sub-phrase is a known alias, or a safe
    multi-word alias appears inside it. Semantic: SBERT nearest node for the
    segment and each sub-phrase — restricted to non-product nodes, because
    in free text product names ("Chef", "Go") are usually ordinary words.
    """
    concepts = {}

    def add(node_id, w, text, how):
        current = concepts.get(node_id)
        if current is None or w > current["weight"] + 1e-6:
            concepts[node_id] = {"weight": round(min(w, 1.0), 3), "evidence": text, "how": how}

    if embeddings is None:
        texts = [t for t in texts if t and t.strip()]
    if not texts or not SKILL_TREE_NODES:
        return concepts

    # units = (text to map, original segment used as evidence)
    phrase_units = []
    for text in texts:
        for unit in [_strip_lead_in(text)] + _sub_phrases(text):
            for node_id in SKILL_TREE_INDEX.get(unit, []):
                add(node_id, weight, text, "exact")
        for node_id in _scan_text_for_concepts(text):
            add(node_id, weight, text, "exact")
        phrase_units.extend((p, text) for p in _sub_phrases(text))

    node_ids, node_embeddings = _get_skill_tree_embeddings()
    if node_embeddings is None:
        return concepts

    import torch
    if embeddings is None:
        embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    unit_evidence = list(texts)
    if phrase_units:
        phrase_emb = model.encode([p for p, _ in phrase_units], convert_to_tensor=True, show_progress_bar=False)
        embeddings = torch.cat([embeddings, phrase_emb], dim=0)
        unit_evidence += [text for _, text in phrase_units]

    sims = util.cos_sim(embeddings, node_embeddings)
    # Product leaves are never semantic targets in free text
    sims[:, _ontology_example_mask(node_ids)] = -1.0
    top_scores, top_idx = sims.topk(min(ONTOLOGY_CONCEPT_TOP_K, len(node_ids)), dim=1)
    for row, text in enumerate(unit_evidence):
        for score, idx in zip(top_scores[row].tolist(), top_idx[row].tolist()):
            if score >= ONTOLOGY_CONCEPT_THRESHOLD:
                add(node_ids[idx], score * weight, text, "semantic")

    return concepts


def extract_resume_concepts(parsed_resume, include_education=True):
    """Resume -> tree concepts, from the skills list, experience lines, and education lines."""
    concepts = {}
    if not SKILL_TREE_NODES:
        return concepts

    explicit_skills = parsed_resume.get("explicit_skills")
    if explicit_skills is None:
        explicit_skills = parsed_resume.get("skills", [])
    original = {_normalize_skill(s): s for s in explicit_skills or []}
    for key, hits in map_skills_to_tree(list(original)).items():
        for node_id, score, how in hits:
            if node_id not in concepts or score > concepts[node_id]["weight"]:
                concepts[node_id] = {"weight": score, "evidence": original.get(key, key), "how": how}

    lines = _resume_text_lines(parsed_resume, include_education)
    for node_id, info in extract_ontology_concepts(lines).items():
        if node_id not in concepts or info["weight"] > concepts[node_id]["weight"]:
            concepts[node_id] = info
    return concepts


def extract_job_concepts(expanded_description):
    """Job description (incl. O*NET occupation enrichment line) -> tree concepts."""
    cached = _JOB_CONCEPTS_CACHE.get(expanded_description)
    if cached is not None:
        return cached

    requirements = split_into_requirements(expanded_description)
    plain = [r for r in requirements if not r.startswith(_ENRICHMENT_PREFIX)]
    plain_embeddings = None
    if plain:
        if len(plain) == len(requirements):
            plain_embeddings = _get_requirement_embeddings(requirements)
        else:
            plain_embeddings = model.encode(plain, convert_to_tensor=True, show_progress_bar=False)
    concepts = extract_ontology_concepts(plain, plain_embeddings)

    # O*NET occupation skills appended by expand_job_description_with_occupation
    for line in expanded_description.split("\n"):
        if line.startswith(_ENRICHMENT_PREFIX):
            for item in line[len(_ENRICHMENT_PREFIX):].split(" / "):
                for node_id in SKILL_TREE_INDEX.get(_normalize_skill(item), []):
                    if SKILL_TREE_NODES[node_id]["type"] == "example":
                        continue  # O*NET occupation top_elements are skills/knowledge, not software brands
                    if node_id not in concepts:
                        concepts[node_id] = {"weight": ONTOLOGY_ENRICHMENT_WEIGHT,
                                             "evidence": f"O*NET occupation profile: {item.strip()}",
                                             "how": "occupation"}

    if len(_JOB_CONCEPTS_CACHE) < 2000:
        _JOB_CONCEPTS_CACHE[expanded_description] = concepts
    return concepts


def _relation_label(job_node, resume_node, lca):
    if job_node == resume_node:
        return "same concept"
    if lca == job_node:
        return "resume skill is a specific kind of the requirement"
    if lca == resume_node:
        return "resume skill is broader than the requirement"
    return "related through a shared category"


def compute_ontology_score(resume_concepts, job_concepts):
    """
    Ontology-guided score (0-100): for each job concept, the best Wu-Palmer
    similarity to any resume concept (weighted by specificity and confidence
    of both), averaged over job concepts.
    Returns (score or None, links, confidence 0-1).
    """
    if not job_concepts or not resume_concepts:
        return None, [], 0.0

    total_weight, weighted_sum, links = 0.0, 0.0, []
    own_text_weight = 0.0
    for job_node, job_info in job_concepts.items():
        node_depth = _ontology_depth(job_node)
        # Deeper O*NET nodes (depth >= 3: specific skills, DWAs, tools) carry higher
        # discriminative specificity than broad category nodes (depth == 2).
        specificity = 1.0 if node_depth >= 3 else 0.55
        eff_job_w = job_info["weight"] * specificity

        if job_info["how"] == "exact":
            own_text_weight += eff_job_w
        elif job_info["how"] == "semantic":
            own_text_weight += eff_job_w * 0.5

        best_sim, best_resume, best_lca = 0.0, None, None
        for resume_node, resume_info in resume_concepts.items():
            sim, lca = wu_palmer_similarity(job_node, resume_node)
            if sim <= 0.0 or lca is None:
                continue
            sim *= resume_info["weight"]
            # Discount indirect category hops when BOTH sides were only loosely inferred semantically
            if job_node != resume_node and job_info["how"] != "exact" and resume_info["how"] != "exact":
                if _ontology_depth(lca) <= 2:
                    sim *= 0.45
                else:
                    sim *= 0.75
            if sim > best_sim:
                best_sim, best_resume, best_lca = sim, resume_node, lca

        total_weight += eff_job_w
        weighted_sum += eff_job_w * best_sim
        if best_resume is not None and best_lca is not None:
            links.append({
                "job_concept": SKILL_TREE_NODES[job_node]["name"],
                "resume_concept": SKILL_TREE_NODES[best_resume]["name"],
                "shared_concept": SKILL_TREE_NODES[best_lca]["name"],
                "relation": _relation_label(job_node, best_resume, best_lca),
                "similarity": round(best_sim * 100, 1),
                "job_evidence": job_info["evidence"],
                "resume_evidence": resume_concepts[best_resume]["evidence"],
                "_rank": eff_job_w * best_sim,
            })

    links.sort(key=lambda link: float(link.pop("_rank")), reverse=True)
    score = round(weighted_sum / total_weight * 100, 1) if total_weight else None
    confidence = round(min(1.0, own_text_weight / ONTOLOGY_FULL_CONFIDENCE_WEIGHT), 2)
    return score, links[:ONTOLOGY_MAX_LINKS], confidence


def fuse_scores(semantic_score, ontology_score, confidence=1.0):
    """
    Final match score: SBERT score blended with the ontology score.
    The ontology's share is ONTOLOGY_WEIGHT * confidence, so jobs whose
    text maps to few O*NET concepts are scored mostly by SBERT.
    """
    if ontology_score is None or confidence <= 0:
        return semantic_score
    w = ONTOLOGY_WEIGHT * confidence
    return round((1 - w) * semantic_score + w * ontology_score, 1)


def _ontology_comment(links):
    shared = list(dict.fromkeys(link["shared_concept"] for link in links if link["similarity"] >= 50))[:3]
    if not shared:
        return ""
    return f" O*NET-related strengths: {', '.join(shared)}."


# =======================================================================
# LAYER 3: HOLISTIC MULTI-PILLAR SCORING, EDUCATION PENALTY & EXPLANATION
# =======================================================================

def compute_education_evaluation(parsed_resume, req_edu_level, req_edu_label, jd_emb,
                                 precomputed_resume=None) -> dict[str, object]:
    """
    Evaluates education across two dimensions:
      1. Academic field semantic relevance (edu_field_sim, 0-100): cosine similarity
         between the resume's education text/lines and the job description.
      2. Qualification level satisfaction & penalty multiplier (edu_multiplier, 0-1):
         - If req_edu_level == 0 (job does not specify an education level):
           included normally with edu_multiplier = 1.0 (no penalty).
         - If req_edu_level > 0 and res_edu_level >= req_edu_level:
           candidate meets/exceeds required education -> edu_multiplier = 1.0.
         - If req_edu_level > res_edu_level (deficit = req_edu_level - res_edu_level >= 1):
           job is still included in matches, but receives a drastic multiplicative
           penalty: edu_multiplier = EDU_DEFICIT_DECAY ** deficit (0.45^deficit).
    """
    if precomputed_resume:
        res_edu_level = int(precomputed_resume.get("edu_level") or 0)
        res_edu_label = precomputed_resume.get("edu_label")
        edu_emb = precomputed_resume.get("edu_emb")
        edu_line_embs = precomputed_resume.get("edu_line_embs")
    else:
        res_edu_level, res_edu_label = detect_resume_education_level(parsed_resume)
        edu_text = (parsed_resume.get("education") or "").strip()
        edu_segments = _extract_education_segments(parsed_resume)
        edu_emb = model.encode(edu_text, convert_to_tensor=True) if edu_text else None
        edu_line_embs = model.encode(edu_segments, convert_to_tensor=True) if edu_segments else None

    edu_field_sim = 0.0
    if edu_emb is not None and jd_emb is not None:
        doc_sim = max(0.0, min(100.0, util.cos_sim(edu_emb, jd_emb).item() * 100.0))
        if edu_line_embs is not None:
            line_sim = max(0.0, min(100.0, util.cos_sim(edu_line_embs, jd_emb).max().item() * 100.0))
            edu_field_sim = round(0.50 * doc_sim + 0.50 * line_sim, 1)
        else:
            edu_field_sim = round(doc_sim, 1)

    if req_edu_level == EDU_NONE:
        education_qualified = True
        edu_deficit = 0
        edu_multiplier = 1.0
        education_score = round(0.40 * 100.0 + 0.60 * edu_field_sim, 1) if edu_emb is not None else 60.0
    elif res_edu_level >= req_edu_level:
        education_qualified = True
        edu_deficit = 0
        edu_multiplier = 1.0
        education_score = round(0.45 * 100.0 + 0.55 * edu_field_sim, 1)
    else:
        education_qualified = False
        edu_deficit = int(req_edu_level - res_edu_level)
        edu_multiplier = round(EDU_DEFICIT_DECAY ** edu_deficit, 4)
        base_edu = (0.30 * 100.0 + 0.70 * edu_field_sim) if edu_emb is not None else 25.0
        education_score = round(max(0.0, min(100.0, base_edu * edu_multiplier)), 1)

    edu_penalty_pct = round((1.0 - edu_multiplier) * 100.0, 1)
    return {
        "education_score": education_score,
        "edu_field_sim": edu_field_sim,
        "education_qualified": education_qualified,
        "edu_deficit": edu_deficit,
        "edu_multiplier": edu_multiplier,
        "edu_penalty_pct": edu_penalty_pct,
        "resume_edu_level": res_edu_level,
        "resume_edu_label": res_edu_label,
        "req_edu_level": req_edu_level,
        "req_edu_label": req_edu_label,
    }


def generate_match_comment(score, resume_skills, job_description, edu_eval=None):
    """Generates a human-readable explanation for the holistic match score and any education penalty."""
    matched_skills = [
        skill for skill in resume_skills
        if re.search(r'\b' + re.escape(skill.lower()) + r'\b', job_description.lower())
    ]

    if score >= 80:
        band_comment = "Strong match — this candidate's background aligns closely with the role."
    elif score >= 60:
        band_comment = "Good match — solid overlap across skills, experience, and qualifications."
    elif score >= 40:
        band_comment = "Partial match — some relevant background, but notable gaps remain."
    else:
        band_comment = "Weak match — limited overall alignment with this role's requirements."

    edu_note = ""
    if isinstance(edu_eval, dict) and not edu_eval.get("education_qualified", True):
        req_lbl = edu_eval.get("req_edu_label") or "a higher degree"
        res_lbl = edu_eval.get("resume_edu_label") or "no formal degree listed"
        pen_pct = edu_eval.get("edu_penalty_pct") or 0.0
        edu_note = (
            f" Education requirement gap (-{pen_pct:.0f}% match penalty): "
            f"role requires {req_lbl}, while resume shows {res_lbl}."
        )

    if matched_skills:
        skills_note = f" Directly mentioned skills that match the listing: {', '.join(matched_skills)}."
    else:
        skills_note = ""

    return band_comment + edu_note + skills_note, matched_skills


def compute_breakdown_scores(parsed_resume, job_description, job_title=None,
                             precomputed_resume=None, precomputed_jd_emb=None,
                             req_edu_level=EDU_NONE, req_edu_label=None,
                             requirement_score=None) -> dict[str, object]:
    """
    Computes holistic pillar scores across the entire resume:
      - requirement_score (35%): Granular requirement-to-resume clause alignment
      - experience_score  (25%): Full experience context + bullet-to-requirement coverage
      - skills_score      (20%): Expanded O*NET skills profile + skill-to-requirement coverage
      - education_score   (12%): Academic field relevance + qualification level fit
      - title_score        (8%): Holistic resume alignment with target job title
    Also returns the education qualification evaluation and penalty multiplier.
    """
    if precomputed_resume:
        skills = precomputed_resume.get("skills") or []
        experience = precomputed_resume.get("experience") or ""
    else:
        skills = parsed_resume.get("explicit_skills") or parsed_resume.get("skills") or []
        experience = (parsed_resume.get("experience") or "").strip()

    matched_skills = [
        s for s in skills
        if re.search(r'\b' + re.escape(s.lower()) + r'\b', job_description.lower())
    ]

    # Strip appended occupational enrichment line when encoding the whole job passage
    # so generic O*NET occupational skills do not homogenize passage-level embeddings.
    plain_jd = "\n".join(
        ln for ln in job_description.split("\n")
        if not ln.startswith(_ENRICHMENT_PREFIX)
    ).strip() or job_description
    jd_cache_key = f"{job_title or ''} || {plain_jd}"

    if precomputed_jd_emb is not None:
        jd_emb = precomputed_jd_emb
    else:
        jd_emb = _JD_EMBEDDINGS_CACHE.get(jd_cache_key)
        if jd_emb is None:
            jd_full_text = f"{job_title}. {plain_jd}".strip() if job_title else plain_jd
            jd_emb = model.encode(jd_full_text, convert_to_tensor=True)
            if len(_JD_EMBEDDINGS_CACHE) < 2000:
                _JD_EMBEDDINGS_CACHE[jd_cache_key] = jd_emb

    # Truncation-proof holistic passage similarity (full resume profile vs full job text)
    resume_text_emb = precomputed_resume.get("resume_text_emb") if precomputed_resume else None
    if resume_text_emb is None:
        resume_text_emb = _build_holistic_resume_query_embedding(parsed_resume)
    holistic_doc_sim = (
        max(0.0, min(100.0, util.cos_sim(resume_text_emb, jd_emb).item() * 100.0))
        if resume_text_emb is not None else 0.0
    )

    requirements = split_into_requirements(plain_jd)
    req_embs = _get_requirement_embeddings(requirements) if requirements else None

    # 1. Requirement-to-Resume score (35% pillar): blends granular clause coverage with holistic passage alignment
    if requirement_score is None:
        segs = precomputed_resume["resume_segments_with_edu"] if precomputed_resume else build_resume_segments(parsed_resume, include_education=True)
        seg_embs = precomputed_resume["segment_embeddings_with_edu"] if precomputed_resume else None
        raw_req_score = float(_extract_semantic_score(compute_semantic_match_score(
            segs, plain_jd, precomputed_segment_embeddings=seg_embs
        )))
    else:
        raw_req_score = float(requirement_score)
    req_score_val = round(0.55 * raw_req_score + 0.45 * holistic_doc_sim, 1)

    # 2. Skills score (20% pillar): blends whole skills profile + per-skill requirement coverage + passage context
    skills_emb = precomputed_resume.get("skills_emb") if precomputed_resume else None
    skill_seg_embs = precomputed_resume.get("skill_seg_embs") if precomputed_resume else None
    if skills_emb is None and skills:
        expanded = [s for s in expand_skills_with_categories(skills) if not _is_noise_segment(s)]
        if expanded:
            skills_emb = model.encode(", ".join(expanded), convert_to_tensor=True)
            skill_seg_embs = model.encode(expanded, convert_to_tensor=True)
    if skills_emb is not None:
        skills_doc_sim = max(0.0, min(100.0, util.cos_sim(skills_emb, jd_emb).item() * 100.0))
        skills_req_sim = _requirement_coverage_score(req_embs, skill_seg_embs) if skill_seg_embs is not None else skills_doc_sim
        skills_score = round(0.40 * skills_doc_sim + 0.35 * skills_req_sim + 0.25 * holistic_doc_sim, 1)
    else:
        skills_score = round(0.50 * holistic_doc_sim, 1)

    # 3. Experience score (25% pillar): blends full experience context + bullet-level requirement coverage
    exp_emb = precomputed_resume.get("exp_emb") if precomputed_resume else None
    exp_line_embs = precomputed_resume.get("exp_line_embs") if precomputed_resume else None
    if exp_emb is None and experience:
        exp_emb = model.encode(experience, convert_to_tensor=True)
        exp_segs = _extract_experience_segments(parsed_resume)
        exp_line_embs = model.encode(exp_segs, convert_to_tensor=True) if exp_segs else None
    if exp_emb is not None:
        exp_doc_sim = max(0.0, min(100.0, util.cos_sim(exp_emb, jd_emb).item() * 100.0))
        exp_req_sim = _requirement_coverage_score(req_embs, exp_line_embs) if exp_line_embs is not None else exp_doc_sim
        experience_score = round(0.45 * exp_doc_sim + 0.35 * exp_req_sim + 0.20 * holistic_doc_sim, 1)
    else:
        experience_score = round(0.50 * holistic_doc_sim, 1)

    # 4. Education score & qualification penalty evaluation (12% pillar + deficit multiplier)
    edu_eval = compute_education_evaluation(
        parsed_resume, req_edu_level, req_edu_label, jd_emb, precomputed_resume=precomputed_resume
    )
    education_score = float(edu_eval["education_score"])  # type: ignore[arg-type]

    # 5. Role Title score (8% pillar)
    title_score = 0.0
    if job_title:
        title_emb = model.encode(job_title, convert_to_tensor=True)
        if resume_text_emb is not None:
            raw_title_sim = max(0.0, min(100.0, util.cos_sim(resume_text_emb, title_emb).item() * 100.0))
            title_score = round(0.65 * raw_title_sim + 0.35 * holistic_doc_sim, 1)
        else:
            resume_segments = build_resume_segments(parsed_resume, include_education=True)
            if resume_segments:
                resume_text = ". ".join(resume_segments)
                resume_emb = model.encode(resume_text, convert_to_tensor=True)
                title_score = round(max(0, min(100, util.cos_sim(resume_emb, title_emb).item() * 100)), 1)

    # Combine all 5 resume pillars into the Holistic SBERT Semantic Score
    if job_title:
        holistic_semantic_score = round(
            HOLISTIC_WEIGHT_REQUIREMENTS * req_score_val
            + HOLISTIC_WEIGHT_EXPERIENCE * experience_score
            + HOLISTIC_WEIGHT_SKILLS * skills_score
            + HOLISTIC_WEIGHT_EDUCATION * education_score
            + HOLISTIC_WEIGHT_TITLE * title_score,
            1,
        )
    else:
        non_title_total = (
            HOLISTIC_WEIGHT_REQUIREMENTS
            + HOLISTIC_WEIGHT_EXPERIENCE
            + HOLISTIC_WEIGHT_SKILLS
            + HOLISTIC_WEIGHT_EDUCATION
        )
        holistic_semantic_score = round(
            (
                HOLISTIC_WEIGHT_REQUIREMENTS * req_score_val
                + HOLISTIC_WEIGHT_EXPERIENCE * experience_score
                + HOLISTIC_WEIGHT_SKILLS * skills_score
                + HOLISTIC_WEIGHT_EDUCATION * education_score
            )
            / non_title_total,
            1,
        )

    return {
        "requirement_score": req_score_val,
        "skills_score": skills_score,
        "experience_score": experience_score,
        "education_score": education_score,
        "title_score": title_score,
        "semantic_score": holistic_semantic_score,
        "matched_skills": matched_skills,
        "education_qualified": edu_eval["education_qualified"],
        "edu_deficit": edu_eval["edu_deficit"],
        "edu_multiplier": edu_eval["edu_multiplier"],
        "edu_penalty_pct": edu_eval["edu_penalty_pct"],
        "edu_field_sim": edu_eval["edu_field_sim"],
        "resume_education": edu_eval["resume_edu_label"],
        "required_education": req_edu_label,
    }


def _extract_semantic_score(result):
    """Unpacks percentage score whether compute_semantic_match_score returned a float or tuple."""
    return result[0] if isinstance(result, tuple) else result


def match_resume_to_job(parsed_resume, job_description, job_title=None):
    """
    Main entry point. Evaluates the entire resume (Requirements, Experience,
    Skills, Education, Role Title, and O*NET Ontology). Never excludes a job
    based on education; instead applies a drastic multiplicative penalty when
    req_edu_level > resume_edu_level.
    """
    req_edu_level, req_edu_label = detect_required_education(job_description, job_title)
    precomputed = precompute_resume_embeddings(parsed_resume)

    expanded_description = expand_job_description_with_occupation(job_title, job_description)
    segments = precomputed["resume_segments_with_edu"]
    seg_emb = precomputed["segment_embeddings_with_edu"]

    requirement_score = float(_extract_semantic_score(compute_semantic_match_score(
        segments,
        expanded_description,
        precomputed_segment_embeddings=seg_emb
    )))
    breakdown = compute_breakdown_scores(
        parsed_resume,
        expanded_description,
        job_title,
        precomputed_resume=precomputed,
        req_edu_level=req_edu_level,
        req_edu_label=req_edu_label,
        requirement_score=requirement_score,
    )
    holistic_semantic_score = float(breakdown["semantic_score"])  # type: ignore[arg-type]

    ontology_score, ontology_links, ontology_confidence = compute_ontology_score(
        precomputed["ontology_concepts"], extract_job_concepts(expanded_description)
    )
    pre_penalty_score = fuse_scores(holistic_semantic_score, ontology_score, ontology_confidence)
    edu_multiplier = float(breakdown.get("edu_multiplier") or 1.0)  # type: ignore[arg-type]
    final_score = round(pre_penalty_score * edu_multiplier, 1)

    edu_eval_summary = {
        "education_qualified": breakdown.get("education_qualified", True),
        "req_edu_label": req_edu_label,
        "resume_edu_label": breakdown.get("resume_education"),
        "edu_penalty_pct": breakdown.get("edu_penalty_pct", 0.0),
    }
    comment, _matched = generate_match_comment(
        final_score, precomputed["skills"], expanded_description, edu_eval=edu_eval_summary
    )
    comment += _ontology_comment(ontology_links)

    breakdown["pre_penalty_score"] = pre_penalty_score
    breakdown["ontology_score"] = ontology_score
    breakdown["ontology_links"] = ontology_links
    breakdown["ontology_confidence"] = ontology_confidence

    return {
        "match_score": final_score,
        "comment": comment,
        "breakdown": breakdown,
        "education_qualified": bool(breakdown.get("education_qualified", True)),
        "required_education": req_edu_label,
    }


def rank_jobs_for_resume(parsed_resume, job_listings):
    """
    Ranks a list of job listings against a resume using holistic multi-pillar
    matching (Requirements + Experience + Skills + Education + Role Title + O*NET Ontology).
    All jobs are included in the matches:
      - Jobs without an education requirement (req_edu_level == 0) receive no penalty.
      - Jobs where req_edu_level > resume_edu_level receive a drastic multiplicative
        penalty (0.45 ** deficit) rather than being excluded.
    """
    precomputed = precompute_resume_embeddings(parsed_resume)
    resume_segments_with_edu = precomputed["resume_segments_with_edu"]
    segment_emb_with_edu = precomputed["segment_embeddings_with_edu"]
    skills = precomputed["skills"]

    results = []

    for job in job_listings:
        req_edu_level, req_edu_label = detect_required_education(
            job.get("description", ""), job.get("title", "")
        )
        expanded_description = expand_job_description_with_occupation(
            job.get("title"), job["description"]
        )

        requirement_score = float(_extract_semantic_score(compute_semantic_match_score(
            resume_segments_with_edu,
            expanded_description,
            precomputed_segment_embeddings=segment_emb_with_edu,
        )))
        breakdown = compute_breakdown_scores(
            parsed_resume,
            expanded_description,
            job.get("title"),
            precomputed_resume=precomputed,
            req_edu_level=req_edu_level,
            req_edu_label=req_edu_label,
            requirement_score=requirement_score,
        )
        holistic_semantic_score = float(breakdown["semantic_score"])  # type: ignore[arg-type]

        ontology_score, ontology_links, ontology_confidence = compute_ontology_score(
            precomputed["ontology_concepts"], extract_job_concepts(expanded_description)
        )
        pre_penalty_score = fuse_scores(holistic_semantic_score, ontology_score, ontology_confidence)
        edu_multiplier = float(breakdown.get("edu_multiplier") or 1.0)  # type: ignore[arg-type]
        score = round(pre_penalty_score * edu_multiplier, 1)

        edu_eval_summary = {
            "education_qualified": breakdown.get("education_qualified", True),
            "req_edu_label": req_edu_label,
            "resume_edu_label": breakdown.get("resume_education"),
            "edu_penalty_pct": breakdown.get("edu_penalty_pct", 0.0),
        }
        comment, _matched = generate_match_comment(
            score, skills, expanded_description, edu_eval=edu_eval_summary
        )
        comment += _ontology_comment(ontology_links)

        breakdown["pre_penalty_score"] = pre_penalty_score
        breakdown["ontology_score"] = ontology_score
        breakdown["ontology_links"] = ontology_links
        breakdown["ontology_confidence"] = ontology_confidence
        results.append({
            **job,
            "match_score": score,
            "comment": comment,
            "breakdown": breakdown,
            "education_qualified": bool(breakdown.get("education_qualified", True)),
            "required_education": req_edu_label,
        })

    raw_scores = [r["match_score"] for r in results]
    if raw_scores:
        min_score, max_score = min(raw_scores), max(raw_scores)
        score_range = max_score - min_score

        for r in results:
            if score_range > 0.01:
                r["relative_score"] = round((r["match_score"] - min_score) / score_range * 100, 1)
            else:
                r["relative_score"] = 50.0  # all jobs scored about the same
    else:
        return []

    return sorted(results, key=lambda r: r["match_score"], reverse=True)



def debug_match(parsed_resume, job_description, job_title=None):
    """Diagnostic tool to inspect fine-grained matches and scores."""
    expanded_description = expand_job_description_with_occupation(job_title, job_description)
    resume_segments = build_resume_segments(parsed_resume)

    res = compute_semantic_match_score(
        resume_segments, expanded_description, return_details=True
    )
    score, details = res if isinstance(res, tuple) else (res, [])

    print(f"Overall match score: {score}%\n")
    print(f"{'Requirement':<55} {'Best resume match':<35} Score")
    print("-" * 100)
    for d in details:
        req_display = d["requirement"][:52] + "..." if len(d["requirement"]) > 55 else d["requirement"]
        seg_display = d["best_segment"][:32] + "..." if len(d["best_segment"]) > 35 else d["best_segment"]
        print(f"{req_display:<55} {seg_display:<35} {d['score']}%")

    return score


# =======================================================================
# Quick test runner
# =======================================================================

if __name__ == "__main__":
    sample_resume = {
        "skills": ["Python", "React", "SQL", "Docker", "Agile"],
        "education": "Cavite State University, BS Computer Science, 2023-2027",
        "experience": "Intern at TechCorp Manila. Led sprint planning using Agile "
                       "and Jira for a 4-person team. Built internal dashboards "
                       "with React and Python.",
        "raw_sections": {},
    }

    sample_jobs = [
        {
            "title": "Frontend Developer",
            "description": "Looking for a front-end developer experienced in React "
                            "and modern JavaScript frameworks. Agile team environment."
        },
        {
            "title": "Data Entry Clerk",
            "description": "Seeking a detail-oriented data entry clerk for manual "
                            "spreadsheet work. No programming experience required."
        },
        {
            "title": "Backend/Full-Stack Developer",
            "description": "Full-stack role requiring Python backend experience, "
                            "SQL databases, and containerization with Docker."
        },
    ]

    ranked = rank_jobs_for_resume(sample_resume, sample_jobs)

    print("Ranked matches for sample resume:\n")
    for job in ranked:
        print(f"{job['match_score']}% raw / {job['relative_score']}% relative  —  {job['title']}")
        print(f"   {job['comment']}\n")
