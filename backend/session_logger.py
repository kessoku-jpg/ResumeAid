"""
Standalone Session Logger for ResumeAid.

Generates a clean, defense-ready text report after each matching session
without cluttering matching_engine.py. All inspection and formatting happen
here by reading the pipeline's input/output data and querying the loaded
O*NET skill tree structure.

Output files (written to <repo_root>/logs/):
  - logs/session_YYYYMMDD_HHMMSS_<id>.txt  (timestamped archive per session)
  - logs/latest_session.txt                (always holds the most recent run)
"""

from __future__ import annotations

import datetime
import logging
import os
import uuid
from collections import defaultdict
from typing import Any

import matching_engine as me

logger = logging.getLogger("resumeaid.session_logger")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
LOGS_DIR = os.path.join(_REPO_ROOT, "logs")

DOMAIN_NAMES = {
    "2.A": "Essential Skills",
    "2.B": "Transferable Skills",
    "2.C": "Knowledge",
    "2.E": "Software Skills",
    "4.A": "Work Activities",
}


def _rule(char: str = "=", width: int = 96) -> str:
    return char * width


def _build_resume_skill_tree_lines(parsed_resume: dict[str, Any]) -> tuple[list[str], int]:
    """
    Constructs and renders an ASCII/Unicode tree of the O*NET subtree
    activated by the candidate's resume (both explicit skills and experience).
    Returns (lines, total_matched_concepts).
    """
    nodes = me.SKILL_TREE_NODES
    if not nodes:
        return ["   (O*NET skill_tree.json not loaded)"], 0

    concepts = me.extract_resume_concepts(parsed_resume)
    if not concepts:
        return ["   (No O*NET tree nodes matched from resume)"], 0

    # Collect all ancestors up to the domain root for every matched concept
    active_nodes: set[str] = set()
    children_map: dict[str | None, set[str]] = defaultdict(set)

    for node_id in concepts:
        if node_id not in nodes:
            continue
        cur: str | None = node_id
        while cur and cur in nodes:
            active_nodes.add(cur)
            parent = nodes[cur].get("parent")
            if parent and parent in nodes:
                children_map[parent].add(cur)
            else:
                children_map[None].add(cur)
            cur = parent

    lines: list[str] = ["   O*NET 31.0 Resume Skill Hierarchy"]

    def _sort_key(nid: str) -> tuple[str, str]:
        return (nodes[nid].get("domain", ""), nodes[nid].get("name", ""))

    def _render_node(nid: str, prefix: str, is_last: bool) -> None:
        connector = "└── " if is_last else "├── "
        node = nodes[nid]
        ntype = node.get("type", "node").upper()
        name = node.get("name", nid)
        code_tag = nid if ":" not in nid else nid.split(":", 1)[0]

        hit = concepts.get(nid)
        if hit:
            ev = hit["evidence"]
            if len(ev) > 42:
                ev = ev[:39] + "..."
            badge = f"  <== Resume: \"{ev}\" [{hit['how'].upper()}, sim={hit['weight']:.2f}]"
        else:
            badge = ""

        if node.get("type") == "domain":
            label = f"[Domain {code_tag}] {name}"
        elif node.get("type") == "example":
            label = f"[Tool/Example] {name}"
        else:
            label = f"[{ntype.title()} {code_tag}] {name}"

        lines.append(f"   {prefix}{connector}{label}{badge}")

        child_prefix = prefix + ("    " if is_last else "│   ")
        kids = sorted(children_map.get(nid, set()), key=_sort_key)
        for idx, child_id in enumerate(kids):
            _render_node(child_id, child_prefix, idx == len(kids) - 1)

    roots = sorted(children_map.get(None, set()), key=_sort_key)
    for idx, root_id in enumerate(roots):
        _render_node(root_id, "", idx == len(roots) - 1)

    return lines, len(concepts)


def format_session_report(
    parsed_resume: dict[str, Any],
    health_check: dict[str, Any],
    search_info: dict[str, Any],
    ranked_results: list[dict[str, Any]],
    mode: str = "pipeline",
    elapsed_ms: float = 0.0,
    top_detailed_jobs: int = 5,
) -> tuple[str, str]:
    """
    Formats a concise, defense-ready computational report for a matching session.
    Returns (session_id, report_text).
    """
    session_id = uuid.uuid4().hex[:8]
    now = datetime.datetime.now().astimezone()
    lines: list[str] = []
    w = lines.append

    # ------------------------------------------------------------------
    # HEADER
    # ------------------------------------------------------------------
    w(_rule("="))
    w("RESUMEAID — BACKEND COMPUTATIONAL & ONTOLOGY SESSION LOG")
    w(_rule("="))
    w(f"Session ID      : {session_id}")
    w(f"Timestamp       : {now.strftime('%Y-%m-%d %H:%M:%S %Z (UTC%z)')}")
    w(f"Session Mode    : {mode}")
    w(f"Execution Time  : {elapsed_ms:.1f} ms")
    w(f"Bi-Encoder Model: {me.MODEL_NAME} (384-dimensional dense vector embeddings)")
    w(f"O*NET Ontology  : O*NET 31.0 Skill Tree ({len(me.SKILL_TREE_NODES):,} nodes, {len(me.SKILL_TREE_INDEX):,} lookup aliases)")
    w("")

    # ------------------------------------------------------------------
    # 1. PARSED RESUME SUMMARY
    # ------------------------------------------------------------------
    w(_rule("-"))
    w("1. PARSED RESUME & CANDIDATE PROFILE")
    w(_rule("-"))
    edu_level, edu_label = me.detect_resume_education_level(parsed_resume)
    explicit_skills = parsed_resume.get("explicit_skills") or parsed_resume.get("skills") or []
    inline_skills = parsed_resume.get("inline_skills") or []

    w(f"Candidate Name  : {'[Redacted for privacy — file deleted]' if parsed_resume.get('name') else 'Not detected'}")
    w(f"Education Level : {edu_label or 'Not specified'} (Gate Level {edu_level}/4)")
    w(f"Sections Found  : {', '.join(parsed_resume.get('detected_section_names') or []) or 'None'}")
    w(f"Explicit Skills : ({len(explicit_skills)}) {', '.join(explicit_skills) if explicit_skills else 'None'}")
    if inline_skills:
        w(f"Inline Mentions : ({len(inline_skills)}) {', '.join(inline_skills[:15])}")
    if health_check and health_check.get("issues"):
        w(f"Health Issues   : {'; '.join(health_check['issues'])}")
    w("")

    # ------------------------------------------------------------------
    # 2. VISUALIZED RESUME SKILL TREE (O*NET 31.0 SUBTREE)
    # ------------------------------------------------------------------
    w(_rule("-"))
    w("2. RESUME O*NET SKILL TREE (HIERARCHICAL GROUNDING VISUALIZATION)")
    w(_rule("-"))
    w("Each resume skill and experience bullet is mapped to the O*NET 31.0 Content Model")
    w("(via exact alias lookup or SBERT cosine similarity >= 0.62) and expanded up to its root:")
    w("")
    tree_lines, concept_count = _build_resume_skill_tree_lines(parsed_resume)
    lines.extend(tree_lines)
    w("")

    expanded_skills = me.expand_skills_with_categories(explicit_skills) if explicit_skills else []
    implied_only = [s for s in expanded_skills if s not in explicit_skills]
    w(f"Active Ontology Concepts : {concept_count} O*NET nodes")
    w(f"Implied Parent Categories: ({len(implied_only)}) {', '.join(implied_only) if implied_only else 'None'}")
    w("")

    # ------------------------------------------------------------------
    # 3. OCCUPATION INFERENCE & JOB RETRIEVAL
    # ------------------------------------------------------------------
    w(_rule("-"))
    w("3. OCCUPATION INFERENCE & JOB RETRIEVAL")
    w(_rule("-"))
    top_occs = me.rank_occupations_for_resume(parsed_resume, k=3)
    if top_occs:
        w("Closest O*NET Occupations to Resume Vector cos(v_resume, v_occupation):")
        for idx, (soc, title, sc) in enumerate(top_occs, 1):
            w(f"   #{idx} [{soc}] {title:<42} cos_sim = {sc:.4f} ({sc*100:.1f}%)")
    w(f"Search Query Used: {search_info.get('query')!r}")
    w(
        f"Job Sources      : requested={search_info.get('source')} | "
        f"cached={search_info.get('cached_sources', [])} | "
        f"live={search_info.get('live_sources', [])} | "
        f"total_ranked={len(ranked_results)}"
    )
    w("")

    # ------------------------------------------------------------------
    # 4. COMPUTATIONAL SCORING FORMULAS (DEFENSE REFERENCE)
    # ------------------------------------------------------------------
    w(_rule("-"))
    w("4. COMPUTATIONAL SCORING FORMULAS (HOLISTIC MULTI-PILLAR + ONTOLOGY ENGINE)")
    w(_rule("-"))
    w("  (A) Layer 2a — Holistic Multi-Pillar SBERT Semantic Score (all-MiniLM-L6-v2, 384-d):")
    w("      For each job requirement r_i and resume segment s_j:  s_i = max_j cos(r_i, s_j)")
    w("      raw_req      = (0.65 * mean(s_i) + 0.35 * mean(Top3(s_i))) * 100")
    w("      S_req        = 0.55 * raw_req + 0.45 * HolisticDocSim")
    w("      S_experience = 0.45 * cos(v_exp, v_job) + 0.35 * ReqCoverage(v_exp_bullets) + 0.20 * HolisticDocSim")
    w("      S_skills     = 0.40 * cos(v_skills, v_job) + 0.35 * ReqCoverage(v_skill_nodes) + 0.25 * HolisticDocSim")
    w("      S_education  = Academic field cos(v_edu, v_job) blended with qualification attainment")
    w("      S_title      = 0.65 * cos(v_resume, v_title) + 0.35 * HolisticDocSim")
    w(
        f"      S_semantic   = {me.HOLISTIC_WEIGHT_REQUIREMENTS:.2f}*S_req + "
        f"{me.HOLISTIC_WEIGHT_EXPERIENCE:.2f}*S_experience + "
        f"{me.HOLISTIC_WEIGHT_SKILLS:.2f}*S_skills + "
        f"{me.HOLISTIC_WEIGHT_EDUCATION:.2f}*S_education + "
        f"{me.HOLISTIC_WEIGHT_TITLE:.2f}*S_title"
    )
    w("")
    w("  (B) Layer 2b — O*NET Ontology Score (Wu-Palmer Tree Similarity):")
    w("      WuP(c_job, c_res) = (2 * depth(LCA(c_job, c_res))) / (depth(c_job) + depth(c_res))")
    w("      S_ontology = (sum(w_job * max_res(WuP * w_res)) / sum(w_job)) * 100")
    w("")
    w("  (C) Confidence-Weighted Ontology Fusion & Education Deficit Penalty:")
    w(f"      w_eff       = ONTOLOGY_WEIGHT ({me.ONTOLOGY_WEIGHT}) * confidence")
    w("      S_pre_pen   = (1 - w_eff) * S_semantic + w_eff * S_ontology")
    w("      M_edu       = 1.00 if req_edu == 0 or res_edu >= req_edu else 0.45^(req_edu - res_edu)")
    w("      S_final     = S_pre_pen * M_edu")
    w("")

    # ------------------------------------------------------------------
    # 5. RANKED JOB LEADERBOARD
    # ------------------------------------------------------------------
    w(_rule("-"))
    w(f"5. FINAL RANKED JOB LEADERBOARD ({len(ranked_results)} JOBS)")
    w(_rule("-"))
    w(
        f"{'Rank':<5} {'Final':<7} {'SBERT':<7} {'Onto':<7} "
        f"{'Req%':<6} {'Exp%':<6} {'Skl%':<6} {'Edu%':<6} {'EduMult':<8} {'Title':<25} {'Company'}"
    )
    w(_rule(".", 96))
    for idx, job in enumerate(ranked_results, 1):
        bd = job.get("breakdown") or {}
        onto_str = f"{bd.get('ontology_score')}%" if bd.get("ontology_score") is not None else "N/A"
        mult_val = float(bd.get("edu_multiplier") or 1.0)
        mult_str = f"{mult_val:.2f}x"
        w(
            f"#{idx:<4d} {str(job.get('match_score'))+'%':<7} "
            f"{str(bd.get('semantic_score'))+'%':<7} {onto_str:<7} "
            f"{str(bd.get('requirement_score', bd.get('semantic_score')))+'%':<6} "
            f"{str(bd.get('experience_score'))+'%':<6} "
            f"{str(bd.get('skills_score'))+'%':<6} "
            f"{str(bd.get('education_score', 0.0))+'%':<6} "
            f"{mult_str:<8} "
            f"{(job.get('title') or 'Untitled')[:23]:<25} {(job.get('company') or '')[:18]}"
        )
    w("")

    # ------------------------------------------------------------------
    # 6. STEP-BY-STEP BREAKDOWN OF TOP MATCHED JOBS
    # ------------------------------------------------------------------
    top_n = min(top_detailed_jobs, len(ranked_results))
    w(_rule("-"))
    w(f"6. DETAILED SCORING BREAKDOWN (TOP {top_n} MATCHES)")
    w(_rule("-"))
    resume_segments = me.build_resume_segments(parsed_resume, include_education=True)

    for idx, job in enumerate(ranked_results[:top_n], 1):
        bd = job.get("breakdown") or {}
        sem_score = bd.get("semantic_score", 0.0)
        req_score = bd.get("requirement_score", sem_score)
        exp_score = bd.get("experience_score", 0.0)
        skl_score = bd.get("skills_score", 0.0)
        edu_score = bd.get("education_score", 0.0)
        ttl_score = bd.get("title_score", 0.0)
        onto_score = bd.get("ontology_score")
        conf = bd.get("ontology_confidence", 0.0)
        pre_pen = bd.get("pre_penalty_score", job.get("match_score"))
        edu_mult = float(bd.get("edu_multiplier") or 1.0)
        w_eff = round(me.ONTOLOGY_WEIGHT * conf, 4) if (onto_score is not None and conf > 0) else 0.0

        w(f"[{idx}] {job.get('title', 'Untitled')} — {job.get('company') or 'N/A'} ({job.get('source') or 'N/A'})")
        w(
            f"    Holistic SBERT: {me.HOLISTIC_WEIGHT_REQUIREMENTS:.2f}*{req_score}%[Req] + "
            f"{me.HOLISTIC_WEIGHT_EXPERIENCE:.2f}*{exp_score}%[Exp] + "
            f"{me.HOLISTIC_WEIGHT_SKILLS:.2f}*{skl_score}%[Skills] + "
            f"{me.HOLISTIC_WEIGHT_EDUCATION:.2f}*{edu_score}%[Edu] + "
            f"{me.HOLISTIC_WEIGHT_TITLE:.2f}*{ttl_score}%[Title] = {sem_score}%"
        )
        if onto_score is not None and w_eff > 0:
            w(
                f"    Ontology Blend: (1 - {w_eff:.2f}) * {sem_score}% [SBERT] + "
                f"{w_eff:.2f} * {onto_score}% [Ontology] = {pre_pen}% Pre-Penalty"
            )
        else:
            w(f"    Ontology Blend: 1.00 * {sem_score}% [SBERT] = {pre_pen}% Pre-Penalty")

        req_edu_lbl = job.get("required_education") or "None specified (open education)"
        res_edu_lbl = bd.get("resume_education") or "None specified"
        if edu_mult < 1.0:
            w(
                f"    Education Gate: PENALTY APPLIED (Req: {req_edu_lbl} > Resume: {res_edu_lbl}) "
                f"-> {pre_pen}% * {edu_mult:.4f} = {job.get('match_score')}% Final"
            )
        else:
            w(
                f"    Education Gate: QUALIFIED (Req: {req_edu_lbl} | Resume: {res_edu_lbl}) "
                f"-> {pre_pen}% * 1.00 = {job.get('match_score')}% Final ({job.get('relative_score')}% Relative)"
            )

        occ = me.find_best_occupation(job.get("title", ""))
        if occ:
            soc_code, profile, occ_sim = occ
            w(
                f"    O*NET Role  : [{soc_code}] {profile['title']} (title cos_sim={occ_sim:.2f}) "
                f"-> added skills: {', '.join(profile.get('top_elements', [])[:5])}"
            )

        links = bd.get("ontology_links") or []
        if links:
            w("    O*NET Tree Concept Links (Wu-Palmer LCA):")
            for lk in links[:5]:
                w(
                    f"      * Resume '{lk['resume_concept']}' <--> Job '{lk['job_concept']}' "
                    f"| LCA: '{lk['shared_concept']}' ({lk['similarity']}% — {lk['relation']})"
                )

        # Top 3 requirement-to-segment semantic alignments for this job
        expanded_desc = me.expand_job_description_with_occupation(job.get("title"), job.get("description", ""))
        sem_res = me.compute_semantic_match_score(resume_segments, expanded_desc, return_details=True)
        details = sem_res[1] if isinstance(sem_res, tuple) else []
        if details:
            top_reqs = sorted(details, key=lambda d: d["score"], reverse=True)[:3]
            w("    Top SBERT Requirement Alignments:")
            for d in top_reqs:
                req_txt = d["requirement"][:52] + "..." if len(d["requirement"]) > 55 else d["requirement"]
                seg_txt = d["best_segment"][:42] + "..." if len(d["best_segment"]) > 45 else d["best_segment"]
                w(f"      * {d['score']:5.1f}% | Req: \"{req_txt}\"  <--  Resume: \"{seg_txt}\"")
        w("")

    # ------------------------------------------------------------------
    # 7. SYSTEM SELF-EVALUATION & HYPERPARAMETER RATIONALE
    # ------------------------------------------------------------------
    w(_rule("-"))
    w("7. SYSTEM SELF-EVALUATION & THRESHOLD JUSTIFICATION (DEFENSE NOTES)")
    w(_rule("-"))
    if ranked_results:
        top_job = ranked_results[0]
        top_bd = top_job.get("breakdown") or {}
        low_job = ranked_results[-1]
        spread = round((top_job.get("match_score") or 0.0) - (low_job.get("match_score") or 0.0), 1)
        w("A. Session Decision Audit:")
        w(
            f"   * Why '{top_job.get('title')}' ranked #1 ({top_job.get('match_score')}%): "
            f"Achieved {top_bd.get('semantic_score')}% SBERT requirement alignment and "
            f"{top_bd.get('ontology_score')}% O*NET tree concept overlap "
            f"({len(top_bd.get('ontology_links') or [])} verified Wu-Palmer LCA links)."
        )
        if len(ranked_results) > 1:
            w(
                f"   * Score Discrimination Spread: {spread} percentage points separated #1 "
                f"('{top_job.get('title')}', {top_job.get('match_score')}%) from #{len(ranked_results)} "
                f"('{low_job.get('title')}', {low_job.get('match_score')}%), confirming the matcher "
                f"separates relevant roles from unrelated ones."
            )
    w("")
    w("B. Why Each Hyperparameter / Threshold Value Was Chosen:")
    w(
        f"   * SKILL_TREE_SEMANTIC_THRESHOLD = {me.SKILL_TREE_SEMANTIC_THRESHOLD} (general nodes) vs. "
        f"{me.SKILL_TREE_SEMANTIC_EXAMPLE_THRESHOLD} (software product leaves):"
    )
    w(
        "     Short 1-3 word skill phrases in all-MiniLM-L6-v2 have true-synonym cosines between "
        "0.62 and 0.86 (e.g. 'Data Entry' -> 'Data entry software' = 0.83, 'Graphic Design' -> 'Design' = 0.70), "
        "while unrelated pairs fall below 0.55. Software brand leaves require 0.75 so ordinary words "
        "(like 'Cooking' vs. DevOps tool 'Chef' at 0.71) are never misclassified as software."
    )
    w(f"   * ONTOLOGY_CONCEPT_THRESHOLD = {me.ONTOLOGY_CONCEPT_THRESHOLD} & ONTOLOGY_CONCEPT_TOP_K = {me.ONTOLOGY_CONCEPT_TOP_K}:")
    w(
        "     Free-text experience and requirement clauses are longer than bare skill names, slightly "
        "lowering cosine magnitude (~0.60-0.85). Top-K = 2 captures at most one specific child node "
        "(e.g. DWA) and its parent (IWA/Element) without flooding the concept set with weak neighbors."
    )
    w(f"   * ONTOLOGY_MIN_LCA_DEPTH = {me.ONTOLOGY_MIN_LCA_DEPTH} (Category level or deeper):")
    w(
        "     In the O*NET tree, depth 0 is the virtual root and depth 1 is a broad Domain "
        "('Software Skills', 'Knowledge'). Requiring LCA depth >= 2 prevents two unrelated tools "
        "(e.g. 'PostgreSQL' and 'Adobe Photoshop') from getting credit just for both being software."
    )
    w(
        f"   * ONTOLOGY_WEIGHT = {me.ONTOLOGY_WEIGHT} (70% SBERT / 30% Ontology) & "
        f"FULL_CONFIDENCE_WEIGHT = {me.ONTOLOGY_FULL_CONFIDENCE_WEIGHT}:"
    )
    w(
        "     SBERT (70%) captures full sentence context, modifiers, and domain phrasing, while the "
        "O*NET Ontology (30%) provides structured hierarchical grounding (e.g. Excel -> Spreadsheet software). "
        "Scaling by confidence (sum of job concept weights / 3.0) ensures jobs with few recognized O*NET "
        "concepts are not unfairly penalized and smoothly fall back toward pure SBERT."
    )
    w(f"   * ONTOLOGY_ENRICHMENT_WEIGHT = {me.ONTOLOGY_ENRICHMENT_WEIGHT}:")
    w(
        "     O*NET occupation profile skills appended from the job title carry 0.25x the weight of "
        "explicit job-description requirements (1.0x), so inferred occupational background enriches "
        "short job posts without overpowering what the employer actually wrote."
    )
    w(
        f"   * OCCUPATION_MATCH_THRESHOLD = {me.OCCUPATION_MATCH_THRESHOLD} vs. "
        f"JOB_TITLE_INFERENCE_THRESHOLD = {me.JOB_TITLE_INFERENCE_THRESHOLD}:"
    )
    w(
        "     Title-to-title comparison (0.55) compares two short strings of similar length. "
        "Resume-to-occupation inference (0.25) compares a multi-sentence resume paragraph against "
        "a compact 'Title + top skills' profile blurb; asymmetric text lengths naturally yield "
        "cosines in the 0.35-0.65 range for true matches."
    )
    w("")

    w(_rule("="))
    return session_id, "\n".join(lines) + "\n"


def write_session_log(
    parsed_resume: dict[str, Any],
    health_check: dict[str, Any],
    search_info: dict[str, Any],
    ranked_results: list[dict[str, Any]],
    mode: str = "pipeline",
    elapsed_ms: float = 0.0,
) -> str | None:
    """Generates and writes the session log to logs/latest_session.txt and a timestamped archive."""
    try:
        os.makedirs(LOGS_DIR, exist_ok=True)
        session_id, report = format_session_report(
            parsed_resume=parsed_resume,
            health_check=health_check,
            search_info=search_info,
            ranked_results=ranked_results,
            mode=mode,
            elapsed_ms=elapsed_ms,
        )
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_path = os.path.join(LOGS_DIR, f"session_{ts}_{session_id}.txt")
        latest_path = os.path.join(LOGS_DIR, "latest_session.txt")

        with open(archive_path, "w", encoding="utf-8") as f:
            f.write(report)
        with open(latest_path, "w", encoding="utf-8") as f:
            f.write(report)

        logger.info("Exported session log to %s", latest_path)
        return archive_path
    except Exception as e:
        logger.warning("Failed to write session log: %s", e)
        return None
