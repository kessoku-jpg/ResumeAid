"""
Connects resume parsing and job matching into a single flow:
resume -> parse_resume() -> rank_jobs_for_resume() -> matches.

Defaults to fetching from all sources (PhilJobNet, Adzuna, OnlineJobs, plus JSearch for PH)
and automatically derives search queries from resume skills.
"""

import argparse
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor

from resume_parser import parse_resume
from matching_engine import rank_jobs_for_resume, infer_job_title
from session_logger import write_session_log

logger = logging.getLogger("resumeaid.pipeline")

DEFAULT_COUNTRY = "ph"

# API sources whose results depend on the searched country (used in cache keys)
COUNTRY_SCOPED_SOURCES = {"adzuna", "jsearch"}

try:
    from philjobnet_scraper import search_jobs as search_philjobnet
    PHILJOBNET_AVAILABLE = True
except ImportError:
    search_philjobnet = None
    PHILJOBNET_AVAILABLE = False

try:
    from job_scraper import search_jobs as search_adzuna
    ADZUNA_AVAILABLE = True
except ImportError:
    search_adzuna = None
    ADZUNA_AVAILABLE = False

try:
    from jsearch_scraper import search_jobs as search_jsearch
    JSEARCH_AVAILABLE = True
except ImportError:
    search_jsearch = None
    JSEARCH_AVAILABLE = False

try:
    from onlinejobs_scraper import search_jobs as search_onlinejobs
    ONLINEJOBS_AVAILABLE = True
except ImportError:
    search_onlinejobs = None
    ONLINEJOBS_AVAILABLE = False

try:
    from resume_improver import analyze_parsed_resume, print_report, build_checklist
    IMPROVER_AVAILABLE = True
except ImportError:
    analyze_parsed_resume = None
    print_report = None
    build_checklist = None
    IMPROVER_AVAILABLE = False

try:
    from job_cache import get_cached_jobs, set_cached_jobs
    CACHE_AVAILABLE = True
except ImportError:
    get_cached_jobs = None
    set_cached_jobs = None
    CACHE_AVAILABLE = False

from job_attributes import enrich_job


# Fallback placeholder listings if APIs fail or return nothing.
# Spans broad industries so any resume gets a meaningful spread of scores.
# Keep this a single module-level list: run_pipeline() identity-checks it
# (`is SAMPLE_JOB_LISTINGS`) to flag results as placeholders.
SAMPLE_JOB_LISTINGS = [
    # --- Information Technology ---
    {
        "title": "Full-Stack Web Developer",
        "company": "Example Tech Co.",
        "location": "Makati City, Metro Manila",
        "description": (
            "Build and maintain web applications using JavaScript, React, "
            "Node.js, Python, and SQL databases. Experience with REST APIs, "
            "Git version control, Docker, and Agile/Scrum teams is a plus."
        ),
        "url": "",
    },
    {
        "title": "IT Support Specialist",
        "company": "Example Systems Inc.",
        "location": "Quezon City, Metro Manila",
        "description": (
            "Provide technical support and troubleshooting for hardware, "
            "software, and network issues. Install and configure Windows, "
            "Microsoft Office, printers, and LAN/Wi-Fi. Strong customer "
            "service and documentation skills required."
        ),
        "url": "",
    },
    {
        "title": "Data Analyst",
        "company": "Example Analytics Group",
        "location": "Taguig City, Metro Manila",
        "description": (
            "Analyze business data using Excel, SQL, and Python. Build "
            "dashboards and reports in Power BI or Tableau, perform "
            "statistical analysis, and present insights to stakeholders."
        ),
        "url": "",
    },
    {
        "title": "Graphic Designer",
        "company": "Example Creative Studio",
        "location": "Remote",
        "description": (
            "Create visual content for social media, print, and web using "
            "Adobe Photoshop, Illustrator, InDesign, and Canva. Knowledge "
            "of branding, typography, layout, and basic video editing."
        ),
        "url": "",
    },
    # --- Business, Admin & BPO ---
    {
        "title": "Customer Service Representative",
        "company": "Example Contact Center",
        "location": "Pasig City, Metro Manila",
        "description": (
            "Handle inbound calls, emails, and chat for international "
            "clients. Excellent English communication, active listening, "
            "problem solving, and CRM data entry. Willing to work night "
            "shifts. Fresh graduates welcome."
        ),
        "url": "",
    },
    {
        "title": "Administrative Assistant",
        "company": "Example Admin Services",
        "location": "Cebu City, Cebu",
        "description": (
            "Manage schedules, filing, correspondence, and office supplies. "
            "Proficient in Microsoft Word, Excel, and Google Workspace. "
            "Strong organization, time management, and data entry skills."
        ),
        "url": "",
    },
    {
        "title": "Virtual Assistant",
        "company": "Example Remote Staffing",
        "location": "Remote",
        "description": (
            "Support overseas clients with email management, calendar "
            "scheduling, research, social media posting, and bookkeeping "
            "tasks. Self-motivated with reliable internet and good written "
            "English."
        ),
        "url": "",
    },
    {
        "title": "Human Resources Assistant",
        "company": "Example People Solutions",
        "location": "Mandaluyong City, Metro Manila",
        "description": (
            "Assist with recruitment, onboarding, payroll, timekeeping, and "
            "employee records. Knowledge of Philippine labor law, SSS, "
            "PhilHealth, and Pag-IBIG processes. Good interpersonal skills."
        ),
        "url": "",
    },
    {
        "title": "Sales and Marketing Associate",
        "company": "Example Retail Brands",
        "location": "Davao City, Davao del Sur",
        "description": (
            "Generate leads, meet sales targets, and build client "
            "relationships. Plan digital marketing campaigns, social media "
            "content, and product promotions. Strong negotiation and "
            "presentation skills."
        ),
        "url": "",
    },
    # --- Finance & Accounting ---
    {
        "title": "Accounting Staff / Bookkeeper",
        "company": "Example Finance Corp.",
        "location": "Makati City, Metro Manila",
        "description": (
            "Prepare journal entries, bank reconciliations, accounts "
            "payable and receivable, and financial statements. Familiar "
            "with QuickBooks or Xero, Excel, and BIR tax filing. CPA or "
            "accountancy graduate preferred."
        ),
        "url": "",
    },
    # --- Healthcare ---
    {
        "title": "Staff Nurse",
        "company": "Example Medical Center",
        "location": "Manila, Metro Manila",
        "description": (
            "Provide patient care, administer medication, monitor vital "
            "signs, and maintain medical records. Licensed Registered Nurse "
            "with BLS/ACLS certification. Strong communication and "
            "teamwork in a hospital setting."
        ),
        "url": "",
    },
    {
        "title": "Medical Technologist",
        "company": "Example Diagnostics Laboratory",
        "location": "Iloilo City, Iloilo",
        "description": (
            "Perform laboratory tests including hematology, clinical "
            "chemistry, and microbiology. Operate and calibrate lab "
            "equipment, ensure quality control, and record results "
            "accurately. Licensed RMT required."
        ),
        "url": "",
    },
    # --- Education ---
    {
        "title": "Elementary / High School Teacher",
        "company": "Example Learning Academy",
        "location": "Baguio City, Benguet",
        "description": (
            "Plan lessons, deliver classroom instruction, assess student "
            "progress, and manage classroom behavior. LET passer with "
            "strong communication, curriculum development, and "
            "online teaching experience preferred."
        ),
        "url": "",
    },
    # --- Engineering & Technical ---
    {
        "title": "Civil Engineer",
        "company": "Example Construction & Development",
        "location": "Cavite",
        "description": (
            "Prepare structural plans, cost estimates, and project "
            "schedules. Supervise construction sites, ensure safety "
            "compliance, and coordinate with contractors. AutoCAD and "
            "licensed Civil Engineer required."
        ),
        "url": "",
    },
    {
        "title": "Electrician",
        "company": "Example Building Services",
        "location": "Laguna",
        "description": (
            "Install, maintain, and repair electrical wiring, panels, and "
            "lighting systems in residential and commercial buildings. "
            "Read blueprints and follow safety codes. TESDA NC II "
            "certification preferred."
        ),
        "url": "",
    },
    {
        "title": "Production Operator",
        "company": "Example Manufacturing Inc.",
        "location": "Batangas",
        "description": (
            "Operate production machines, perform quality inspections, and "
            "follow standard operating procedures and 5S. Able to work "
            "shifting schedules. High school or vocational graduate."
        ),
        "url": "",
    },
    # --- Logistics & Transport ---
    {
        "title": "Warehouse and Logistics Coordinator",
        "company": "Example Logistics Hub",
        "location": "Valenzuela City, Metro Manila",
        "description": (
            "Manage inventory, receiving, dispatching, and shipment "
            "tracking. Use Excel and inventory management systems, "
            "coordinate with delivery drivers and suppliers. Forklift "
            "experience is a plus."
        ),
        "url": "",
    },
    {
        "title": "Delivery Driver",
        "company": "Example Express Couriers",
        "location": "Cagayan de Oro, Misamis Oriental",
        "description": (
            "Deliver parcels safely and on time, plan routes, and maintain "
            "vehicle condition. Valid professional driver's license with "
            "knowledge of local roads and good customer service."
        ),
        "url": "",
    },
    # --- Hospitality & Food Service ---
    {
        "title": "Hotel Front Desk Officer",
        "company": "Example Resort & Hotel",
        "location": "Boracay, Aklan",
        "description": (
            "Handle guest check-in and check-out, reservations, inquiries, "
            "and complaints. Strong customer service, cash handling, and "
            "communication skills. Hospitality or tourism graduate preferred."
        ),
        "url": "",
    },
    {
        "title": "Cook / Kitchen Staff",
        "company": "Example Restaurant Group",
        "location": "Pampanga",
        "description": (
            "Prepare and cook menu items, maintain food safety and "
            "sanitation standards, manage kitchen inventory, and work "
            "efficiently in a fast-paced team. Culinary training or TESDA "
            "Cookery NC II is an advantage."
        ),
        "url": "",
    },
]


def build_search_query_from_resume(parsed_resume, max_skills=4):
    """
    Auto-derives search query using semantic occupation inference, 
    falling back to joining top skills as keywords.
    Returns (query_string, confidence_score).
    """
    inferred = infer_job_title(parsed_resume)
    if inferred:
        title, score = inferred
        return title, score

    skills = parsed_resume.get("explicit_skills") or parsed_resume.get("skills") or []
    top_skills = [s for s in skills if s][:max_skills]
    if not top_skills:
        return None, None
    return " ".join(top_skills), None


def _try_fetch_philjobnet(query, max_results):
    """Fetches PhilJobNet listings, returning [] on failure."""
    if not PHILJOBNET_AVAILABLE or search_philjobnet is None:
        logger.warning("philjobnet_scraper.py not found or 'beautifulsoup4' not installed — skipping PhilJobNet")
        return []
    try:
        return search_philjobnet(query, max_results=max_results)
    except Exception as e:
        logger.warning("Couldn't fetch live PhilJobNet listings (%s)", e)
        return []


def _try_fetch_adzuna(query, country, results_per_page):
    """Fetches Adzuna API listings, returning [] on failure."""
    if not ADZUNA_AVAILABLE or search_adzuna is None:
        logger.warning("job_scraper.py not found or 'requests' not installed — skipping Adzuna")
        return []
    try:
        return search_adzuna(query, country=country, results_per_page=results_per_page)
    except Exception as e:
        logger.warning("Couldn't fetch live Adzuna listings (%s)", e)
        return []


def _try_fetch_jsearch(query, country, results_per_page):
    """Fetches JSearch (RapidAPI) listings, returning [] on failure."""
    if not JSEARCH_AVAILABLE or search_jsearch is None:
        logger.warning("jsearch_scraper.py not found or 'requests' not installed — skipping JSearch")
        return []
    try:
        return search_jsearch(query, country=country, results_per_page=results_per_page)
    except Exception as e:
        logger.warning("Couldn't fetch live JSearch listings (%s)", e)
        return []


def _try_fetch_onlinejobs(query, max_results):
    """Fetches OnlineJobs.ph listings, returning [] on failure."""
    if not ONLINEJOBS_AVAILABLE or search_onlinejobs is None:
        logger.warning("onlinejobs_scraper.py not found or 'beautifulsoup4' not installed — skipping OnlineJobs.ph")
        return []
    try:
        return search_onlinejobs(query, max_results=max_results)
    except Exception as e:
        logger.warning("Couldn't fetch live OnlineJobs.ph listings (%s)", e)
        return []


def _normalize_key(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe_jobs(jobs):
    """Removes duplicate listings (same URL, or same title + company) across sources."""
    seen_urls, seen_pairs, unique = set(), set(), []
    for job in jobs:
        url = (job.get("url") or "").strip().lower()
        pair = (_normalize_key(job.get("title")), _normalize_key(job.get("company")))
        if (url and url in seen_urls) or (pair[0] and pair in seen_pairs):
            continue
        if url:
            seen_urls.add(url)
        if pair[0]:
            seen_pairs.add(pair)
        unique.append(job)
    return unique


def get_job_listings(search_query=None, country=DEFAULT_COUNTRY, source="all", results_per_source=10, force_refresh=False, return_meta=False):
    """
    Returns aggregated job listings from the requested sources.
    Uses SQLite job cache to return instant results (<10ms) when available.
    Only scrapes sources that are not in cache or when force_refresh is True.
    Returns SAMPLE_JOB_LISTINGS (identity-checkable) when nothing live or cached is found.
    """
    if not search_query:
        meta = {"from_cache": False, "cached_sources": [], "live_sources": [], "is_placeholder": True}
        return (SAMPLE_JOB_LISTINGS, meta) if return_meta else SAMPLE_JOB_LISTINGS

    if source in ("all", "both"):
        requested_sources = ["philjobnet", "onlinejobs", "adzuna"]
        # JSearch covers the Philippines (Adzuna does not), so add it only for PH searches.
        if (country or "").lower() == "ph":
            requested_sources.append("jsearch")
    elif source == "onlinejobs":
        requested_sources = ["onlinejobs"]
    elif source == "adzuna":
        requested_sources = ["adzuna"]
    elif source == "jsearch":
        requested_sources = ["jsearch"]
    else:
        requested_sources = ["philjobnet"]

    cached_jobs_map = {}
    cached_sources = []
    live_sources = []
    sources_to_scrape = []

    if CACHE_AVAILABLE and get_cached_jobs is not None and not force_refresh:
        for src in requested_sources:
            cached_res = get_cached_jobs(src, search_query, country=(country if src in COUNTRY_SCOPED_SOURCES else None))
            cached_jobs = cached_res.get("jobs") if cached_res else None
            if isinstance(cached_jobs, list) and cached_jobs:
                age_sec = float(cached_res.get("age_seconds") or 0.0) if cached_res else 0.0
                cached_jobs_map[src] = cached_jobs
                cached_sources.append(src)
                logger.info("Retrieved %d cached listings for %s ('%s', age: %.1fm)",
                            len(cached_jobs), src, search_query, age_sec / 60.0)
            else:
                sources_to_scrape.append(src)
    else:
        sources_to_scrape = list(requested_sources)

    if sources_to_scrape:
        logger.info("Scraping live listings for: %s", ", ".join(sources_to_scrape))

        def _fetch_source(src):
            if src == "philjobnet":
                return src, _try_fetch_philjobnet(search_query, results_per_source)
            elif src == "adzuna":
                return src, _try_fetch_adzuna(search_query, country, results_per_source)
            elif src == "jsearch":
                return src, _try_fetch_jsearch(search_query, country, results_per_source)
            elif src == "onlinejobs":
                # Max 6 results to respect crawl rate and keep latency reasonable
                return src, _try_fetch_onlinejobs(search_query, min(results_per_source, 6))
            return src, []

        with ThreadPoolExecutor(max_workers=max(1, len(sources_to_scrape))) as executor:
            futures = [executor.submit(_fetch_source, src) for src in sources_to_scrape]
            for f in futures:
                src, scraped_jobs = f.result()
                if scraped_jobs:
                    live_sources.append(src)
                    cached_jobs_map[src] = scraped_jobs
                    if CACHE_AVAILABLE and set_cached_jobs is not None:
                        set_cached_jobs(src, search_query, scraped_jobs, country=(country if src in COUNTRY_SCOPED_SOURCES else None))
                else:
                    # Fallback to stale cached data if live scrape returned nothing
                    if CACHE_AVAILABLE and get_cached_jobs is not None:
                        stale_res = get_cached_jobs(src, search_query, country=(country if src in COUNTRY_SCOPED_SOURCES else None), allow_stale=True)
                        stale_jobs = stale_res.get("jobs") if stale_res else None
                        if isinstance(stale_jobs, list) and stale_jobs:
                            logger.warning("Using stale cache (%d jobs) for '%s' after live scrape returned empty",
                                           len(stale_jobs), src)
                            cached_jobs_map[src] = stale_jobs
                            cached_sources.append(src)

    all_jobs = []
    for src in requested_sources:
        # Tag each listing with the board it came from (used by the source filter)
        all_jobs.extend({**job, "source": src} for job in cached_jobs_map.get(src, []))

    jobs = dedupe_jobs(all_jobs)
    if jobs:
        logger.info("Combined %d listings across %s (%d unique)",
                    len(all_jobs), ", ".join(requested_sources), len(jobs))
    else:
        logger.warning("No live or cached results for '%s' — using placeholder listings", search_query)
        jobs = SAMPLE_JOB_LISTINGS

    is_placeholder = jobs is SAMPLE_JOB_LISTINGS
    meta = {
        "from_cache": len(cached_sources) > 0 and len(live_sources) == 0,
        "cached_sources": cached_sources,
        "live_sources": live_sources,
        "is_placeholder": is_placeholder,
    }

    if return_meta:
        return jobs, meta
    return jobs


def run_pipeline(resume_filepath, job_listings=None, search_query=None, country=DEFAULT_COUNTRY, source="all", force_refresh=False):
    """
    Full pipeline: parses resume and ranks it against job listings.
    Automatically derives a search query if none is provided.
    Supports force_refresh to bypass the job cache when requested.
    """
    t0 = time.perf_counter()
    logger.info("Parsing resume")
    parsed_resume = parse_resume(resume_filepath)

    # Don't log name/email/phone — resumes contain personal data.
    logger.info("Detected %d skill(s)", len(parsed_resume.get("skills") or []))

    # Run diagnostics and temporarily apply suggested skills for matching
    health_check = {"issues": [], "suggestions": [], "suggested_skills": [], "checklist": []}
    if IMPROVER_AVAILABLE and analyze_parsed_resume is not None and build_checklist is not None and print_report is not None:
        issues, suggestions, suggested_skills = analyze_parsed_resume(parsed_resume, resume_filepath)
        # Checklist reflects what was actually in the file (before auto-applied skills)
        health_check = {"issues": issues, "suggestions": suggestions, "suggested_skills": suggested_skills,
                        "checklist": build_checklist(parsed_resume)}
        print()
        print_report(resume_filepath, issues, suggestions, suggested_skills)

        if len(parsed_resume.get("explicit_skills") or []) < 5 and suggested_skills:
            existing_explicit = list(parsed_resume.get("explicit_skills") or [])
            existing_exp_lower = {s.lower() for s in existing_explicit}
            for skill in suggested_skills:
                if skill.lower() not in existing_exp_lower:
                    existing_explicit.append(skill)
                    existing_exp_lower.add(skill.lower())
                if len(existing_explicit) >= 15:
                    break
            parsed_resume["explicit_skills"] = existing_explicit
            # Keep the display "skills" list consistent too, without duplicating
            existing_lower = {s.lower() for s in parsed_resume.get("skills", [])}
            for skill in existing_explicit:
                if skill.lower() not in existing_lower:
                    parsed_resume.setdefault("skills", []).append(skill)
            logger.info("Auto-applied suggested skill(s) for this matching run "
                        "(the resume file itself is unchanged).")

    return _search_and_rank(
        parsed_resume, health_check, job_listings, search_query, country, source, force_refresh,
        mode="file_upload", start_time=t0,
    )


def _clean_text(value, max_len):
    return (str(value).strip()[:max_len] or None) if value else None


def profile_to_parsed_resume(profile):
    """
    Turns a user-edited profile (from the web UI's resume editor) into the
    parsed-resume shape the matcher expects. The user confirmed these
    skills, so they are all treated as explicit (high-confidence) skills.
    """
    skills, seen = [], set()
    for raw in profile.get("skills") or []:
        skill = str(raw).strip()[:80]
        if skill and skill.lower() not in seen:
            seen.add(skill.lower())
            skills.append(skill)
        if len(skills) >= 100:
            break

    experience = _clean_text(profile.get("experience"), 20000)
    education = _clean_text(profile.get("education"), 20000)
    raw_sections = {}
    if skills:
        raw_sections["skills"] = ", ".join(skills)
    if experience:
        raw_sections["experience"] = experience
    if education:
        raw_sections["education"] = education

    return {
        "name": _clean_text(profile.get("name"), 120),
        "email": _clean_text(profile.get("email"), 200),
        "phone": _clean_text(profile.get("phone"), 50),
        "skills": skills,
        "explicit_skills": skills,
        "inline_skills": [],
        "education": education,
        "experience": experience,
        "detected_section_names": list(raw_sections.keys()),
        "raw_sections": raw_sections,
    }


def run_pipeline_from_profile(profile, search_query=None, country=DEFAULT_COUNTRY, source="all", force_refresh=False):
    """
    Re-runs matching from an edited profile instead of a file: no parsing,
    and the job cache makes it near-instant when the search query is unchanged.
    """
    t0 = time.perf_counter()
    parsed_resume = profile_to_parsed_resume(profile)
    health_check = {"issues": [], "suggestions": [], "suggested_skills": [], "checklist": []}
    if IMPROVER_AVAILABLE and analyze_parsed_resume is not None and build_checklist is not None:
        # No file path: skips the raw-text checks (suggested skills, word count)
        issues, suggestions, _ = analyze_parsed_resume(parsed_resume, "")
        health_check = {"issues": issues, "suggestions": suggestions, "suggested_skills": [],
                        "checklist": build_checklist(parsed_resume)}
    return _search_and_rank(
        parsed_resume, health_check, None, search_query, country, source, force_refresh,
        mode="profile_rematch", start_time=t0,
    )


def _search_and_rank(parsed_resume, health_check, job_listings, search_query, country, source, force_refresh,
                     mode="pipeline", start_time=None):
    """Shared tail of both pipelines: pick a query, fetch listings, rank them."""
    t0 = start_time if start_time is not None else time.perf_counter()
    search_info: dict[str, object] = {
        "query": search_query,
        "confidence": None,
        "source": source,
        "is_placeholder": False,
        "from_cache": False,
        "cached_sources": [],
        "live_sources": [],
    }
    if job_listings is None:
        query = search_query
        confidence = None
        if query is None:
            query, confidence = build_search_query_from_resume(parsed_resume)
            if query and confidence is not None:
                logger.info('Inferred likely occupation: "%s" (confidence: %.0f%%)', query, confidence * 100)
            elif query:
                logger.info('Auto-detected search query from skills: "%s"', query)
            else:
                logger.info("No usable skills detected to build a search query from")

        listings_res = get_job_listings(
            query, country=country, source=source, force_refresh=force_refresh, return_meta=True
        )
        if isinstance(listings_res, tuple):
            fetched_jobs, cache_meta = listings_res
        else:
            fetched_jobs, cache_meta = listings_res, {}
        job_listings = fetched_jobs if isinstance(fetched_jobs, list) else SAMPLE_JOB_LISTINGS
        meta_dict = cache_meta if isinstance(cache_meta, dict) else {}
        search_info = {
            "query": query,
            "confidence": confidence,
            "source": source,
            "is_placeholder": job_listings is SAMPLE_JOB_LISTINGS,
            "from_cache": meta_dict.get("from_cache", False),
            "cached_sources": meta_dict.get("cached_sources", []),
            "live_sources": meta_dict.get("live_sources", []),
        }

    # Normalize salary / work setup / job type / posting date for filtering.
    # Done after the cache so older cached entries get the same fields.
    default_source = "sample" if search_info["is_placeholder"] else None
    job_listings = [enrich_job(job, default_source=default_source) for job in job_listings]

    logger.info("Matching against %d job listings...", len(job_listings))
    ranked_results = rank_jobs_for_resume(parsed_resume, job_listings)

    for job in ranked_results:
        logger.info("%s%% raw / %s%% relative — %s%s", job['match_score'], job['relative_score'],
                    job.get('title', 'Untitled listing'),
                    f" at {job['company']}" if job.get('company') else '')

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    log_path = write_session_log(
        parsed_resume=parsed_resume,
        health_check=health_check,
        search_info=search_info,
        ranked_results=ranked_results,
        mode=mode,
        elapsed_ms=elapsed_ms,
    )

    return {
        "parsed_resume": parsed_resume,
        "health_check": health_check,
        "search_info": search_info,
        "ranked_results": ranked_results,
        "session_log": log_path,
    }



def _parse_args(argv=None):
    """CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Parse a resume and rank live job listings against it.",
        epilog="--country applies to Adzuna and JSearch; 'ph' is not supported by Adzuna and auto-falls back to 'gb', and JSearch is added automatically when the country is 'ph'.",
    )
    parser.add_argument("resume_path", help="Path to a .pdf or .docx resume")
    parser.add_argument("--query", default=None,
                        help="Custom search query (default: auto-derived from the resume)")
    parser.add_argument("--country", default=DEFAULT_COUNTRY, help=f"Country code (default: {DEFAULT_COUNTRY})")
    parser.add_argument("--source", default="all", choices=["all", "philjobnet", "adzuna", "jsearch", "onlinejobs"],
                        help="Job source (default: all, merged and ranked together)")
    parser.add_argument("--refresh", "--force-refresh", action="store_true",
                        help="Force live scraping, bypassing the local job cache")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    args = _parse_args()
    result = run_pipeline(
        args.resume_path,
        search_query=args.query,
        country=args.country,
        source=args.source,
        force_refresh=args.refresh,
    )

    print("\n--- Ranked matches ---")
    for job in result["ranked_results"]:
        print(f"\n{job['match_score']}% raw / {job['relative_score']}% relative  —  {job.get('title', 'Untitled listing')}"
              f"{' at ' + job['company'] if job.get('company') else ''}")
        print(f"   {job['comment']}")
        if job.get("url"):
            print(f"   {job['url']}")
