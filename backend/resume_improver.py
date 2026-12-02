"""Diagnoses resume structural problems and suggests improvements."""

import json
import os
import re
import sys

from resume_parser import parse_resume, clean_text, extract_text, split_into_sections

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SKILL_TREE_PATH = os.path.join(_THIS_DIR, "skill_tree.json")

# Real O*NET entries are often vendor-prefixed ("Oracle Java",
# "Microsoft Excel", "Adobe Photoshop") because O*NET tracks specific
# commercial products. A resume almost always just says "Java" or
# "Excel" plainly — so an exact-match lookup against raw O*NET keys
# would miss the vast majority of real mentions. Stripping these
# known vendor prefixes at load time creates an ADDITIONAL alias
# ("java" -> same category as "oracle java") without losing the
# original entry.
KNOWN_VENDOR_PREFIXES = [
    "oracle", "microsoft", "ibm", "adobe", "google", "apache", "amazon",
    "sap", "autodesk", "atlassian", "salesforce.com inc", "salesforce.com",
    "red hat", "vmware", "cisco", "intuit", "novell", "sun microsystems",
    "hewlett packard", "apple",
]

# Some vendor products ARE common English words on their own (Word,
# Access, Excel is borderline-fine but Office/Database/Server are
# genuinely ambiguous) — stripping the vendor prefix from these would
# recreate the exact "bare ambiguous word" bug already found and fixed
# once in matching_engine.py (a resume mentioning "employee database"
# in an unrelated sense would falsely "match" Oracle Database). Block
# these specific words from ever becoming a bare alias; the full
# vendor-prefixed form ("oracle database") stays in the vocabulary,
# just not the ambiguous bare word alone.
AMBIGUOUS_BARE_WORDS = {
    "word", "access", "office", "database", "works", "project", "server",
    "exchange", "explorer", "edge", "teams", "forms", "planner", "stream",
    "flow", "power", "designer", "paint", "notes", "one", "view", "reader",
    "writer", "impress", "draw", "base", "calc", "publisher", "visio",
}


def _load_skill_vocabulary():
    """Loads O*NET skill tree and creates a vocabulary set for resume scanning."""
    try:
        with open(_SKILL_TREE_PATH, encoding="utf-8") as f:
            tree = json.load(f)
    except FileNotFoundError:
        return set(), {}

    vocabulary = set()
    display_names = {}

    for node in tree.get("nodes", {}).values():
        if node.get("type") not in ("example", "element"):
            continue
        raw_key = node["name"].lower().strip()
        if not raw_key:
            continue
        vocabulary.add(raw_key)
        display_names[raw_key] = node["name"]

        for vendor in KNOWN_VENDOR_PREFIXES:
            if raw_key.startswith(vendor + " "):
                alias = raw_key[len(vendor):].strip()
                if alias and alias not in vocabulary and alias not in AMBIGUOUS_BARE_WORDS:
                    vocabulary.add(alias)
                    display_names[alias] = alias.title()
                break

    return vocabulary, display_names


_SKILL_VOCABULARY, _SKILL_DISPLAY_NAMES = _load_skill_vocabulary()


def scan_for_known_skills(text, max_phrase_length=4):
    """Scans resume text for known O*NET skills using greedy longest-match."""
    if not _SKILL_VOCABULARY:
        return []

    # Tokenize into words, keeping things like "c++", "c#", "node.js"
    # intact. The dot is only included between two word characters
    # (so "node.js" stays one token) — a dot NOT followed by a word
    # character (e.g. a sentence-ending period after "Access.") is
    # excluded, otherwise "Access." would tokenize as "access." and
    # never match the vocabulary's "access" entry.
    tokens = re.findall(r"[a-zA-Z][\w+#]*(?:\.[a-zA-Z0-9]+)*", text.lower())

    found = []
    seen = set()
    i = 0
    while i < len(tokens):
        matched_length = 0
        # Try longest phrase first (greedy longest-match)
        for length in range(min(max_phrase_length, len(tokens) - i), 0, -1):
            phrase = " ".join(tokens[i:i + length])
            if phrase in _SKILL_VOCABULARY:
                matched_length = length
                if phrase not in seen:
                    seen.add(phrase)
                    found.append(_SKILL_DISPLAY_NAMES.get(phrase, phrase.title()))
                break
        i += matched_length if matched_length else 1

    return found


def analyze_parsed_resume(parsed, filepath="resume"):
    """Runs diagnostic checks on a parsed resume dict."""
    # Reuse already-extracted sections (including OCR text on scanned PDFs) when available,
    # avoiding a redundant second file read and ensuring scanned PDFs still get skill discovery.
    raw_sections = parsed.get("raw_sections") or {}
    if raw_sections:
        body_text = "\n".join(content for name, content in raw_sections.items() if name != "header" and content)
        cleaned_full_text = "\n".join(content for content in raw_sections.values() if content)
    else:
        raw_text = extract_text(filepath) if filepath and os.path.exists(filepath) else ""
        cleaned_full_text = clean_text(raw_text) if raw_text else ""
        body_text = ""
        if cleaned_full_text:
            sections = split_into_sections(cleaned_full_text)
            body_text = "\n".join(content for name, content in sections.items() if name != "header" and content)

    issues = []
    suggestions = []

    # --- Contact info ---
    if not parsed.get("name"):
        issues.append("No name detected.")
        suggestions.append("Put your full name on its own line at the very top of the resume.")
    if not parsed.get("email"):
        issues.append("No email address detected.")
        suggestions.append("Add a clear email address near the top of the resume.")
    if not parsed.get("phone"):
        issues.append("No phone number detected.")

    # --- Skills section ---
    explicit_skills = parsed.get("explicit_skills") or []
    suggested_skills = []
    if not explicit_skills:
        issues.append(
            "No dedicated Skills section detected. Without one, the matching "
            "engine has to guess at skills from body text, which is far less "
            "reliable — this is the single biggest fix available here."
        )
        if body_text:
            suggested_skills = scan_for_known_skills(body_text)
        if suggested_skills:
            suggestions.append(
                "Add a \"Skills\" section listing these terms found elsewhere "
                "in your resume: " + ", ".join(suggested_skills)
            )
        else:
            suggestions.append(
                "Add a dedicated \"Skills\" section listing your key skills "
                "explicitly (no matching real-world skills were found "
                "scanning the rest of the resume automatically)."
            )
    elif len(explicit_skills) < 3:
        issues.append(f"Skills section is thin (only {len(explicit_skills)} listed).")
        suggestions.append("Consider listing more specific skills, tools, or technologies.")

    # --- Experience section ---
    if not parsed.get("experience"):
        issues.append("No Experience/Work History section detected.")
        suggestions.append(
            "Add an \"Experience\" or \"Work History\" section header so "
            "this content is recognized as your work background."
        )

    # --- Overall length sanity check ---
    if cleaned_full_text:
        word_count = len(cleaned_full_text.split())
        if word_count < 100:
            issues.append(f"Resume text is very short ({word_count} words) — may be a parsing issue or a very sparse resume.")

    return issues, suggestions, suggested_skills


def build_checklist(parsed):
    """
    Per-field status for the editable resume check in the web UI.

    Each item: {field, label, status ("ok" | "warn" | "missing"), message}.
    Mirrors the rules in analyze_parsed_resume() so the checklist and the
    issue list never disagree.
    """
    explicit_skills = parsed.get("explicit_skills") or []
    n_skills = len(explicit_skills)

    def item(field, label, status, message):
        return {"field": field, "label": label, "status": status, "message": message}

    checklist = [
        item("name", "Name", "ok" if parsed.get("name") else "missing",
             "Detected." if parsed.get("name") else "No name detected — add it so your profile is complete."),
        item("email", "Email", "ok" if parsed.get("email") else "missing",
             "Detected." if parsed.get("email") else "No email detected — employers need a way to reach you."),
        item("phone", "Phone", "ok" if parsed.get("phone") else "missing",
             "Detected." if parsed.get("phone") else "No phone number detected."),
    ]
    if n_skills == 0:
        checklist.append(item("skills", "Skills", "missing",
                              "No Skills section detected — skills drive most of the match score."))
    elif n_skills < 3:
        checklist.append(item("skills", "Skills", "warn",
                              f"Only {n_skills} skill{'s' if n_skills != 1 else ''} listed — add a few more."))
    else:
        checklist.append(item("skills", "Skills", "ok", f"{n_skills} skills listed."))
    checklist.append(item("experience", "Experience", "ok" if parsed.get("experience") else "missing",
                          "Detected." if parsed.get("experience")
                          else "No Experience section detected — add a short summary of your work."))
    checklist.append(item("education", "Education", "ok" if parsed.get("education") else "missing",
                          "Detected." if parsed.get("education") else "No Education section detected."))
    return checklist

def print_report(filepath, issues, suggestions, suggested_skills):
    """Prints the full diagnostic report."""
    print(f"=== Resume Health Check: {filepath} ===\n")
    if not issues:
        print("No structural issues detected — resume is well-formed for matching.\n")
    else:
        print(f"{len(issues)} issue(s) found:\n")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print()
        print("Suggestions:")
        for s in suggestions:
            print(f"  - {s}")
        print()

    if suggested_skills:
        print("--- Suggested Skills section (copy-paste ready) ---")
        print("Skills: " + ", ".join(suggested_skills))
        print()


def diagnose_resume(filepath):
    """CLI entry point. Parses, diagnoses, and prints report."""
    parsed = parse_resume(filepath)
    issues, suggestions, suggested_skills = analyze_parsed_resume(parsed, filepath)
    print_report(filepath, issues, suggestions, suggested_skills)
    return parsed, suggested_skills


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python resume_improver.py <path_to_resume.pdf_or_docx>")
        sys.exit(1)

    diagnose_resume(sys.argv[1])
