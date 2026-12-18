"""Grounded solution synthesis with strict separation of safe vs developer-only content."""

from __future__ import annotations

from typing import Any

from .classifier import ClassificationResult
from .retriever import RetrievalHit
from .safety import is_safe_public_text, scrub_technical_leaks

MIN_CITATION_RELEVANCE = 0.28


def _format_module_name(module: str) -> str:
    return module.replace("_", " ") if module and module != "other" else "system"


def build_citations_and_similar(
    hits: list[RetrievalHit],
    valid_ids: set[str],
    solvable_by_ai: bool,
    max_citations: int = 3,
    requires_technical_team: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep only verified KB citations above the relevance floor. Scrub dev-fix details from quotes."""
    if not solvable_by_ai:
        # Still allow referencing a closely matching out-of-scope past ticket if strongly relevant.
        threshold = 0.40
    else:
        threshold = MIN_CITATION_RELEVANCE

    citations: list[dict[str, Any]] = []
    similar_ids: list[str] = []

    for h in hits:
        if h.citation_id not in valid_ids:
            continue
        if h.score < threshold:
            continue

        if h.source_type == "ticket":
            if h.citation_id not in similar_ids:
                similar_ids.append(h.citation_id)
            raw_quote = h.doc.get("root_cause") or h.doc.get("subject") or ""
        else:
            raw_quote = h.doc.get("text") or ""

        # Never leak technical fix tokens into citation quotes (citations can be viewed by support/functional!).
        quote = scrub_technical_leaks(raw_quote).strip()
        if not is_safe_public_text(quote):
            quote = None
        elif quote:
            quote = quote[:480]
        else:
            quote = None

        citations.append(
            {
                "source_type": h.source_type,
                "id": h.citation_id,
                "relevance": round(max(0.0, min(1.0, float(h.score))), 4),
                "quote": quote,
            }
        )
        if len(citations) >= max_citations:
            break

    return citations, similar_ids[:5]


def _pick_best_source(hits: list[RetrievalHit], prefer_developer: bool | None = None) -> RetrievalHit | None:
    relevant = [h for h in hits if h.score >= MIN_CITATION_RELEVANCE]
    if not relevant:
        return None
    if prefer_developer is True:
        dev_hits = [h for h in relevant if h.source_type == "ticket" and h.doc.get("resolved_by_role") == "developer"]
        if dev_hits:
            return dev_hits[0]
    elif prefer_developer is False:
        nondev_hits = [
            h
            for h in relevant
            if h.source_type == "module_note" or h.doc.get("resolved_by_role") != "developer"
        ]
        if nondev_hits:
            return nondev_hits[0]
    return relevant[0]


def synthesize_solutions(
    cls: ClassificationResult,
    hits: list[RetrievalHit],
    error_codes: list[str],
) -> tuple[str, dict[str, Any] | None, dict[str, Any] | None]:
    """Produce (visibility, solution, technical_solution) with strict privacy guarantees."""
    # Case 1: Not a standard support ticket -> route manually.
    if not cls.solvable_by_ai:
        return "manual", None, None

    mod_label = _format_module_name(cls.module)

    # Case 2: Requires a developer -> technical_restricted.
    # Public `solution` MUST be a neutral non-technical escalation message only!
    if cls.requires_technical_team:
        best_dev = _pick_best_source(hits, prefer_developer=True)
        code_note = f" ({', '.join(error_codes)})" if error_codes else ""

        public_summary = (
            f"This {mod_label} issue{code_note} appears to require technical investigation "
            f"and has been escalated to the technical team."
        )
        public_steps = [
            "Avoid repeated retries or manual workarounds that could duplicate records until the technical team confirms resolution.",
            "Share the affected document ID, timestamp, and any error log with support if not already attached.",
        ]
        if not cls.is_clear and cls.missing_information:
            public_steps.append(f"Provide missing details: {', '.join(cls.missing_information)}.")

        solution = {
            "summary": scrub_technical_leaks(public_summary),
            "steps": [scrub_technical_leaks(s) for s in public_steps],
            "audience": "client",
        }

        if best_dev and best_dev.source_type == "ticket" and best_dev.score >= 0.42:
            root_cause = best_dev.doc.get("root_cause") or "Potential backend, job, or software defect matching a historical incident."
            fix_text = best_dev.doc.get("technical_solution") or best_dev.doc.get("safe_solution") or ""
            fix_steps = list(best_dev.doc.get("resolution_steps") or [])
            if fix_text:
                normalized_existing = {s.lower().strip(" .") for s in fix_steps}
                if fix_text.lower().strip(" .") not in normalized_existing:
                    fix_steps.insert(0, fix_text[0].upper() + fix_text[1:] if len(fix_text) > 1 else fix_text)
            if not fix_steps and fix_text:
                fix_steps = [fix_text]
            components = list(best_dev.doc.get("components") or [])
            if best_dev.doc.get("hotfixes"):
                components.extend(best_dev.doc["hotfixes"])
            if not components:
                components = [f"{mod_label} backend service"]
            tech_solution = {
                "root_cause_hypothesis": f"{root_cause} (reference: {best_dev.citation_id})",
                "fix_steps": fix_steps,
                "affected_components": components,
            }
        else:
            tech_solution = {
                "root_cause_hypothesis": (
                    f"No exact historical developer ticket matched this {mod_label} issue{code_note}; "
                    f"check application logs, background jobs, and recent updates."
                ),
                "fix_steps": [
                    "Inspect service/worker logs around the reported timestamp.",
                    "Check for recent updates, stuck queues, or database locks.",
                    "Validate the fix on one test record before notifying support.",
                ],
                "affected_components": [f"{mod_label} service"],
            }

        return "technical_restricted", solution, tech_solution

    # Case 3: Standard non-technical ticket -> direct.
    best = _pick_best_source(hits, prefer_developer=False)

    # Low-evidence honest refusal: do NOT invent a solution!
    if best is None or best.score < 0.34:
        summary = (
            f"We could not find a reliable matching fix in the knowledge base for this {mod_label} issue. "
            f"A support agent should review it manually."
        )
        steps = []
        if not cls.is_clear and cls.missing_information:
            steps.append(f"Ask the client for missing details: {', '.join(cls.missing_information)}.")
        steps.append("Verify the affected module, record state, and exact error text before making changes.")
        return (
            "direct",
            {
                "summary": scrub_technical_leaks(summary),
                "steps": [scrub_technical_leaks(s) for s in steps],
                "audience": "support",
            },
            None,
        )

    if best.source_type == "module_note":
        note_text = scrub_technical_leaks(best.doc.get("text") or "")
        summary = f"Based on {best.citation_id}: {note_text}"
        steps = []
        if not cls.is_clear and cls.missing_information:
            steps.append(f"First clarify missing details with the client: {', '.join(cls.missing_information)}.")
        steps.append(note_text)
        steps.append("Ask functional support if the issue differs from the standard flow.")
        audience = "support"
    else:
        safe_sol = scrub_technical_leaks(best.doc.get("safe_solution") or best.doc.get("root_cause") or "")
        if not safe_sol or not is_safe_public_text(safe_sol):
            safe_sol = "Review the referenced support ticket with the business user and confirm the settings before updating."
        role = best.doc.get("resolved_by_role", "support")
        audience = "functional" if role == "functional" else "support"

        prefix = ""
        if not cls.is_clear and cls.missing_information:
            prefix = "More information is needed before applying changes. "
        summary = f"{prefix}Similar past case {best.citation_id} suggests: {safe_sol}"

        raw_steps = list(best.doc.get("resolution_steps") or [])
        steps = [scrub_technical_leaks(s) for s in raw_steps if is_safe_public_text(scrub_technical_leaks(s))]
        if not cls.is_clear and cls.missing_information:
            steps.insert(0, f"Confirm missing details: {', '.join(cls.missing_information)}.")
        if not steps:
            steps = [safe_sol]

    # Defense-in-depth scrub on every field exposed in `solution`.
    solution = {
        "summary": scrub_technical_leaks(summary),
        "steps": [scrub_technical_leaks(s) for s in steps],
        "audience": audience,
    }
    return "direct", solution, None
