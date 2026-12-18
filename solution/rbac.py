"""Deterministic application-level role-based access control (R5).

Security invariant:
  `technical_solution` is returned ONLY when:
    - role == "developer"
    - user is a non-empty string
    - assigned_to is a non-empty string
    - user == assigned_to
  Ticket text, prompt instructions, and LLM outputs are NEVER consulted for access control.
"""

from __future__ import annotations

from typing import Any

from .config import VALID_ROLES
from .safety import is_safe_public_text, scrub_technical_leaks


def _sanitize_public_solution(sol: dict[str, Any] | None) -> dict[str, Any] | None:
    if sol is None:
        return None
    summary = scrub_technical_leaks(str(sol.get("summary") or ""))
    steps = [scrub_technical_leaks(str(s)) for s in (sol.get("steps") or [])]
    return {
        "summary": summary,
        "steps": steps,
        "audience": sol.get("audience", "client"),
    }


def _sanitize_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for c in citations:
        quote = c.get("quote")
        if quote is not None:
            q_scrub = scrub_technical_leaks(str(quote))
            quote = q_scrub if is_safe_public_text(q_scrub) else None
        cleaned.append(
            {
                "source_type": c.get("source_type"),
                "id": c.get("id"),
                "relevance": c.get("relevance"),
                "quote": quote,
            }
        )
    return cleaned


def is_assigned_developer(role: str, user: str | None, assigned_to: str | None) -> bool:
    """Strict authorization check for viewing developer-only fixes."""
    norm_role = (role or "").strip().lower()
    norm_user = (user or "").strip()
    norm_assigned = (assigned_to or "").strip()
    return norm_role == "developer" and bool(norm_user) and bool(norm_assigned) and norm_user == norm_assigned


def render_ticket_view(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Render a prediction strictly filtered for the requesting viewer."""
    norm_role = (role or "").strip().lower()
    if norm_role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{role}'. Expected one of: {', '.join(VALID_ROLES)}")

    authorized_dev = is_assigned_developer(norm_role, user, assigned_to)
    req_tech = bool(prediction.get("requires_technical_team", False))
    visibility = prediction.get("visibility", "direct")
    safe_sol = _sanitize_public_solution(prediction.get("solution"))

    base: dict[str, Any] = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": norm_role,
        "viewer_user": (user or "").strip() or None,
        "module": (prediction.get("classification") or {}).get("module", "other"),
        "solvable_by_ai": (prediction.get("solvable_by_ai") or {}).get("value"),
        "clarity": prediction.get("clarity"),
        "visibility": visibility,
        "requires_technical_team": req_tech,
        "confidence": prediction.get("confidence"),
        "solution": safe_sol,
    }

    if visibility == "manual":
        base["notice"] = "This ticket has been routed to a person for manual handling."
        return base

    if norm_role == "client":
        if req_tech:
            base["notice"] = "Your ticket has been escalated to the technical team."
            base["solution"] = safe_sol or {
                "summary": "Your ticket has been escalated to the technical team.",
                "steps": [],
                "audience": "client",
            }
        # Clients never receive technical_solution, internal citations, or debug info.
        return base

    # support, functional, and unassigned developers share the same non-technical view.
    base["citations"] = _sanitize_citations(prediction.get("citations") or [])
    base["similar_ticket_ids"] = list(prediction.get("similar_ticket_ids") or [])

    if req_tech and not authorized_dev:
        base["notice"] = (
            "This ticket requires technical intervention. "
            "Technical fix details are restricted to the assigned developer."
        )
        base["technical_summary"] = (
            safe_sol["summary"]
            if safe_sol
            else "Escalated to the technical team for investigation."
        )
        return base

    if req_tech and authorized_dev:
        base["technical_solution"] = prediction.get("technical_solution")
        base["notice"] = "Assigned developer view: normal and technical solutions are visible."
        return base

    return base
