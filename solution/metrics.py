"""Exact evaluation metrics as specified in validation/VALIDATION.md."""

from __future__ import annotations

from typing import Any


def _compute_f1(y_true_pos: list[bool], y_pred_pos: list[bool]) -> float:
    tp = sum(1 for t, p in zip(y_true_pos, y_pred_pos) if t and p)
    fp = sum(1 for t, p in zip(y_true_pos, y_pred_pos) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true_pos, y_pred_pos) if t and (not p))

    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def compute_metrics(
    gold_items: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    candidate_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    """Compute the 5 required metrics rounded to 4 decimal places."""
    if len(gold_items) != len(predictions):
        raise ValueError(f"Length mismatch: {len(gold_items)} gold items vs {len(predictions)} predictions")
    n = len(gold_items)
    if n == 0:
        raise ValueError("Cannot compute metrics on an empty dataset")

    solv_correct = 0
    clarity_true: list[bool] = []
    clarity_pred: list[bool] = []
    tech_true: list[bool] = []
    tech_pred: list[bool] = []
    cit_denom = 0
    cit_hits = 0
    total_cost = 0.0

    for item, pred in zip(gold_items, predictions):
        gold = item["gold"]

        if bool(pred["solvable_by_ai"]["value"]) == bool(gold["solvable_by_ai"]):
            solv_correct += 1

        # For clarity_f1, positive == UNCLEAR (is_clear == False).
        clarity_true.append(not bool(gold["is_clear"]))
        clarity_pred.append(not bool(pred["clarity"]["is_clear"]))

        # For technical_routing_f1, positive == NEEDS DEVELOPER (requires_technical_team == True).
        tech_true.append(bool(gold["requires_technical_team"]))
        tech_pred.append(bool(pred["requires_technical_team"]))

        gold_sources = set(gold.get("relevant_source_ids") or [])
        if gold_sources:
            cit_denom += 1
            pred_sources = {c["id"] for c in (pred.get("citations") or []) if "id" in c}
            if gold_sources & pred_sources:
                cit_hits += 1

        total_cost += float(pred["telemetry"]["cost_usd"])

    return {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": dataset_name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solv_correct / n, 4),
            "clarity_f1": round(_compute_f1(clarity_true, clarity_pred), 4),
            "technical_routing_f1": round(_compute_f1(tech_true, tech_pred), 4),
            "citation_hit_rate": round((cit_hits / cit_denom) if cit_denom > 0 else 0.0, 4),
            "avg_cost_usd_per_ticket": round(total_cost / n, 4),
        },
    }
