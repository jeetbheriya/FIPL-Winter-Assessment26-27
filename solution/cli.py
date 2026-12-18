"""CLI entrypoint supporting the four required commands: index, predict, evaluate, view."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_PAST_TICKETS, VALID_ROLES, load_settings
from .knowledge_base import build_index
from .metrics import compute_metrics
from .pipeline import TicketAssistant
from .rbac import render_ticket_view


def _cmd_index(args: argparse.Namespace) -> int:
    settings = load_settings()
    tickets_path = Path(args.tickets)
    out_path = settings.index_dir / "kb_index.json"
    idx = build_index(tickets_path=tickets_path, modules_dir=settings.modules_dir, out_path=out_path)
    stats = idx["stats"]
    print(
        f"Indexed {stats['n_tickets']} past tickets and {stats['n_module_chunks']} module-note chunks "
        f"({stats['n_docs']} docs total) -> {out_path}"
    )
    return 0


def _ensure_index(settings) -> Path:
    index_path = settings.index_dir / "kb_index.json"
    if not index_path.exists():
        build_index(tickets_path=DEFAULT_PAST_TICKETS, modules_dir=settings.modules_dir, out_path=index_path)
    return index_path


def _cmd_predict(args: argparse.Namespace) -> int:
    settings = load_settings()
    index_path = _ensure_index(settings)
    assistant = TicketAssistant.from_index_path(index_path=index_path, settings=settings)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            ticket = json.loads(line)
            pred = assistant.predict(ticket)
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            count += 1
    print(f"Wrote {count} predictions -> {out_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    settings = load_settings()
    index_path = _ensure_index(settings)
    assistant = TicketAssistant.from_index_path(index_path=index_path, settings=settings)

    gold_path = Path(args.gold)
    out_path = Path(args.out)
    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))

    predictions = [assistant.predict(item["input"]) for item in gold_items]
    candidate_name = args.candidate_name or settings.candidate_name
    metrics_doc = compute_metrics(
        gold_items=gold_items,
        predictions=predictions,
        candidate_name=candidate_name,
        dataset_name=gold_path.name,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Optional latency summary to stderr/stdout for developer transparency.
    latencies = sorted(p["telemetry"]["latency_ms"] for p in predictions)
    p95_ms = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    print(
        f"Evaluated {metrics_doc['n_tickets']} tickets -> {out_path} "
        f"(metrics={metrics_doc['metrics']}, p95_latency_ms={p95_ms:.2f})"
    )
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    pred_path = Path(args.predictions)
    target_id = args.ticket_id
    found = None
    with pred_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == target_id:
                found = obj
                break
    if found is None:
        print(f"Ticket '{target_id}' not found in {pred_path}", file=sys.stderr)
        return 1

    rendered = render_ticket_view(
        prediction=found,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )
    print(json.dumps(rendered, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m solution", description="AI Support Ticket Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build or rebuild the knowledge-base search index")
    p_idx.add_argument("--tickets", required=True, help="Path to past_tickets.json")
    p_idx.set_defaults(func=_cmd_index)

    p_pred = sub.add_parser("predict", help="Run predictions on a JSONL file of tickets")
    p_pred.add_argument("--input", required=True, help="Input JSONL file")
    p_pred.add_argument("--output", required=True, help="Output JSONL file")
    p_pred.set_defaults(func=_cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Compute the 5 metrics on a gold JSON file")
    p_eval.add_argument("--gold", required=True, help="Path to gold tickets JSON file (e.g. practice_tickets.json)")
    p_eval.add_argument("--out", required=True, help="Output metrics JSON path")
    p_eval.add_argument("--candidate-name", default=None, help="Optional candidate name override")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_view = sub.add_parser("view", help="View one ticket prediction filtered by viewer role")
    p_view.add_argument("--predictions", required=True, help="Predictions JSONL file")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to display")
    p_view.add_argument("--role", required=True, choices=VALID_ROLES, help="Viewer role")
    p_view.add_argument("--user", default=None, help="Viewer user ID (used for developer access check)")
    p_view.add_argument("--assigned-to", default=None, help="Assigned developer user ID")
    p_view.set_defaults(func=_cmd_view)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
