"""Knowledge base ingestion, module-note chunking, lightweight knowledge graph, and index persistence."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .config import DEFAULT_INDEX_FILE, DEFAULT_MODULES_DIR, VALID_MODULES
from .safety import split_safe_and_technical_solution
from .text_utils import (
    char_ngram_tf,
    error_code_module_hint,
    extract_components,
    extract_error_codes,
    extract_hotfixes,
    tokenize,
)

# Domain vocabulary derived from the ERP modules (used for noisy portal-module correction and R6).
MODULE_KEYWORDS: dict[str, dict[str, float]] = {
    "finance": {
        "finance": 2.5, "bill": 1.2, "bills": 1.2, "account": 1.5, "accountant": 2.0,
        "accounting": 2.5, "month": 1.0, "closed": 1.2, "controller": 2.2, "bank": 2.0,
        "cash": 2.2, "cashbook": 2.5, "petty": 2.5, "voucher": 2.5, "vouchers": 2.5,
        "cashier": 2.5, "receipt": 0.9, "payment": 1.6, "payments": 1.6, "paid": 1.0,
        "trial": 2.5, "balance": 1.4, "balances": 1.4, "expense": 2.5, "claim": 2.0,
        "reconcile": 2.2, "matching": 1.0, "foreign": 1.8, "currency": 2.0, "rounding": 1.8,
        "statement": 1.8, "booking": 2.0, "value-date": 1.5, "ledger": 2.5, "fiscal": 2.2,
        "year-end": 2.2, "audit": 1.4, "auditor": 1.4, "tax": 1.8, "gst": 2.0,
        "semicolon": 1.2, "csv": 0.8, "export": 0.5, "report": 0.4, "refund": 1.2,
        "draft": 0.4, "reopen": 1.8, "unpaid": 1.5, "post": 0.7, "posted": 0.7,
        "fin-ap": 3.0, "fin-ar": 3.0, "fin-bank": 3.0, "fin-date": 3.0, "fin-print": 3.0,
    },
    "inventory": {
        "inventory": 2.8, "stock": 2.4, "stores": 2.2, "store": 1.8, "storekeeper": 2.5,
        "warehouse": 2.2, "shelf": 2.5, "label": 1.8, "labels": 1.8, "pallet": 2.2,
        "batch": 2.2, "serial": 2.5, "serials": 2.5, "count": 1.6, "counts": 1.6,
        "carton": 2.2, "cartons": 2.2, "crate": 2.5, "crates": 2.5, "pick": 1.8,
        "picking": 1.8, "transfer": 2.0, "reservation": 2.2, "reservations": 2.2,
        "reserved": 2.0, "use-by": 2.5, "expiry": 2.5, "expired": 2.2, "disposal": 2.2,
        "quality": 2.0, "inspection": 2.0, "tool": 2.2, "tools": 2.2, "loan": 2.2,
        "lending": 2.2, "cupboard": 2.0, "borrower": 2.0, "negative": 1.6, "issue": 0.6,
        "goods": 1.0, "pieces": 1.5, "valuation": 2.5, "inv-val": 3.0, "inv-count": 3.0,
        "inv-ser": 3.0, "inv-lbl": 3.0,
    },
    "sales": {
        "sales": 2.8, "customer": 1.8, "customers": 1.8, "credit": 1.8, "limit": 1.5,
        "delivery": 1.8, "deliver": 1.5, "shipping": 1.8, "van": 1.8, "quote": 1.6,
        "quotes": 1.6, "salesperson": 2.5, "discount": 2.5, "price": 1.6, "prices": 1.6,
        "pricing": 1.4, "rate": 1.4, "packing": 2.2, "call-back": 2.5, "callback": 2.5,
        "government": 2.2, "einv": 2.8, "einvoice": 2.8, "e-invoice": 2.8, "invoice": 1.3,
        "return": 1.4, "returns": 1.4, "destination": 1.5, "language": 1.6,
        "order": 1.0, "orders": 1.0, "webshop": 2.0, "sal-": 3.0, "sal-einv": 3.0,
        "sal-ret": 3.0, "sal-save": 3.0,
    },
    "procurement": {
        "procurement": 2.8, "buying": 2.5, "buyer": 2.5, "buyers": 2.5, "purchase": 2.4,
        "purchasing": 2.5, "supplier": 2.4, "suppliers": 2.4, "vendor": 2.4, "vendors": 2.4,
        "requisition": 2.6, "rfq": 2.6, "catalogue": 2.4, "catalog": 2.4, "sample": 1.8,
        "approver": 1.8, "approval": 1.6, "grn": 2.5, "goods": 0.9, "receipt": 1.0,
        "reminder": 1.6, "reminders": 1.6, "pack": 1.2, "comparison": 1.6, "po": 2.0,
        "prc-gr": 3.0, "prc-cat": 3.0, "prc-pdf": 3.0,
    },
    "hr_payroll": {
        "hr": 2.8, "payroll": 2.8, "payslip": 2.8, "payslips": 2.8, "slip": 1.8,
        "slips": 1.8, "salary": 2.8, "wages": 2.8, "pay": 1.5, "employee": 2.4,
        "employees": 2.4, "staff": 1.5, "joiner": 2.5, "joining": 2.5, "joined": 2.2,
        "leave": 2.2, "attendance": 2.6, "clock": 2.0, "shift": 1.6, "department": 2.0,
        "directory": 2.0, "emergency": 2.6, "contact": 1.0, "badge": 2.6, "contract": 2.2,
        "contracts": 2.2, "branding": 1.8, "logo": 1.8, "cut-off": 2.0, "cutoff": 2.0,
        "bank-file": 2.2, "first-month": 2.2, "legal": 1.5, "hr-att": 3.0,
    },
    "other": {
        "vpn": 2.8, "scanner": 2.8, "keyboard": 2.6, "hardware": 2.5, "network": 2.0,
        "laptop": 2.5, "browser": 1.2, "licence": 2.6, "license": 2.6, "renewal": 2.5,
        "migration": 2.6, "timezone": 2.5, "utc": 2.5, "attachment": 2.0, "portal": 1.8,
        "startup": 2.0, "default-company": 2.2, "sys-exp": 3.0, "dashboard": 1.5,
        "training": 1.8, "auditor": 1.2,
    },
}


def module_note_id(module_stem: str) -> str:
    """Convert filename stem like 'hr_payroll' -> 'MOD-HR_PAYROLL'."""
    return f"MOD-{module_stem.upper()}"


def infer_module_from_text(
    text: str,
    error_codes: list[str] | None = None,
    portal_module: str | None = None,
) -> tuple[str, dict[str, float]]:
    """Infer ERP module from text content and error codes, treating portal_module as a weak tie-breaker."""
    scores: dict[str, float] = {m: 0.0 for m in VALID_MODULES}
    codes = error_codes if error_codes is not None else extract_error_codes(text)

    hint = error_code_module_hint(codes)
    if hint and hint in scores:
        scores[hint] += 6.0

    lowered = (text or "").lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", lowered)
    tok_counts = Counter(raw_tokens)

    # Multi-word phrase bonuses.
    phrase_bonuses = [
        ("petty cash", "finance", 3.5),
        ("cash book", "finance", 3.5),
        ("trial balance", "finance", 3.5),
        ("expense claim", "finance", 3.0),
        ("month close", "finance", 3.0),
        ("bank file", "hr_payroll", 3.0),
        ("bank matching", "finance", 3.0),
        ("bank upload", "finance", 3.0),
        ("supplier bill", "finance", 2.8),
        ("stock value", "inventory", 3.2),
        ("goods receipt", "procurement", 2.5),
        ("goods issue", "inventory", 2.5),
        ("tool loan", "inventory", 3.5),
        ("shelf label", "inventory", 3.5),
        ("use-by date", "inventory", 3.0),
        ("quality hold", "inventory", 3.0),
        ("count sheet", "inventory", 3.0),
        ("stock reservation", "inventory", 3.0),
        ("price list", "sales", 3.0),
        ("credit limit", "sales", 3.0),
        ("credit controller", "sales", 2.5),
        ("delivery note", "sales", 3.0),
        ("warehouse message", "sales", 2.8),
        ("customer message", "sales", 2.8),
        ("packing message", "sales", 2.8),
        ("government invoice", "sales", 3.0),
        ("quote request", "procurement", 3.5),
        ("quote comparison", "procurement", 3.2),
        ("purchase order", "procurement", 3.5),
        ("order email", "procurement", 2.6),
        ("supplier catalogue", "procurement", 3.0),
        ("supplier catalog", "procurement", 3.0),
        ("supplier address", "procurement", 2.6),
        ("approval history", "procurement", 2.5),
        ("emergency contact", "hr_payroll", 3.5),
        ("staff badge", "hr_payroll", 3.5),
        ("pay plan", "hr_payroll", 3.5),
        ("joining date", "hr_payroll", 3.0),
        ("payslip", "hr_payroll", 3.5),
        ("time zone", "other", 3.0),
        ("default company", "other", 3.0),
        ("office vpn", "other", 3.2),
        ("audit history", "other", 2.0),
        ("timed export", "other", 2.8),
        ("old data", "other", 2.5),
        ("new dashboard", "other", 2.2),
        ("renewal", "other", 2.5),
        ("licence", "other", 2.5),
        ("license", "other", 2.5),
    ]
    for phrase, mod, weight in phrase_bonuses:
        if phrase in lowered:
            scores[mod] += weight

    for mod, kw_map in MODULE_KEYWORDS.items():
        for kw, weight in kw_map.items():
            if kw.endswith("-"):
                if any(c.lower().startswith(kw) for c in codes):
                    scores[mod] += weight
            elif kw in tok_counts:
                # Cap repeat weight so one repeated word can't drown out everything.
                scores[mod] += weight * min(tok_counts[kw], 2)

    # Weak tie-breaker only if portal module is valid and text signal is weak.
    pm = (portal_module or "").strip().lower()
    if pm in VALID_MODULES:
        best_non_portal = max(scores.values())
        if best_non_portal < 2.0:
            scores[pm] += 1.2
        else:
            scores[pm] += 0.25

    best_mod = max(VALID_MODULES, key=lambda m: (scores[m], -VALID_MODULES.index(m)))
    if scores[best_mod] <= 0.0:
        best_mod = pm if pm in VALID_MODULES else "other"
    return best_mod, scores


def chunk_module_note(module_stem: str, text: str) -> list[dict[str, Any]]:
    """Split an informal module note file into an overview chunk + one chunk per bullet/FAQ item."""
    mod_id = module_note_id(module_stem)
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").splitlines() if ln.strip()]
    overview_lines: list[str] = []
    chunks: list[dict[str, Any]] = []
    bullet_idx = 0

    for line in lines:
        if line.startswith("- "):
            bullet_idx += 1
            content = line[2:].strip()
            chunks.append(
                {
                    "doc_id": f"{mod_id}#b{bullet_idx}",
                    "citation_id": mod_id,
                    "source_type": "module_note",
                    "module": module_stem,
                    "title": content.split(":", 1)[0].strip() if ":" in content else f"{module_stem} note {bullet_idx}",
                    "text": content,
                    "is_bullet": True,
                }
            )
        else:
            # Skip section header lines like "Common calls:"
            if re.match(r"^(problems we keep seeing|common calls|usual small fixes)\s*:?\s*$", line, re.I):
                continue
            overview_lines.append(line)

    if overview_lines:
        chunks.insert(
            0,
            {
                "doc_id": f"{mod_id}#overview",
                "citation_id": mod_id,
                "source_type": "module_note",
                "module": module_stem,
                "title": f"{module_stem} module overview",
                "text": " ".join(overview_lines),
                "is_bullet": False,
            },
        )
    return chunks


def _compute_tfidf_norm(tf: Counter[str], idf: dict[str, float]) -> tuple[dict[str, float], float]:
    vec: dict[str, float] = {}
    sq_sum = 0.0
    for term, count in tf.items():
        w = idf.get(term)
        if not w:
            continue
        val = (1.0 + math.log(count)) * w
        vec[term] = val
        sq_sum += val * val
    return vec, math.sqrt(sq_sum)


def build_index(
    tickets_path: Path,
    modules_dir: Path = DEFAULT_MODULES_DIR,
    out_path: Path = DEFAULT_INDEX_FILE,
) -> dict[str, Any]:
    """Build a deterministic hybrid search index + lightweight knowledge graph from past tickets & module notes."""
    raw_tickets = json.loads(tickets_path.read_text(encoding="utf-8"))
    if not isinstance(raw_tickets, list):
        raise ValueError(f"Expected a JSON list in {tickets_path}")

    documents: list[dict[str, Any]] = []
    valid_citation_ids: set[str] = set()

    # Graph adjacency: node -> sorted list of {target, rel}
    graph_edges: dict[str, list[dict[str, str]]] = defaultdict(list)

    def add_edge(src: str, dst: str, rel: str) -> None:
        edge = {"target": dst, "rel": rel}
        if edge not in graph_edges[src]:
            graph_edges[src].append(edge)

    # 1. Index past tickets (sorted by ticket_id for byte-for-byte repeatability).
    for t in sorted(raw_tickets, key=lambda x: x["ticket_id"]):
        tid = t["ticket_id"]
        valid_citation_ids.add(tid)
        subject = t.get("subject") or ""
        desc = t.get("description") or ""
        attach = t.get("attachments_text") or ""
        root_cause = t.get("root_cause") or ""
        raw_sol = t.get("solution") or ""
        steps = list(t.get("resolution_steps") or [])
        role = (t.get("resolved_by_role") or "support").strip().lower()

        error_codes = sorted(set((t.get("error_codes") or []) + extract_error_codes(f"{subject} {desc} {attach}")))
        config_keys = sorted(set(t.get("config_keys") or []))
        components = sorted(set(extract_components(f"{raw_sol} {' '.join(steps)}")))
        hotfixes = sorted(set(extract_hotfixes(f"{raw_sol} {' '.join(steps)}")))

        safe_sol, tech_sol = split_safe_and_technical_solution(raw_sol, steps)
        # If ticket was resolved by a developer and tech_sol came back empty, treat raw_sol as technical.
        if role == "developer" and not tech_sol:
            tech_sol = raw_sol
            safe_sol = "This issue requires technical team intervention."

        # Infer reliable module from all KB fields (never trust noisy portal module blindly).
        full_text = f"{subject}. {desc} {attach} {root_cause} {safe_sol} {' '.join(steps)}"
        inferred_mod, _ = infer_module_from_text(full_text, error_codes=error_codes, portal_module=t.get("module"))

        search_text = f"{subject} {subject} {desc} {attach} {root_cause} {safe_sol} {' '.join(error_codes)}"
        tokens = tokenize(search_text)

        doc = {
            "doc_id": tid,
            "citation_id": tid,
            "source_type": "ticket",
            "module": inferred_mod,
            "portal_module": t.get("module"),
            "priority": t.get("priority"),
            "subject": subject,
            "description": desc,
            "root_cause": root_cause,
            "safe_solution": safe_sol,
            "technical_solution": tech_sol,
            "resolution_steps": steps,
            "resolved_by_role": role,
            "error_codes": error_codes,
            "config_keys": config_keys,
            "components": components,
            "hotfixes": hotfixes,
            "is_vague_history": raw_sol.lower().startswith("after asking,"),
            "search_text": search_text,
            "tokens": tokens,
            "token_count": len(tokens),
        }
        documents.append(doc)

        # Build knowledge graph edges.
        t_node = f"ticket:{tid}"
        m_node = f"module:{inferred_mod}"
        add_edge(t_node, m_node, "BELONGS_TO_MODULE")
        add_edge(m_node, t_node, "CONTAINS_TICKET")
        for code in error_codes:
            c_node = f"error_code:{code}"
            add_edge(t_node, c_node, "HAS_ERROR_CODE")
            add_edge(c_node, t_node, "SEEN_IN_TICKET")
        for key in config_keys:
            k_node = f"config_key:{key}"
            add_edge(t_node, k_node, "USES_CONFIG_KEY")
            add_edge(k_node, t_node, "USED_BY_TICKET")
        for comp in components:
            cp_node = f"component:{comp}"
            add_edge(t_node, cp_node, "AFFECTS_COMPONENT")
            add_edge(cp_node, t_node, "AFFECTED_IN_TICKET")

    # 2. Index module notes chunked by overview + bullet items.
    if modules_dir.exists():
        for note_path in sorted(modules_dir.glob("*.txt")):
            stem = note_path.stem.lower()
            raw_text = note_path.read_text(encoding="utf-8")
            mod_id = module_note_id(stem)
            valid_citation_ids.add(mod_id)

            mn_node = f"module_note:{mod_id}"
            m_node = f"module:{stem}"
            add_edge(mn_node, m_node, "DESCRIBES_MODULE")
            add_edge(m_node, mn_node, "DOCUMENTED_BY")

            for chunk in chunk_module_note(stem, raw_text):
                # Repeat title slightly to boost issue-header matching.
                search_text = f"{chunk['title']} {chunk['title']} {chunk['text']}"
                tokens = tokenize(search_text)
                doc = {
                    "doc_id": chunk["doc_id"],
                    "citation_id": chunk["citation_id"],
                    "source_type": "module_note",
                    "module": stem,
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "is_bullet": chunk["is_bullet"],
                    "error_codes": extract_error_codes(chunk["text"]),
                    "search_text": search_text,
                    "tokens": tokens,
                    "token_count": len(tokens),
                }
                documents.append(doc)

    # 3. Compute BM25 statistics (df, avgdl) and character n-gram TF-IDF IDF.
    n_docs = len(documents)
    avgdl = sum(d["token_count"] for d in documents) / max(n_docs, 1)

    bm25_df: Counter[str] = Counter()
    char_df: Counter[str] = Counter()
    doc_char_tfs: list[Counter[str]] = []

    for d in documents:
        for tok in set(d["tokens"]):
            bm25_df[tok] += 1
        ctf = char_ngram_tf(d["search_text"], n_min=3, n_max=4)
        doc_char_tfs.append(ctf)
        for gram in ctf:
            char_df[gram] += 1

    # Keep n-grams that appear in >= 1 doc and drop ultra-common (> 90%) noise for compact index.
    max_df = max(int(n_docs * 0.90), 2)
    char_idf: dict[str, float] = {
        gram: round(math.log((n_docs + 1) / (df + 1)) + 1.0, 6)
        for gram, df in sorted(char_df.items())
        if df <= max_df
    }

    for d, ctf in zip(documents, doc_char_tfs):
        # Compact sparse representation: save rounded tf for terms present in char_idf.
        d["char_tf"] = {g: c for g, c in sorted(ctf.items()) if g in char_idf}
        # Precompute vector norm so query scoring is fast.
        _, norm = _compute_tfidf_norm(Counter(d["char_tf"]), char_idf)
        d["char_norm"] = round(norm, 6)
        # Compact word tf for BM25.
        d["word_tf"] = dict(sorted(Counter(d["tokens"]).items()))
        # Drop raw tokens array to shrink index file.
        del d["tokens"]

    # Sort graph adjacency lists for deterministic output.
    sorted_graph = {
        node: sorted(edges, key=lambda e: (e["rel"], e["target"]))
        for node, edges in sorted(graph_edges.items())
    }

    index_data: dict[str, Any] = {
        "schema_version": "1.0",
        "stats": {
            "n_docs": n_docs,
            "n_tickets": sum(1 for d in documents if d["source_type"] == "ticket"),
            "n_module_chunks": sum(1 for d in documents if d["source_type"] == "module_note"),
            "avgdl": round(avgdl, 6),
        },
        "valid_citation_ids": sorted(valid_citation_ids),
        "bm25_df": dict(sorted(bm25_df.items())),
        "char_idf": char_idf,
        "graph": sorted_graph,
        "documents": documents,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(index_data, indent=2, sort_keys=False, ensure_ascii=False) + "\n", encoding="utf-8")
    return index_data


def load_index(index_path: Path = DEFAULT_INDEX_FILE) -> dict[str, Any]:
    if not index_path.exists():
        raise FileNotFoundError(
            f"Search index not found at {index_path}. Run: python -m solution index --tickets data/tickets/past_tickets.json"
        )
    return json.loads(index_path.read_text(encoding="utf-8"))
