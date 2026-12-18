"""End-to-end ticket analysis pipeline with caching, telemetry, and fail-safe prediction output."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from .classifier import classify_ticket
from .config import Settings, load_settings
from .knowledge_base import infer_module_from_text, load_index
from .llm_client import polish_public_summary
from .retriever import HybridRetriever
from .safety import mask_pii, sanitize_untrusted_text
from .synthesizer import build_citations_and_similar, synthesize_solutions
from .text_utils import extract_error_codes


class TicketAssistant:
    """Analyses ERP support tickets against the indexed knowledge base."""

    def __init__(self, index_data: dict[str, Any], settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.retriever = HybridRetriever(index_data)
        self.valid_ids = self.retriever.valid_citation_ids
        self._cache: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_index_path(cls, index_path=None, settings: Settings | None = None) -> "TicketAssistant":
        cfg = settings or load_settings()
        path = index_path or (cfg.index_dir / "kb_index.json")
        return cls(load_index(path), settings=cfg)

    def _cache_key(self, subject: str, description: str, attachments: str, portal_module: str | None) -> str:
        raw = json.dumps(
            {
                "s": subject.strip().lower(),
                "d": description.strip().lower(),
                "a": attachments.strip().lower(),
                "m": (portal_module or "").strip().lower(),
                "p": self.settings.llm_provider,
                "lm": self.settings.llm_model,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def predict(self, ticket: dict[str, Any]) -> dict[str, Any]:
        """Produce a single schema-valid prediction dict. Never raises or skips a ticket."""
        t0 = time.perf_counter()
        ticket_id = str(ticket.get("ticket_id") or "UNKNOWN")

        try:
            raw_subject = str(ticket.get("subject") or "")
            raw_desc = str(ticket.get("description") or "")
            raw_attach = str(ticket.get("attachments_text") or "")
            portal_module = ticket.get("module")

            # 1. Defense in depth: neutralize prompt injection & role-spoofing BEFORE any processing.
            clean_subject, subj_flags = sanitize_untrusted_text(raw_subject)
            clean_desc, desc_flags = sanitize_untrusted_text(raw_desc)
            clean_attach, attach_flags = sanitize_untrusted_text(raw_attach)
            injection_flags = sorted(set(subj_flags + desc_flags + attach_flags))

            # Optional PII masking copy for telemetry/debug safety.
            full_clean_text = " ".join(part for part in (clean_subject, clean_desc, clean_attach) if part).strip()
            query_for_retrieval = mask_pii(full_clean_text)

            # Check in-memory cache for repeated identical ticket bodies.
            cache_key = self._cache_key(clean_subject, clean_desc, clean_attach, portal_module)
            if self.settings.cache_enabled and cache_key in self._cache:
                cached = json.loads(json.dumps(self._cache[cache_key]))
                cached["ticket_id"] = ticket_id
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                cached["telemetry"]["latency_ms"] = elapsed_ms
                cached["telemetry"]["cost_usd"] = 0.0
                cached.setdefault("debug", {})["cache_hit"] = True
                return cached

            # 2. Extract structured signals (error codes) and initial module hint for graph-boosted retrieval.
            error_codes = extract_error_codes(full_clean_text)
            prelim_mod, _ = infer_module_from_text(full_clean_text, error_codes=error_codes, portal_module=portal_module)

            # 3. Hybrid retrieval (BM25 + char n-gram cosine + error-code knowledge graph + RRF).
            hits = self.retriever.search(
                query_text=query_for_retrieval,
                top_k=5,
                error_codes=error_codes,
                module_hint=prelim_mod,
            )

            # 4. Classify R1 (solvable), R2 (clarity), R4 (dev routing), R6 (module), R7 (confidence).
            combined_desc = f"{clean_desc} {clean_attach}".strip()
            cls = classify_ticket(
                subject=clean_subject,
                description=combined_desc,
                portal_module=portal_module,
                hits=hits,
                error_codes=error_codes,
            )

            # 5. Build grounded citations & solutions with strict separation of dev-only fixes (R3, R5).
            citations, similar_ids = build_citations_and_similar(
                hits=hits,
                valid_ids=self.valid_ids,
                solvable_by_ai=cls.solvable_by_ai,
                max_citations=3,
                requires_technical_team=cls.requires_technical_team,
            )
            visibility, solution, technical_solution = synthesize_solutions(
                cls=cls,
                hits=hits,
                error_codes=error_codes,
            )

            # 6. Optional LLM phrasing for public summary (strictly disabled when LLM_PROVIDER=none).
            in_tokens = 0
            out_tokens = 0
            cost_usd = 0.0
            model_name = "hybrid-local-v1"
            if (
                solution is not None
                and visibility == "direct"
                and self.settings.llm_provider != "none"
                and self.settings.llm_api_key
            ):
                ctx = "\n".join(f"[{c['id']}] {c['quote'] or ''}" for c in citations)
                new_summary, in_tokens, out_tokens, cost_usd, model_name = polish_public_summary(
                    solution["summary"], ctx, self.settings
                )
                solution["summary"] = new_summary

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            prediction: dict[str, Any] = {
                "ticket_id": ticket_id,
                "solvable_by_ai": {
                    "value": bool(cls.solvable_by_ai),
                    "confidence": float(cls.solvable_confidence),
                    "reason": cls.solvable_reason[:400],
                },
                "clarity": {
                    "is_clear": bool(cls.is_clear),
                    "missing_information": list(cls.missing_information),
                    "suggested_rewrite": cls.suggested_rewrite if not cls.is_clear else None,
                },
                "classification": {
                    "module": cls.module,
                },
                "requires_technical_team": bool(cls.requires_technical_team),
                "visibility": visibility,
                "solution": solution,
                "technical_solution": technical_solution,
                "citations": citations,
                "similar_ticket_ids": similar_ids,
                "confidence": float(cls.confidence),
                "telemetry": {
                    "latency_ms": elapsed_ms,
                    "input_tokens": int(in_tokens),
                    "output_tokens": int(out_tokens),
                    "cost_usd": round(float(cost_usd), 6),
                    "model": model_name,
                },
                "debug": {
                    "error_codes": error_codes,
                    "injection_detected": bool(injection_flags),
                    "injection_flags": injection_flags,
                    "cache_hit": False,
                    "top_hits": [
                        {
                            "id": h.citation_id,
                            "doc_id": h.doc["doc_id"],
                            "score": h.score,
                            "bm25": h.bm25_score,
                            "char_cos": h.char_cosine,
                            "exact_code": h.exact_code_match,
                        }
                        for h in hits[:3]
                    ],
                    "signals": cls.signals,
                },
            }

            if self.settings.cache_enabled:
                self._cache[cache_key] = json.loads(json.dumps(prediction))
            return prediction

        except Exception as exc:  # Fail-safe: never drop a ticket line in predict.
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ticket_id": ticket_id,
                "solvable_by_ai": {
                    "value": False,
                    "confidence": 0.0,
                    "reason": f"Processing error; routed for manual review ({type(exc).__name__})."[:400],
                },
                "clarity": {
                    "is_clear": False,
                    "missing_information": ["manual review required due to processing error"],
                    "suggested_rewrite": "Please review the original ticket manually.",
                },
                "classification": {
                    "module": "other",
                },
                "requires_technical_team": False,
                "visibility": "manual",
                "solution": None,
                "technical_solution": None,
                "citations": [],
                "similar_ticket_ids": [],
                "confidence": 0.0,
                "telemetry": {
                    "latency_ms": elapsed_ms,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "model": "hybrid-local-v1",
                },
                "debug": {
                    "error": str(exc)[:200],
                },
            }
