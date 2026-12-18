"""Hybrid retriever: BM25 + character n-gram TF-IDF cosine + exact error-code/graph expansion + RRF."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .text_utils import char_ngram_tf, extract_error_codes, tokenize


@dataclass(frozen=True)
class RetrievalHit:
    doc: dict[str, Any]
    citation_id: str
    source_type: str
    score: float          # Normalized relevance in [0, 1]
    bm25_score: float
    char_cosine: float
    exact_code_match: bool
    graph_boost: float
    rrf_score: float


class HybridRetriever:
    """Combines lexical BM25, char n-gram cosine similarity, and KB knowledge-graph expansion."""

    def __init__(self, index_data: dict[str, Any], k1: float = 1.5, b: float = 0.75) -> None:
        self.index_data = index_data
        self.documents: list[dict[str, Any]] = index_data["documents"]
        self.docs_by_id: dict[str, dict[str, Any]] = {d["doc_id"]: d for d in self.documents}
        self.valid_citation_ids: set[str] = set(index_data["valid_citation_ids"])
        self.graph: dict[str, list[dict[str, str]]] = index_data.get("graph", {})

        self.n_docs: int = max(index_data["stats"]["n_docs"], 1)
        self.avgdl: float = max(float(index_data["stats"]["avgdl"]), 1.0)
        self.bm25_df: dict[str, int] = index_data["bm25_df"]
        self.char_idf: dict[str, float] = index_data["char_idf"]
        self.k1 = k1
        self.b = b

        # Precompute BM25 IDF for speed.
        self.bm25_idf: dict[str, float] = {
            tok: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for tok, df in self.bm25_df.items()
        }

    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        q_counts = Counter(query_tokens)
        scores: list[float] = []
        for doc in self.documents:
            dl = max(doc["token_count"], 1)
            word_tf = doc["word_tf"]
            score = 0.0
            for tok, _ in q_counts.items():
                tf = word_tf.get(tok, 0)
                if tf == 0:
                    continue
                idf = self.bm25_idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def _char_cosine_scores(self, query_text: str) -> list[float]:
        q_tf = char_ngram_tf(query_text, n_min=3, n_max=4)
        q_vec: dict[str, float] = {}
        q_sq = 0.0
        for gram, cnt in q_tf.items():
            idf = self.char_idf.get(gram)
            if not idf:
                continue
            w = (1.0 + math.log(cnt)) * idf
            q_vec[gram] = w
            q_sq += w * w
        q_norm = math.sqrt(q_sq)
        if q_norm == 0.0:
            return [0.0] * len(self.documents)

        scores: list[float] = []
        for doc in self.documents:
            d_norm = float(doc.get("char_norm", 0.0))
            if d_norm == 0.0:
                scores.append(0.0)
                continue
            dot = 0.0
            d_tf = doc.get("char_tf", {})
            for gram, qw in q_vec.items():
                dcnt = d_tf.get(gram)
                if dcnt:
                    dw = (1.0 + math.log(dcnt)) * self.char_idf[gram]
                    dot += qw * dw
            scores.append(dot / (q_norm * d_norm))
        return scores

    def _graph_neighbors_for_codes(self, codes: list[str]) -> set[str]:
        neighbors: set[str] = set()
        for code in codes:
            c_node = f"error_code:{code}"
            for edge in self.graph.get(c_node, []):
                if edge["target"].startswith("ticket:"):
                    neighbors.add(edge["target"].split(":", 1)[1])
        return neighbors

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        error_codes: list[str] | None = None,
        module_hint: str | None = None,
    ) -> list[RetrievalHit]:
        codes = error_codes if error_codes is not None else extract_error_codes(query_text)
        q_tokens = tokenize(query_text)

        bm25 = self._bm25_scores(q_tokens)
        char_cos = self._char_cosine_scores(query_text)
        code_neighbors = self._graph_neighbors_for_codes(codes)

        # Build ranks for Reciprocal Rank Fusion (RRF).
        rrf_k = 20.0
        bm25_order = sorted(range(len(self.documents)), key=lambda i: bm25[i], reverse=True)
        char_order = sorted(range(len(self.documents)), key=lambda i: char_cos[i], reverse=True)

        bm25_rank = {idx: r for r, idx in enumerate(bm25_order, start=1)}
        char_rank = {idx: r for r, idx in enumerate(char_order, start=1)}

        max_bm25 = max(bm25) if bm25 else 0.0
        max_char = max(char_cos) if char_cos else 0.0

        hits: list[RetrievalHit] = []
        for idx, doc in enumerate(self.documents):
            b_val = bm25[idx]
            c_val = char_cos[idx]
            b_norm = (b_val / max_bm25) if max_bm25 > 0 else 0.0
            c_norm = c_val  # cosine is already in [0, 1]

            exact_code = doc["doc_id"] in code_neighbors
            graph_boost = 0.0
            if exact_code:
                graph_boost += 0.35
            if module_hint and doc.get("module") == module_hint and (b_val > 0 or c_val > 0.08):
                graph_boost += 0.06

            # Weighted RRF gives balanced fusion between lexical and typo-tolerant char n-gram retrieval.
            rrf = (1.15 / (rrf_k + bm25_rank[idx])) + (0.95 / (rrf_k + char_rank[idx]))
            if exact_code:
                rrf += 0.08

            # Calibrated absolute relevance in [0, 1] (stays low when query truly has no KB match!).
            # Require real signal from either exact code match, BM25 magnitude, or char cosine.
            lexical_strength = min(b_val / 12.0, 1.0)
            char_strength = min(c_val / 0.45, 1.0)
            raw_rel = 0.42 * lexical_strength + 0.40 * char_strength + 0.18 * b_norm * (1.0 if max_bm25 >= 4.0 else 0.3)
            if exact_code:
                raw_rel = max(raw_rel, 0.72) + 0.22 * min(c_val / 0.35, 1.0) + 0.06 * min(b_val / 10.0, 1.0)
            elif module_hint and doc.get("module") == module_hint and raw_rel > 0.18:
                raw_rel += 0.04
            elif max_char < 0.12 and max_bm25 < 4.0:
                raw_rel *= 0.5

            rel = max(0.0, min(round(raw_rel, 4), 0.99))

            hits.append(
                RetrievalHit(
                    doc=doc,
                    citation_id=doc["citation_id"],
                    source_type=doc["source_type"],
                    score=rel,
                    bm25_score=round(b_val, 4),
                    char_cosine=round(c_val, 4),
                    exact_code_match=exact_code,
                    graph_boost=round(graph_boost, 4),
                    rrf_score=round(rrf, 6),
                )
            )

        # Sort primarily by exact_code + calibrated relevance + RRF tie-breaker.
        hits.sort(
            key=lambda h: (h.exact_code_match, h.score, h.rrf_score, h.doc["doc_id"]),
            reverse=True,
        )

        # Deduplicate by citation_id while keeping the best-matching chunk per source ID.
        deduped: list[RetrievalHit] = []
        seen_citations: set[str] = set()
        for h in hits:
            if h.citation_id not in self.valid_citation_ids:
                continue
            if h.citation_id in seen_citations:
                continue
            seen_citations.add(h.citation_id)
            deduped.append(h)
            if len(deduped) >= top_k:
                break
        return deduped
