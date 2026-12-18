"""
Rigorous Evaluation Suite for MultiHopRAG:
- Recall@5, Recall@k (all returned docs), MRR, Hit@5, All-Hit@k (full multi-hop coverage)
- Context Fact-Coverage (checks whether ground-truth evidence facts survive context compression!)
- Null-Query Early Exit metrics (Abstention Recall, Precision, F1, False Abstention Rate)
- Token Consumption (overall mean, answerable mean, null_query mean)
- Per-question-type breakdown (inference_query, comparison_query, temporal_query, null_query)
- Exact Pareto Frontier identification
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from src.data_loader import QueryItem
from src.retrievers import SharedRetrievalEngine

_STOPWORDS: set[str] = {
    "the",
    "a",
    "an",
    "in",
    "on",
    "of",
    "to",
    "for",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "by",
    "with",
    "that",
    "this",
    "from",
    "as",
    "at",
    "be",
    "it",
    "its",
    "his",
    "her",
    "their",
    "they",
    "he",
    "she",
    "we",
    "you",
    "has",
    "have",
    "had",
    "not",
    "but",
    "about",
    "into",
    "more",
    "also",
}
_TOK_RE = re.compile(r"[a-z0-9]+")


def _content_words(text: str) -> set[str]:
    return {w for w in _TOK_RE.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def _fact_in_context(fact: str, ctx_words: set[str]) -> bool:
    """Check if at least 45% of a ground-truth fact's content words appear in the returned context."""
    f_words = _content_words(fact)
    if not f_words:
        return True
    return (len(f_words & ctx_words) / len(f_words)) >= 0.45


ALL_METHODS: list[str] = [
    "VectorRAG-Chunk-k10",
    "VectorRAG-Chunk-k5",
    "BM25-Chunk-k10",
    "BM25-Chunk-k5",
    "GraphRAG-Pure-k5",
    "GraphRAG-Pruned-k5",
    "Hybrid-Vec+BM25-k5",
    "Hybrid-GraphRAG-k5",
    "Hybrid-GraphRAG-Opt-1000",
    "Hybrid-GraphRAG-Opt-600",
    "Hybrid-GraphRAG-Opt-350",
]


def evaluate_method(
    engine: SharedRetrievalEngine,
    queries: list[QueryItem],
    method: str,
) -> dict:
    """Evaluate a single retrieval method across all queries."""
    rec5_list: list[float] = []
    reck_list: list[float] = []
    mrr_list: list[float] = []
    hit5_list: list[float] = []
    allhit_list: list[float] = []
    fact_cov_list: list[float] = []

    all_tokens: list[int] = []
    ans_tokens: list[int] = []
    null_tokens: list[int] = []

    # Null-query confusion counts
    null_tp = 0
    null_fp = 0
    null_fn = 0
    null_tn = 0

    by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for q in queries:
        res = engine.retrieve(q.query, method)
        all_tokens.append(res.context_tokens)
        by_type[q.question_type]["tokens"].append(float(res.context_tokens))

        if q.question_type == "null_query":
            null_tokens.append(res.context_tokens)
            if res.abstained:
                null_tp += 1
            else:
                null_fn += 1
            by_type["null_query"]["abstention_acc"].append(1.0 if res.abstained else 0.0)
            continue

        # Answerable query (inference / comparison / temporal)
        ans_tokens.append(res.context_tokens)
        if res.abstained:
            null_fp += 1
        else:
            null_tn += 1

        ev_set = set(q.evidence_urls)
        n_ev = max(1, len(ev_set))
        ret_urls = res.retrieved_urls
        top5 = ret_urls[:5]

        # Recall@5 and Recall@k
        hits_5 = len(set(top5) & ev_set)
        hits_k = len(set(ret_urls) & ev_set)
        r5 = hits_5 / n_ev
        rk = hits_k / n_ev
        h5 = 1.0 if hits_5 > 0 else 0.0
        ah = 1.0 if hits_k == len(ev_set) else 0.0

        # MRR
        rr = 0.0
        for rank, u in enumerate(ret_urls, start=1):
            if u in ev_set:
                rr = 1.0 / rank
                break

        # Context Fact-Coverage
        ctx_words = _content_words(res.context_text)
        if q.evidence_facts:
            f_cov = sum(1 for f in q.evidence_facts if _fact_in_context(f, ctx_words)) / len(
                q.evidence_facts
            )
        else:
            f_cov = 0.0

        rec5_list.append(r5)
        reck_list.append(rk)
        mrr_list.append(rr)
        hit5_list.append(h5)
        allhit_list.append(ah)
        fact_cov_list.append(f_cov)

        by_type[q.question_type]["recall_at_5"].append(r5)
        by_type[q.question_type]["recall_at_k"].append(rk)
        by_type[q.question_type]["mrr"].append(rr)
        by_type[q.question_type]["hit_at_5"].append(h5)
        by_type[q.question_type]["all_hit_at_k"].append(ah)
        by_type[q.question_type]["fact_coverage"].append(f_cov)

    avg_tok = float(np.mean(all_tokens))
    avg_rec5 = float(np.mean(rec5_list))
    avg_reck = float(np.mean(reck_list))
    avg_mrr = float(np.mean(mrr_list))
    avg_hit5 = float(np.mean(hit5_list))
    avg_allhit = float(np.mean(allhit_list))
    avg_fact = float(np.mean(fact_cov_list))

    null_prec = null_tp / max(1, null_tp + null_fp) if (null_tp + null_fp) > 0 else 0.0
    null_rec = null_tp / max(1, null_tp + null_fn)
    null_f1 = (
        2 * null_prec * null_rec / max(1e-9, null_prec + null_rec)
        if (null_prec + null_rec) > 0
        else 0.0
    )
    false_abst_rate = null_fp / max(1, null_fp + null_tn)

    per_type_summary = {}
    for qt, metrics_map in by_type.items():
        per_type_summary[qt] = {k: round(float(np.mean(v)), 4) for k, v in metrics_map.items()}

    return {
        "method": method,
        "recall_at_5": round(avg_rec5, 4),
        "recall_at_k": round(avg_reck, 4),
        "mrr": round(avg_mrr, 4),
        "hit_at_5": round(avg_hit5, 4),
        "all_hit_at_k": round(avg_allhit, 4),
        "fact_coverage": round(avg_fact, 4),
        "avg_tokens_all": round(avg_tok, 1),
        "avg_tokens_answerable": round(float(np.mean(ans_tokens)), 1),
        "avg_tokens_null": round(float(np.mean(null_tokens)), 1),
        "recall_per_1k_tokens": round(avg_reck / max(0.05, avg_tok / 1000.0), 4),
        "null_query_metrics": {
            "abstention_recall": round(null_rec, 4),
            "abstention_precision": round(null_prec, 4),
            "abstention_f1": round(null_f1, 4),
            "false_abstention_rate": round(false_abst_rate, 4),
        },
        "per_question_type": per_type_summary,
    }


def compute_pareto_frontier(
    results: list[dict],
    quality_key: str = "recall_at_k",
    cost_key: str = "avg_tokens_all",
) -> list[str]:
    """
    Return names of Pareto-optimal (non-dominated) methods maximizing quality_key
    and minimizing cost_key.
    """
    pareto: list[str] = []
    for r in results:
        dominated = False
        for other in results:
            if other["method"] == r["method"]:
                continue
            if (
                other[cost_key] <= r[cost_key]
                and other[quality_key] >= r[quality_key]
                and (other[cost_key] < r[cost_key] or other[quality_key] > r[quality_key])
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(r["method"])
    # Sort Pareto points by cost ascending
    cost_map = {r["method"]: r[cost_key] for r in results}
    pareto.sort(key=lambda m: cost_map[m])
    return pareto
