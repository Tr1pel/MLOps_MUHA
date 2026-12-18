"""
Live Defense & Interactive Demo Script for Practical Lab: GraphRAG on yixuantt/MultiHopRAG.

Covers every item in the lab defense checklist:
1. Inspect the Knowledge Graph (entities, relations, storage format, communities, indexing tokens)
2. Live queries across comparison_query, temporal_query, inference_query, and null_query
3. Side-by-side comparison: Baseline VectorRAG-k5 vs Hybrid-GraphRAG-Opt-600 (Recall, MRR, exact tokens)

Usage:
    python demo.py                      # Run full defense walkthrough (KG + 4 live queries + summary)
    python demo.py --query "..."        # Run any custom query live
    python demo.py --interactive        # Interactive REPL for live defense Q&A
"""

from __future__ import annotations

import argparse
import json
import os

from src.data_loader import QueryItem, load_multihop_rag
from src.kg_builder import build_knowledge_graph
from src.retrievers import SharedRetrievalEngine


def print_kg_summary(kg_stats: dict, meta_path: str) -> None:
    print("=" * 84)
    print("1. KNOWLEDGE GRAPH SUMMARY (yixuantt/MultiHopRAG — 609 Articles)")
    print("=" * 84)
    dp = kg_stats["entity_dedup_pruning"]
    print(
        f"  Storage format:        GraphML ({kg_stats['storage']['graphml_path']}, {kg_stats['storage']['graphml_size_mb']} MB)"
    )
    print(f"                         + JSON metadata ({meta_path})")
    print(f"  Build time:            {kg_stats['build_time_seconds']}s (CPU, local NLP + Louvain)")
    print(
        f"  Corpus size:           {kg_stats['corpus_articles']} articles | {kg_stats['corpus_total_tokens_cl100k']:,} cl100k_base tokens"
    )
    print(
        f"  Indexing LLM tokens:   {kg_stats['indexing_llm_tokens_used']} tokens (vs ~{kg_stats['est_ms_graphrag_llm_indexing_tokens']:,} est. for MS GraphRAG -> -100% LLM cost)"
    )
    print(
        f"  Total Nodes:           {kg_stats['graph_nodes_total']:,}  -> {kg_stats['node_types']}"
    )
    print(
        f"  Total Edges:           {kg_stats['graph_edges_total']:,}  -> {kg_stats['edge_types']}"
    )
    print(
        f"  Entity Dedup/Pruning:  {dp['raw_unique_entities']:,} -> {dp['kept_canonical_entities']:,} (-{dp['entity_reduction_pct']}%, {dp['aliases_resolved']:,} aliases resolved)"
    )
    print(
        f"  Co-occur Edge Pruning: {dp['raw_cooccur_edges']:,} -> {dp['kept_cooccur_edges']:,} (-{dp['cooccur_edge_reduction_pct']}%)"
    )
    print(
        f"  Louvain Communities:   {kg_stats['num_significant_communities']} significant communities ({kg_stats['community_summaries_total_tokens']:,} tokens total summaries)"
    )
    print("\n  Top-8 Hub Entities (by doc_freq):")
    for item in kg_stats["top_entities_by_doc_freq"][:8]:
        print(f"    - {item['entity']:<22} docs={item['doc_freq']:<4} mentions={item['mentions']}")


def run_live_comparison(
    engine: SharedRetrievalEngine,
    query_text: str,
    q_item: QueryItem | None = None,
) -> None:
    print("\n" + "-" * 84)
    if q_item is not None:
        print(f"QUERY TYPE: {q_item.question_type} | GOLD ANSWER: {q_item.answer}")
    print(f"QUERY: {query_text}")
    if q_item is not None and q_item.evidence_titles:
        print(f"GOLD EVIDENCE ({len(q_item.evidence_titles)} articles):")
        for t in q_item.evidence_titles:
            print(f"   * {t}")

    base = engine.retrieve(query_text, "VectorRAG-Chunk-k5")
    opt = engine.retrieve(query_text, "Hybrid-GraphRAG-Opt-600")
    ev_set = set(q_item.evidence_urls) if q_item else set()

    def _fmt_metrics(res) -> str:
        if q_item is None:
            return f"Tokens={res.context_tokens}"
        if q_item.question_type == "null_query":
            status = (
                "CORRECT EARLY EXIT (0 tok!)"
                if res.abstained
                else f"NO EXIT (wasted {res.context_tokens} tok)"
            )
            return f"{status} | P(null)={res.null_prob:.3f}"
        hits = len(set(res.retrieved_urls[:5]) & ev_set)
        rec = hits / max(1, len(ev_set))
        rr = 0.0
        for r_i, u in enumerate(res.retrieved_urls, 1):
            if u in ev_set:
                rr = 1.0 / r_i
                break
        return f"Recall@5={rec:.2f} ({hits}/{len(ev_set)}) | MRR={rr:.2f} | Tokens={res.context_tokens}"

    print(f"\n  [Baseline] VectorRAG-Chunk-k5       -> {_fmt_metrics(base)}")
    for i, a_idx in enumerate(base.retrieved_art_idxs[:5], 1):
        art = engine.articles[a_idx]
        mark = "[HIT] " if art.url in ev_set else "      "
        print(f"     {i}. {mark}[{art.source} | {art.date_str}] {art.title[:68]}")

    print(f"\n  [Ours]     Hybrid-GraphRAG-Opt-600  -> {_fmt_metrics(opt)}")
    if opt.abstained:
        print("     -> ABSTAINED EARLY: 'Insufficient information.' (Context tokens burned = 0)")
    else:
        dbg = opt.debug_info
        print(
            f"     KG Linked: entities={dbg.get('linked_entities', [])[:6]} | "
            f"sources={dbg.get('in_corpus_sources', [])} | dates={dbg.get('mentioned_dates', [])}"
        )
        for i, a_idx in enumerate(opt.retrieved_art_idxs[:5], 1):
            art = engine.articles[a_idx]
            mark = "[HIT] " if art.url in ev_set else "      "
            print(f"     {i}. {mark}[{art.source} | {art.date_str}] {art.title[:68]}")
        print("\n     Compressed Context Preview (first 320 chars):")
        preview = opt.context_text.replace("\n", "\n       ")[:360]
        print(f"       {preview}...")

    if base.context_tokens > 0:
        saving = 100.0 * (1.0 - opt.context_tokens / base.context_tokens)
        print(
            f"\n  --> Token Savings vs Baseline VectorRAG-k5: {base.context_tokens} -> {opt.context_tokens} tokens ({saving:+.1f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Defense Demo for MultiHopRAG GraphRAG")
    parser.add_argument("--query", type=str, default=None, help="Run a single custom query")
    parser.add_argument("--interactive", action="store_true", help="Interactive query REPL")
    args = parser.parse_args()

    print("Loading corpus, Knowledge Graph, and cached embeddings...")
    articles, all_queries, dev_queries, test_queries, _ = load_multihop_rag(dev_ratio=0.2, seed=42)
    kg = build_knowledge_graph(articles, artifacts_dir="artifacts")
    engine = SharedRetrievalEngine(articles, all_queries, kg)
    engine.fit_null_classifier(dev_queries, target_precision=0.90)

    if args.query:
        run_live_comparison(engine, args.query)
        return

    print_kg_summary(kg.stats, "artifacts/knowledge_graph_meta.json")

    print("\n" + "=" * 84)
    print("2. LIVE MULTI-HOP & NULL-QUERY DEMONSTRATION (Held-Out Test Split)")
    print("=" * 84)

    # Pick representative test queries for every type
    for qt in ["comparison_query", "temporal_query", "inference_query", "null_query"]:
        ex = next(q for q in test_queries if q.question_type == qt)
        run_live_comparison(engine, ex.query, ex)

    # Print benchmark summary if results.json exists
    results_path = "artifacts/results.json"
    if os.path.exists(results_path):
        print("\n" + "=" * 84)
        print("3. FULL BENCHMARK COMPARISON (Held-Out Test Split, N=2,045)")
        print("=" * 84)
        with open(results_path, encoding="utf-8") as f:
            data = json.load(f)
        print(
            f"  {'Method':<26} {'Rec@5':>7} {'Rec@k':>7} {'MRR':>7} {'AllHit':>7} {'NullAcc':>8} {'AvgTok':>8}"
        )
        print("  " + "-" * 76)
        pareto_set = set(data["pareto_frontier_recall"])
        for r in data["results"]:
            star = "*" if r["method"] in pareto_set else " "
            nacc = r["per_question_type"].get("null_query", {}).get("abstention_acc", 0.0)
            print(
                f" {star}{r['method']:<26} {r['recall_at_5']:>7.4f} {r['recall_at_k']:>7.4f} "
                f"{r['mrr']:>7.4f} {r['all_hit_at_k']:>7.4f} {nacc:>8.4f} {r['avg_tokens_all']:>8.1f}"
            )
        print("  (* = Pareto-optimal in Recall@k vs Avg Context Tokens)")

    if args.interactive:
        print("\nEntering interactive mode (type 'exit' to quit):")
        while True:
            try:
                q_str = input("\nQuery> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q_str or q_str.lower() in {"exit", "quit", "q"}:
                break
            run_live_comparison(engine, q_str)


if __name__ == "__main__":
    main()
