"""
End-to-end reproducible experiment runner for Practical Lab: GraphRAG on yixuantt/MultiHopRAG.
Builds Knowledge Graph, computes/caches embeddings, calibrates null-query early exit on dev split,
evaluates all 11 retrieval configurations on the held-out 80% test split (2,045 queries),
computes Pareto frontiers, and generates all artifacts and plots.
"""

from __future__ import annotations

import json
import os
import time

from src.data_loader import load_multihop_rag
from src.evaluator import ALL_METHODS, compute_pareto_frontier, evaluate_method
from src.kg_builder import build_knowledge_graph
from src.plots import (
    plot_kg_overview,
    plot_kg_subgraph,
    plot_pareto_frontier,
    plot_query_type_breakdown,
    plot_token_optimization,
)
from src.retrievers import SharedRetrievalEngine


def main() -> None:
    t_start = time.time()
    artifacts_dir = "artifacts"
    plots_dir = os.path.join(artifacts_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("=== [1/5] Loading yixuantt/MultiHopRAG (609 articles, 2,556 queries) ===")
    articles, all_queries, dev_queries, test_queries, _ = load_multihop_rag(dev_ratio=0.2, seed=42)
    print(f"Loaded {len(articles)} articles | Dev={len(dev_queries)} | Test={len(test_queries)}")

    print("\n=== [2/5] Building Knowledge Graph (0 LLM API tokens, Dedup + Pruning + Louvain) ===")
    kg = build_knowledge_graph(articles, artifacts_dir=artifacts_dir)
    print(
        f"KG Built in {kg.stats['build_time_seconds']}s | "
        f"Nodes={kg.stats['graph_nodes_total']:,} | Edges={kg.stats['graph_edges_total']:,} | "
        f"Communities={kg.stats['num_significant_communities']} | "
        f"Entity Dedup Reduction=-{kg.stats['entity_dedup_pruning']['entity_reduction_pct']}%"
    )

    print("\n=== [3/5] Initializing Shared Retrieval Engine (BGE-small + BM25 + KG) ===")
    engine = SharedRetrievalEngine(articles, all_queries, kg)
    calib = engine.fit_null_classifier(dev_queries, target_precision=0.90)
    print(f"Calibrated Null-Query Early Exit on Dev Split: {calib}")

    print("\n=== [4/5] Benchmarking 11 Methods on Held-Out Test Split (N=2,045) ===")
    results = []
    header = (
        f"{'Method':<26} {'Rec@5':>7} {'Rec@k':>7} {'MRR':>7} "
        f"{'Hit@5':>7} {'AllHit':>7} {'FactCov':>8} {'NullAcc':>8} {'AvgTok':>8} {'Rec/1kT':>8}"
    )
    print(header)
    print("-" * len(header))

    for method in ALL_METHODS:
        t0 = time.time()
        res = evaluate_method(engine, test_queries, method)
        res["eval_seconds"] = round(time.time() - t0, 2)
        results.append(res)
        null_acc = res["per_question_type"].get("null_query", {}).get("abstention_acc", 0.0)
        print(
            f"{res['method']:<26} "
            f"{res['recall_at_5']:>7.4f} "
            f"{res['recall_at_k']:>7.4f} "
            f"{res['mrr']:>7.4f} "
            f"{res['hit_at_5']:>7.4f} "
            f"{res['all_hit_at_k']:>7.4f} "
            f"{res['fact_coverage']:>8.4f} "
            f"{null_acc:>8.4f} "
            f"{res['avg_tokens_all']:>8.1f} "
            f"{res['recall_per_1k_tokens']:>8.3f}"
        )

    pareto_rec = compute_pareto_frontier(
        results, quality_key="recall_at_k", cost_key="avg_tokens_all"
    )
    pareto_mrr = compute_pareto_frontier(results, quality_key="mrr", cost_key="avg_tokens_all")
    print(f"\nPareto Frontier (Recall@k vs Tokens): {pareto_rec}")
    print(f"Pareto Frontier (MRR vs Tokens):      {pareto_mrr}")

    # Save complete structured results JSON
    results_payload = {
        "split_info": {
            "total_articles": len(articles),
            "total_queries": len(all_queries),
            "dev_queries": len(dev_queries),
            "test_queries": len(test_queries),
            "seed": 42,
        },
        "null_exit_calibration": calib,
        "kg_stats": kg.stats,
        "pareto_frontier_recall": pareto_rec,
        "pareto_frontier_mrr": pareto_mrr,
        "results": results,
    }
    results_path = os.path.join(artifacts_dir, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, ensure_ascii=False, indent=2)

    print("\n=== [5/5] Generating Publication-Grade Plots ===")
    plot_pareto_frontier(
        results, pareto_rec, pareto_mrr, os.path.join(plots_dir, "pareto_frontier.png")
    )
    plot_query_type_breakdown(results, os.path.join(plots_dir, "query_type_breakdown.png"))
    top_comms = [kg.communities[cid] for cid in list(kg.communities.keys())[:25]]
    plot_kg_overview(kg.stats, top_comms, os.path.join(plots_dir, "kg_overview.png"))
    plot_kg_subgraph(
        kg.graph,
        ["Flexport", "Dave Clark", "Ryan Petersen"],
        os.path.join(plots_dir, "kg_subgraph.png"),
        max_articles=6,
        max_neighbor_entities=8,
    )
    plot_token_optimization(results, os.path.join(plots_dir, "token_optimization.png"))

    print(
        f"\nDone in {time.time() - t_start:.1f}s! Results saved to {results_path} and {plots_dir}/"
    )


if __name__ == "__main__":
    main()
