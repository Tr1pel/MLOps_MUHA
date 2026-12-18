"""Publication-grade visualizations (Russian labels) for MultiHopRAG GraphRAG Lab Report."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

# Clean modern typography & styling with full Cyrillic support
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
    }
)

FAMILY_STYLE = {
    "Бейзлайны (Vector / BM25)": {"color": "#64748B", "marker": "o", "size": 95},
    "Чистый GraphRAG": {"color": "#D97706", "marker": "D", "size": 105},
    "Гибрид (без сжатия)": {"color": "#2563EB", "marker": "s", "size": 105},
    "Гибрид GraphRAG-Opt (наш)": {"color": "#059669", "marker": "*", "size": 210},
}


def _get_family(method: str) -> str:
    if method.startswith("VectorRAG") or method.startswith("BM25"):
        return "Бейзлайны (Vector / BM25)"
    if method.startswith("GraphRAG"):
        return "Чистый GraphRAG"
    if method.startswith("Hybrid-GraphRAG-Opt"):
        return "Гибрид GraphRAG-Opt (наш)"
    return "Гибрид (без сжатия)"


def plot_pareto_frontier(
    results: list[dict],
    pareto_rec: list[str],
    pareto_mrr: list[str],
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=180)
    panels = [
        (
            axes[0],
            "recall_at_k",
            pareto_rec,
            "Recall@k и средний расход токенов на запрос",
            "Recall@k (полнота многошагового поиска)",
        ),
        (
            axes[1],
            "mrr",
            pareto_mrr,
            "MRR и средний расход токенов на запрос",
            "MRR (средний обратный ранг)",
        ),
    ]

    offsets_rec = {
        "VectorRAG-Chunk-k10": (-12, -20),
        "VectorRAG-Chunk-k5": (10, 14),
        "BM25-Chunk-k10": (-12, 12),
        "BM25-Chunk-k5": (10, 10),
        "GraphRAG-Pure-k5": (12, -16),
        "GraphRAG-Pruned-k5": (10, -14),
        "Hybrid-Vec+BM25-k5": (12, -18),
        "Hybrid-GraphRAG-k5": (12, 12),
        "Hybrid-GraphRAG-Opt-1000": (12, 10),
        "Hybrid-GraphRAG-Opt-600": (12, 12),
        "Hybrid-GraphRAG-Opt-350": (6, -28),
    }
    offsets_mrr = {
        "VectorRAG-Chunk-k10": (-12, -18),
        "VectorRAG-Chunk-k5": (12, -12),
        "BM25-Chunk-k10": (-12, 12),
        "BM25-Chunk-k5": (28, -28),
        "GraphRAG-Pure-k5": (12, -12),
        "GraphRAG-Pruned-k5": (12, -12),
        "Hybrid-Vec+BM25-k5": (28, -4),
        "Hybrid-GraphRAG-k5": (22, 22),
        "Hybrid-GraphRAG-Opt-1000": (-10, 26),
        "Hybrid-GraphRAG-Opt-600": (-16, -34),
        "Hybrid-GraphRAG-Opt-350": (-8, 22),
    }

    for ax, y_key, pareto_list, title, ylabel in panels:
        offsets = offsets_rec if y_key == "recall_at_k" else offsets_mrr
        plotted_families = set()
        p_pts = [r for r in results if r["method"] in pareto_list]
        p_pts.sort(key=lambda r: r["avg_tokens_all"])
        px = [r["avg_tokens_all"] for r in p_pts]
        py = [r[y_key] for r in p_pts]
        ax.plot(
            px,
            py,
            color="#059669",
            linestyle="-",
            linewidth=2.2,
            alpha=0.85,
            zorder=2,
            label="Фронт Парето",
        )
        ax.fill_between(
            px,
            [min(r[y_key] for r in results) - 0.03] * len(px),
            py,
            color="#10B981",
            alpha=0.06,
            zorder=1,
        )

        for r in results:
            fam = _get_family(r["method"])
            st = FAMILY_STYLE[fam]
            lbl = fam if fam not in plotted_families else None
            plotted_families.add(fam)
            is_p = r["method"] in pareto_list
            ax.scatter(
                r["avg_tokens_all"],
                r[y_key],
                c=st["color"],
                marker=st["marker"],
                s=st["size"],
                edgecolors="#064E3B" if is_p else "white",
                linewidths=1.4 if is_p else 0.8,
                zorder=4,
                label=lbl,
            )
            dx, dy = offsets.get(r["method"], (6, 6))
            short_name = (
                r["method"].replace("Hybrid-GraphRAG-", "H-GraphRAG-").replace("-Chunk", "")
            )
            ax.annotate(
                f"{short_name}\n({r[y_key]:.3f} | {int(round(r['avg_tokens_all']))} ток.)",
                xy=(r["avg_tokens_all"], r[y_key]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold" if is_p else "normal",
                color="#064E3B" if is_p else "#334155",
                ha="right" if dx < 0 else "left",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#E2E8F0", lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=4),
            )

        ax.set_title(title, pad=10)
        ax.set_xlabel("Средний расход контекстных токенов на запрос (cl100k_base, меньше — лучше)")
        ax.set_ylabel(ylabel + " (выше — лучше)")
        x_max = max(r["avg_tokens_all"] for r in results)
        ax.set_xlim(0, x_max * 1.15)
        y_vals = [r[y_key] for r in results]
        ax.set_ylim(max(0.0, min(y_vals) - 0.06), min(1.0, max(y_vals) + 0.07))
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    fig.suptitle(
        "Парето-оптимальность на MultiHopRAG: качество поиска vs. расход токенов (отложенный тест, N = 2 045)",
        fontsize=13.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_query_type_breakdown(results: list[dict], out_path: str) -> None:
    focus = [
        "VectorRAG-Chunk-k5",
        "BM25-Chunk-k5",
        "GraphRAG-Pure-k5",
        "Hybrid-Vec+BM25-k5",
        "Hybrid-GraphRAG-k5",
        "Hybrid-GraphRAG-Opt-600",
    ]
    res_map = {r["method"]: r for r in results}
    selected = [res_map[m] for m in focus if m in res_map]

    q_types = ["inference_query", "comparison_query", "temporal_query"]
    q_labels = [
        "Вывод (inference_query)\nRecall@5",
        "Сравнение (comparison_query)\nRecall@5",
        "Хронология (temporal_query)\nRecall@5",
        "Нет ответа (null_query)\nТочность раннего выхода",
    ]

    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=180)
    x = np.arange(len(q_labels))
    n_m = len(selected)
    width = 0.80 / n_m
    colors = ["#94A3B8", "#64748B", "#F59E0B", "#60A5FA", "#2563EB", "#059669"]

    for i, r in enumerate(selected):
        vals = [r["per_question_type"].get(qt, {}).get("recall_at_5", 0.0) for qt in q_types]
        vals.append(r["per_question_type"].get("null_query", {}).get("abstention_acc", 0.0))
        bars = ax.bar(
            x + (i - (n_m - 1) / 2) * width,
            vals,
            width=width * 0.92,
            label=r["method"],
            color=colors[i % len(colors)],
            edgecolor="white",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals, strict=False):
            if v > 0.02:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.012,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold" if i == n_m - 1 else "normal",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Значение метрики (0.0 – 1.0)")
    ax.set_ylim(0, 1.08)
    ax.set_title(
        "Сравнение качества по типам вопросов MultiHopRAG (отложенный тест, N = 2 045)", pad=12
    )
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", fontsize=8.8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_kg_overview(kg_stats: dict, top_communities: list[dict], out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=180)

    dp = kg_stats["entity_dedup_pruning"]
    cats = ["Уникальные сущности\n(узлы графа)", "Рёбра совместной\nвстречаемости"]
    before = [dp["raw_unique_entities"], dp["raw_cooccur_edges"]]
    after = [dp["kept_canonical_entities"], dp["kept_cooccur_edges"]]
    x = np.arange(len(cats))
    w = 0.34
    b1 = axes[0].bar(
        x - w / 2,
        before,
        width=w,
        label="До дедупликации и прунинга",
        color="#CBD5E1",
        edgecolor="#64748B",
    )
    b2 = axes[0].bar(
        x + w / 2,
        after,
        width=w,
        label="После дедупликации и прунинга",
        color="#059669",
        edgecolor="#064E3B",
    )
    for bar in b1:
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 900,
            f"{int(h):,}".replace(",", " "),
            ha="center",
            fontsize=9,
        )
    for bar, pct in zip(
        b2, [dp["entity_reduction_pct"], dp["cooccur_edge_reduction_pct"]], strict=False
    ):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 900,
            f"{int(h):,}\n(-{pct:.1f}%)".replace(",", " "),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#065F46",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=10.2, fontweight="bold")
    axes[0].set_ylabel("Количество")
    axes[0].set_title("Оптимизация графа знаний: дедупликация и прунинг", pad=10)
    axes[0].set_ylim(0, max(before) * 1.18)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white")

    top_c = top_communities[:12]
    labels = [f"Сообщество #{c['id']} ({c['top_entities'][0][:14]})" for c in top_c][::-1]
    sizes = [c["size"] for c in top_c][::-1]
    bars = axes[1].barh(labels, sizes, color="#2563EB", alpha=0.85, edgecolor="white")
    for b, s in zip(bars, sizes, strict=False):
        axes[1].text(
            s + 4,
            b.get_y() + b.get_height() / 2,
            str(s),
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xlabel("Число канонических сущностей в сообществе")
    axes[1].set_title(
        f"Топ-12 Louvain-сообществ (всего значимых: {kg_stats['num_significant_communities']})",
        pad=10,
    )
    axes[1].set_xlim(0, max(sizes) * 1.15 if sizes else 10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_token_optimization(results: list[dict], out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=180)

    ordered = sorted(results, key=lambda r: r["avg_tokens_all"], reverse=True)
    names = [r["method"] for r in ordered]
    y = np.arange(len(names))
    h = 0.36
    axes[0].barh(
        y - h / 2,
        [r["avg_tokens_answerable"] for r in ordered],
        height=h,
        label="Ответимые запросы",
        color="#3B82F6",
    )
    axes[0].barh(
        y + h / 2,
        [r["avg_tokens_null"] for r in ordered],
        height=h,
        label="Null-запросы (ранний выход)",
        color="#10B981",
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8.8)
    axes[0].set_xlabel("Средний расход контекстных токенов на запрос (cl100k_base)")
    axes[0].set_title("Расход токенов: ответимые запросы vs. ранний выход на null_query", pad=10)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white")

    eff_sorted = sorted(results, key=lambda r: r["recall_per_1k_tokens"])
    e_names = [r["method"] for r in eff_sorted]
    e_vals = [r["recall_per_1k_tokens"] for r in eff_sorted]
    e_cols = [
        "#059669"
        if m.startswith("Hybrid-GraphRAG-Opt")
        else "#D97706"
        if m.startswith("GraphRAG")
        else "#2563EB"
        if m.startswith("Hybrid")
        else "#94A3B8"
        for m in e_names
    ]
    bars = axes[1].barh(e_names, e_vals, color=e_cols, edgecolor="white")
    for b, v in zip(bars, e_vals, strict=False):
        axes[1].text(
            v + 0.04,
            b.get_y() + b.get_height() / 2,
            f"{v:.2f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xlabel("Recall@k на 1 000 контекстных токенов (выше — лучше)")
    axes[1].set_title("Токен-эффективность (качество на 1 000 токенов)", pad=10)
    axes[1].set_xlim(0, max(e_vals) * 1.18)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_kg_subgraph(
    G: nx.Graph,
    seed_entities: list[str],
    out_path: str,
    max_articles: int = 8,
    max_neighbor_entities: int = 10,
) -> None:
    """
    Visualize a real multi-hop subgraph of the Knowledge Graph with color-coded
    Article, Entity, Source, and Date nodes and typed relations.
    """
    selected_nodes = set()
    seed_nodes = [f"ent::{e}" for e in seed_entities if G.has_node(f"ent::{e}")]
    selected_nodes.update(seed_nodes)

    # Collect top articles mentioning the seed entities
    art_scores = {}
    for sn in seed_nodes:
        for nbr in G.neighbors(sn):
            if nbr.startswith("art::"):
                art_scores[nbr] = art_scores.get(nbr, 0.0) + G[sn][nbr].get("weight", 1.0)

    top_arts = [
        a for a, _ in sorted(art_scores.items(), key=lambda x: x[1], reverse=True)[:max_articles]
    ]
    selected_nodes.update(top_arts)

    # Add Source and Date nodes connected to those articles
    for a in top_arts:
        for nbr in G.neighbors(a):
            if nbr.startswith("src::") or nbr.startswith("date::"):
                selected_nodes.add(nbr)

    # Add strongest co-occurring neighbor entities
    nbr_ent_scores = {}
    for sn in seed_nodes:
        for nbr in G.neighbors(sn):
            if nbr.startswith("ent::") and nbr not in selected_nodes:
                nbr_ent_scores[nbr] = nbr_ent_scores.get(nbr, 0.0) + G[sn][nbr].get("weight", 1.0)
    top_nbr_ents = [
        e
        for e, _ in sorted(nbr_ent_scores.items(), key=lambda x: x[1], reverse=True)[
            :max_neighbor_entities
        ]
    ]
    selected_nodes.update(top_nbr_ents)

    H = G.subgraph(selected_nodes).copy()

    fig, ax = plt.subplots(figsize=(14.5, 8.6), dpi=180)
    pos = nx.kamada_kawai_layout(H, scale=2.2)

    # Partition edges by relation type
    edge_styles = {
        "MENTIONS": {
            "color": "#94A3B8",
            "width": 1.1,
            "style": "solid",
            "alpha": 0.55,
            "label": "Упоминание (статья → сущность)",
        },
        "CO_OCCURS": {
            "color": "#F59E0B",
            "width": 1.8,
            "style": "dashed",
            "alpha": 0.80,
            "label": "Совместная встречаемость сущностей",
        },
        "TEMPORAL_NEXT": {
            "color": "#DC2626",
            "width": 2.4,
            "style": "solid",
            "alpha": 0.90,
            "label": "Хронологическая связь статей",
        },
        "PUBLISHED_BY": {
            "color": "#3B82F6",
            "width": 1.4,
            "style": "dotted",
            "alpha": 0.75,
            "label": "Публикация в издании",
        },
        "PUBLISHED_ON": {
            "color": "#8B5CF6",
            "width": 1.3,
            "style": "dotted",
            "alpha": 0.75,
            "label": "Привязка к дате публикации",
        },
    }
    for rel, st in edge_styles.items():
        edgelist = [(u, v) for u, v, d in H.edges(data=True) if d.get("rel") == rel]
        if edgelist:
            nx.draw_networkx_edges(
                H,
                pos,
                edgelist=edgelist,
                ax=ax,
                edge_color=st["color"],
                width=st["width"],
                style=st["style"],
                alpha=st["alpha"],
            )

    # Draw nodes by type
    node_styles = {
        "Article": {"color": "#2563EB", "size": 680, "shape": "s", "label": "Статья"},
        "Entity": {"color": "#059669", "size": 520, "shape": "o", "label": "Сущность"},
        "Source": {"color": "#7C3AED", "size": 560, "shape": "D", "label": "Издание"},
        "Date": {"color": "#EA580C", "size": 460, "shape": "^", "label": "Дата публикации"},
    }
    for ntype, st in node_styles.items():
        nodelist = [n for n, d in H.nodes(data=True) if d.get("node_type") == ntype]
        if not nodelist:
            continue
        sizes = [st["size"] * 1.45 if n in seed_nodes else st["size"] for n in nodelist]
        nx.draw_networkx_nodes(
            H,
            pos,
            nodelist=nodelist,
            ax=ax,
            node_color=st["color"],
            node_size=sizes,
            node_shape=st["shape"],
            edgecolors="#0F172A",
            linewidths=1.2,
            alpha=0.93,
        )

    # Compact, readable labels
    labels = {}
    for n, d in H.nodes(data=True):
        nt = d.get("node_type")
        if nt == "Article":
            t = d.get("title", "")
            labels[n] = (t[:24] + "…") if len(t) > 25 else t
        elif nt == "Entity":
            labels[n] = d.get("name", n[5:])
        else:
            labels[n] = d.get("name", n.split("::", 1)[-1])

    nx.draw_networkx_labels(
        H,
        pos,
        labels=labels,
        ax=ax,
        font_size=7.6,
        font_weight="bold",
        font_color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.5, alpha=0.88),
    )

    # Combined legend (node types + edge types)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=st["shape"],
            color="w",
            label=st["label"],
            markerfacecolor=st["color"],
            markeredgecolor="#0F172A",
            markersize=9,
        )
        for st in node_styles.values()
    ] + [
        Line2D(
            [0], [0], color=st["color"], lw=st["width"], linestyle=st["style"], label=st["label"]
        )
        for st in edge_styles.values()
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        fontsize=8.5,
    )

    seed_str = ", ".join(seed_entities)
    ax.set_title(
        f"Фрагмент Графа Знаний (подграф по сущностям: {seed_str}) — "
        f"{H.number_of_nodes()} узлов, {H.number_of_edges()} связей",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.margins(0.12)
    ax.axis("off")
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
