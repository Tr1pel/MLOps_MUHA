"""Dataset loader for yixuantt/MultiHopRAG with deterministic stratified dev/test split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from datasets import load_dataset
from sklearn.model_selection import train_test_split


@dataclass
class Article:
    idx: int
    title: str
    author: str
    source: str
    published_at: str  # ISO string YYYY-MM-DD HH:MM:SS
    date_str: str      # YYYY-MM-DD
    category: str
    url: str
    body: str


@dataclass
class QueryItem:
    idx: int
    query: str
    answer: str
    question_type: str  # inference_query | comparison_query | temporal_query | null_query
    evidence_urls: List[str]
    evidence_facts: List[str]
    evidence_titles: List[str]


def load_multihop_rag(
    dev_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Article], List[QueryItem], List[QueryItem], List[QueryItem], Dict[str, int]]:
    """
    Loads the 609 corpus articles and 2,556 queries from HuggingFace yixuantt/MultiHopRAG.
    Returns: (articles, all_queries, dev_queries, test_queries, url_to_idx)
    """
    raw_corpus = load_dataset("yixuantt/MultiHopRAG", "corpus")["train"]
    raw_queries = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG")["train"]

    articles: List[Article] = []
    url_to_idx: Dict[str, int] = {}
    for i, row in enumerate(raw_corpus):
        pub = str(row["published_at"]) if row["published_at"] is not None else ""
        date_str = pub[:10] if len(pub) >= 10 else ""
        art = Article(
            idx=i,
            title=str(row["title"] or "").strip(),
            author=str(row["author"] or "").strip(),
            source=str(row["source"] or "").strip(),
            published_at=pub,
            date_str=date_str,
            category=str(row["category"] or "").strip(),
            url=str(row["url"] or "").strip(),
            body=str(row["body"] or "").strip(),
        )
        articles.append(art)
        url_to_idx[art.url] = i

    all_queries: List[QueryItem] = []
    for i, row in enumerate(raw_queries):
        ev_list = row["evidence_list"] or []
        ev_urls = []
        seen_u = set()
        ev_facts = []
        ev_titles = []
        for ev in ev_list:
            u = str(ev.get("url", "")).strip()
            if u and u not in seen_u:
                seen_u.add(u)
                ev_urls.append(u)
                ev_titles.append(str(ev.get("title", "")).strip())
            f = str(ev.get("fact", "")).strip()
            if f:
                ev_facts.append(f)
        all_queries.append(
            QueryItem(
                idx=i,
                query=str(row["query"]).strip(),
                answer=str(row["answer"]).strip(),
                question_type=str(row["question_type"]).strip(),
                evidence_urls=ev_urls,
                evidence_facts=ev_facts,
                evidence_titles=ev_titles,
            )
        )

    # Stratified split by question_type so dev (20%) is used strictly for calibration
    # and test (80% = 2,045 queries) is held-out for unbiased final evaluation.
    labels = [q.question_type for q in all_queries]
    dev_idx, test_idx = train_test_split(
        list(range(len(all_queries))),
        test_size=1.0 - dev_ratio,
        random_state=seed,
        stratify=labels,
    )
    dev_queries = [all_queries[i] for i in sorted(dev_idx)]
    test_queries = [all_queries[i] for i in sorted(test_idx)]

    return articles, all_queries, dev_queries, test_queries, url_to_idx
