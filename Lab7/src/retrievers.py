"""
Retrieval Pipelines for MultiHopRAG:
1. Dense Vector RAG (BAAI/bge-small-en-v1.5) over 256-token chunks
2. Lexical BM25 RAG (Okapi BM25) over 256-token chunks
3. Pure GraphRAG (Entity + Source + Date linking + 2-hop Co-occurrence + Temporal traversal)
4. Pruned GraphRAG (Pure KG + entity-guided sentence compression)
5. Hybrid Vec + BM25 (ablation without KG)
6. Hybrid GraphRAG (KG + Dense + BM25 via Reciprocal Rank Fusion)
7. Hybrid GraphRAG-Opt (Hybrid GraphRAG + Subgraph Sentence Pruning + Community Summaries + Calibrated Null-Query Early Exit)
"""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from scipy.sparse import csr_matrix
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from src.data_loader import Article, QueryItem
from src.kg_builder import (
    KnowledgeGraphIndex,
    extract_dates,
    extract_entities_from_text,
    extract_sources_from_query,
)
from src.tokenizer_utils import chunk_article, count_tokens, truncate_to_tokens

_WORD_RE = re.compile(r"[a-z0-9]+")
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _tokenize_bm25(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


@dataclass
class Chunk:
    chunk_idx: int
    art_idx: int
    url: str
    text: str
    tokens: int


@dataclass
class RetrievalResult:
    """Output of any retriever for a single query."""

    retrieved_urls: list[str]  # Ranked unique article URLs (or chunk URLs)
    retrieved_art_idxs: list[int]  # Ranked unique article indices
    context_text: str  # Final assembled context sent to LLM
    context_tokens: int  # Exact cl100k_base token count of context_text
    abstained: bool = False  # True if early-exited as null_query (0 tokens!)
    null_prob: float = 0.0  # Calibrated P(null_query)
    debug_info: dict = field(default_factory=dict)


class SharedRetrievalEngine:
    """
    Holds precomputed chunk embeddings, query embeddings, BM25 index,
    and Knowledge Graph index so all 11 configurations run in seconds.
    """

    def __init__(
        self,
        articles: list[Article],
        all_queries: list[QueryItem],
        kg: KnowledgeGraphIndex,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_path: str = "artifacts/embeddings_cache.npz",
    ) -> None:
        self.articles = articles
        self.kg = kg
        self.model_name = model_name
        self.cache_path = cache_path
        self._model: SentenceTransformer | None = None

        # 1. Build 256-token chunks across all 609 articles
        self.chunks: list[Chunk] = []
        self.art_to_chunks: dict[int, list[int]] = defaultdict(list)
        for art in articles:
            art_chunks = chunk_article(
                art.title,
                art.source,
                art.published_at,
                art.body,
                chunk_tokens=256,
                overlap_tokens=32,
            )
            for text, n_tok in art_chunks:
                c_idx = len(self.chunks)
                self.chunks.append(
                    Chunk(chunk_idx=c_idx, art_idx=art.idx, url=art.url, text=text, tokens=n_tok)
                )
                self.art_to_chunks[art.idx].append(c_idx)

        self.chunk_art_idxs = np.array([c.art_idx for c in self.chunks], dtype=np.int32)
        self.known_sources: set[str] = set(kg.source_to_articles.keys())

        # 2. Build vectorized sparse Okapi BM25 index over chunks (k1=1.5, b=0.75)
        self.vocab: dict[str, int] = {}
        self.bm25_idf: np.ndarray
        self.bm25_mat: csr_matrix
        self._build_sparse_bm25()

        # Per-query score caches so evaluating 11 methods reuses base signals instantly
        self._dense_cache: dict[str, np.ndarray] = {}
        self._bm25_cache: dict[str, np.ndarray] = {}
        self._kg_cache: dict[str, tuple[dict[int, float], dict]] = {}

        # 3. Load or compute dense embeddings for chunks and benchmark queries
        self.chunk_embs: np.ndarray
        self.query_embs_map: dict[str, np.ndarray] = {}
        self._load_or_build_embeddings(all_queries)

        # 4. Null-query early-exit classifier (fitted strictly on dev split!)
        self.null_clf: LogisticRegression | None = None
        self.null_threshold: float = 0.5

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _load_or_build_embeddings(self, all_queries: list[QueryItem]) -> None:
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        query_texts = [q.query for q in all_queries]

        if os.path.exists(self.cache_path):
            data = np.load(self.cache_path, allow_pickle=True)
            if int(data["num_chunks"]) == len(self.chunks) and int(data["num_queries"]) == len(
                query_texts
            ):
                self.chunk_embs = data["chunk_embs"].astype(np.float32)
                q_embs = data["query_embs"].astype(np.float32)
                for q_txt, emb in zip(query_texts, q_embs, strict=False):
                    self.query_embs_map[q_txt] = emb
                return

        t0 = time.time()
        model = self._get_model()
        print(f"[Engine] Encoding {len(self.chunks)} chunks with {self.model_name}...")
        chunk_texts = [c.text for c in self.chunks]
        self.chunk_embs = model.encode(
            chunk_texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        print(f"[Engine] Encoding {len(query_texts)} queries with {self.model_name}...")
        prefixed_queries = [_BGE_QUERY_PREFIX + qt for qt in query_texts]
        q_embs = model.encode(
            prefixed_queries,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        for q_txt, emb in zip(query_texts, q_embs, strict=False):
            self.query_embs_map[q_txt] = emb

        np.savez_compressed(
            self.cache_path,
            num_chunks=np.array(len(self.chunks)),
            num_queries=np.array(len(query_texts)),
            chunk_embs=self.chunk_embs,
            query_embs=q_embs,
        )
        print(f"[Engine] Saved embeddings cache ({time.time() - t0:.1f}s) -> {self.cache_path}")

    def encode_query(self, query: str) -> np.ndarray:
        if query in self.query_embs_map:
            return self.query_embs_map[query]
        model = self._get_model()
        emb = model.encode(
            [_BGE_QUERY_PREFIX + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)
        self.query_embs_map[query] = emb
        return emb

    def _build_sparse_bm25(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Exact Okapi BM25 stored as a sparse CSR matrix for ~500x faster scoring."""
        n_docs = len(self.chunks)
        doc_lens = np.zeros(n_docs, dtype=np.float32)
        rows: list[int] = []
        cols: list[int] = []
        tfs: list[float] = []
        df_counts: dict[int, int] = defaultdict(int)

        for d_i, ch in enumerate(self.chunks):
            toks = _tokenize_bm25(ch.text)
            doc_lens[d_i] = len(toks)
            counts: dict[int, int] = defaultdict(int)
            for t in toks:
                tid = self.vocab.get(t)
                if tid is None:
                    tid = len(self.vocab)
                    self.vocab[t] = tid
                counts[tid] += 1
            for tid, tf in counts.items():
                rows.append(d_i)
                cols.append(tid)
                tfs.append(float(tf))
                df_counts[tid] += 1

        avgdl = float(np.mean(doc_lens)) if n_docs > 0 else 1.0
        n_terms = len(self.vocab)
        idf = np.zeros(n_terms, dtype=np.float32)
        for tid, df in df_counts.items():
            # Standard Okapi BM25 IDF (with non-negative floor like rank_bm25)
            val = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            idf[tid] = float(max(0.0, val))

        rows_arr = np.array(rows, dtype=np.int32)
        cols_arr = np.array(cols, dtype=np.int32)
        tfs_arr = np.array(tfs, dtype=np.float32)
        norm = k1 * (1.0 - b + b * (doc_lens[rows_arr] / max(1e-6, avgdl)))
        weights = idf[cols_arr] * (tfs_arr * (k1 + 1.0)) / (tfs_arr + norm)

        self.bm25_idf = idf
        self.bm25_mat = csr_matrix(
            (weights, (rows_arr, cols_arr)), shape=(n_docs, n_terms), dtype=np.float32
        )

    # -----------------------------------------------------------------------
    # Primitive Scoring Signals
    # -----------------------------------------------------------------------
    def score_dense_chunks(self, query: str) -> np.ndarray:
        cached = self._dense_cache.get(query)
        if cached is not None:
            return cached
        q_emb = self.encode_query(query)
        sc = self.chunk_embs @ q_emb  # (num_chunks,)
        self._dense_cache[query] = sc
        return sc

    def score_bm25_chunks(self, query: str) -> np.ndarray:
        cached = self._bm25_cache.get(query)
        if cached is not None:
            return cached
        q_toks = _tokenize_bm25(query)
        q_cols = [self.vocab[t] for t in q_toks if t in self.vocab]
        if not q_cols:
            sc = np.zeros(len(self.chunks), dtype=np.float32)
        else:
            q_vec = np.zeros(len(self.vocab), dtype=np.float32)
            for cid in q_cols:
                q_vec[cid] += 1.0
            sc = np.asarray(self.bm25_mat @ q_vec, dtype=np.float32)
        self._bm25_cache[query] = sc
        return sc

    def _aggregate_chunk_scores_to_articles(
        self, chunk_scores: np.ndarray
    ) -> tuple[dict[int, float], dict[int, int]]:
        """
        Aggregate chunk scores to article level: max chunk score per article,
        plus track best chunk_idx per article.
        """
        art_best_score: dict[int, float] = {}
        art_best_chunk: dict[int, int] = {}
        # Fast top-120 chunks is plenty to cover all relevant articles
        top_n = min(120, len(chunk_scores))
        top_idxs = np.argpartition(chunk_scores, -top_n)[-top_n:]
        for c_idx in top_idxs:
            c_idx_i = int(c_idx)
            sc = float(chunk_scores[c_idx_i])
            a_idx = int(self.chunk_art_idxs[c_idx_i])
            if a_idx not in art_best_score or sc > art_best_score[a_idx]:
                art_best_score[a_idx] = sc
                art_best_chunk[a_idx] = c_idx_i
        return art_best_score, art_best_chunk

    def score_graph_articles(self, query: str) -> tuple[dict[int, float], dict]:
        """
        Multi-hop Knowledge Graph scoring:
        1. Extract entities, sources, and dates from query
        2. Hop-1: Entity -> Article (TF-IDF * IDF)
        3. Hop-2: Entity -> CO_OCCURS -> Neighbor Entity -> Article (damped)
        4. Metadata boost: PUBLISHED_BY (Source) + PUBLISHED_ON (Date +/- 1 day)
        5. Temporal propagation: TEMPORAL_NEXT edges from top-matched articles
        """
        cached = self._kg_cache.get(query)
        if cached is not None:
            return cached
        raw_ents = extract_entities_from_text(query)
        linked_ents: list[str] = []
        seen_e: set[str] = set()
        for re_ent in raw_ents:
            canon = self.kg.resolve_entity(re_ent)
            if canon and canon not in seen_e:
                seen_e.add(canon)
                linked_ents.append(canon)

        mentioned_sources = extract_sources_from_query(query, self.known_sources)
        in_corpus_sources = [s for s in mentioned_sources if s in self.kg.source_to_articles]
        ooc_sources = [s for s in mentioned_sources if s not in self.kg.source_to_articles]
        mentioned_dates = extract_dates(query)

        # Remove source names from entity scoring so source doesn't double-count as entity
        src_lows = {s.lower() for s in mentioned_sources}
        content_ents = [e for e in linked_ents if e.lower() not in src_lows]
        if not content_ents:
            content_ents = linked_ents

        art_scores: dict[int, float] = defaultdict(float)

        # Hop 1: Direct entity mentions
        for ent in content_ents:
            idf = self.kg.entity_idf.get(ent, 1.0)
            for a_idx, w in self.kg.entity_to_articles.get(ent, {}).items():
                art_scores[a_idx] += w * idf

        # Hop 2: 2-hop CO_OCCURS entity expansion (damped by 0.22)
        if content_ents:
            G = self.kg.graph
            neighbor_boost: dict[str, float] = defaultdict(float)
            for ent in content_ents:
                node = f"ent::{ent}"
                if not G.has_node(node):
                    continue
                ent_idf = self.kg.entity_idf.get(ent, 1.0)
                for nbr in G.neighbors(node):
                    if nbr.startswith("ent::"):
                        nbr_ent = nbr[5:]
                        if nbr_ent not in seen_e:
                            edge_w = G[node][nbr].get("weight", 1.0)
                            neighbor_boost[nbr_ent] += min(edge_w, 5.0) * ent_idf

            # Take top-12 expanded neighbor entities
            top_nbrs = sorted(neighbor_boost.items(), key=lambda x: x[1], reverse=True)[:12]
            for nbr_ent, n_w in top_nbrs:
                nbr_idf = self.kg.entity_idf.get(nbr_ent, 1.0)
                for a_idx, a_w in self.kg.entity_to_articles.get(nbr_ent, {}).items():
                    art_scores[a_idx] += 0.15 * (n_w / 10.0) * a_w * (nbr_idf / 5.0)

        # Source constraint / boost (crucial for comparison & inference queries!)
        for src in in_corpus_sources:
            src_arts = self.kg.source_to_articles.get(src, set())
            for a_idx in src_arts:
                if a_idx in art_scores:
                    art_scores[a_idx] *= 1.45
                    art_scores[a_idx] += 2.5
                else:
                    art_scores[a_idx] += 0.8

        # Date boost (+/- 1 day tolerance for UTC vs local publish times)
        matched_date_arts: set[int] = set()
        for d_str in mentioned_dates:
            try:
                dt = datetime.strptime(d_str, "%Y-%m-%d")
                candidates = [
                    (dt + timedelta(days=delta)).strftime("%Y-%m-%d") for delta in (-1, 0, 1)
                ]
            except ValueError:
                candidates = [d_str]
            for cand in candidates:
                for a_idx in self.kg.date_to_articles.get(cand, set()):
                    matched_date_arts.add(a_idx)
                    if a_idx in art_scores:
                        art_scores[a_idx] *= 1.6
                        art_scores[a_idx] += 4.0
                    else:
                        art_scores[a_idx] += 1.2

        # Temporal-next edge propagation from top-5 seed articles
        if art_scores:
            top_seeds = sorted(art_scores.items(), key=lambda x: x[1], reverse=True)[:5]
            G = self.kg.graph
            for seed_art, seed_sc in top_seeds:
                a_node = f"art::{seed_art}"
                if not G.has_node(a_node):
                    continue
                for nbr in G.neighbors(a_node):
                    if nbr.startswith("art::"):
                        nbr_art = int(nbr[5:])
                        if nbr_art != seed_art:
                            shared_e = G[a_node][nbr].get("shared_entity", "")
                            # Stronger temporal jump if shared entity is in query
                            mult = 0.25 if shared_e in seen_e else 0.08
                            art_scores[nbr_art] += mult * seed_sc

        # Compute entity coverage ratio for null-query detection
        non_src_raw = [e for e in raw_ents if e.lower() not in src_lows]
        ent_cov = len(content_ents) / max(1, len(set(non_src_raw))) if non_src_raw else 0.0

        info = {
            "raw_entities": list(dict.fromkeys(raw_ents)),
            "linked_entities": linked_ents,
            "content_entities": content_ents,
            "in_corpus_sources": in_corpus_sources,
            "ooc_sources": ooc_sources,
            "mentioned_dates": mentioned_dates,
            "entity_coverage": round(ent_cov, 4),
            "max_kg_score": max(art_scores.values()) if art_scores else 0.0,
        }
        res = (dict(art_scores), info)
        self._kg_cache[query] = res
        return res

    # -----------------------------------------------------------------------
    # Null-Query Early-Exit Calibration (strictly on dev split!)
    # -----------------------------------------------------------------------
    def _extract_null_features(
        self,
        dense_scores: np.ndarray,
        bm25_scores: np.ndarray,
        kg_info: dict,
    ) -> np.ndarray:
        top2_dense = np.sort(dense_scores)[-2:]
        max_dense = float(top2_dense[-1])
        mean_top2_dense = float(np.mean(top2_dense))
        max_bm25 = float(np.max(bm25_scores))
        kg_cov = float(kg_info["entity_coverage"])
        has_ooc_src = 1.0 if len(kg_info["ooc_sources"]) > 0 else 0.0
        n_linked_ents = float(min(len(kg_info["content_entities"]), 10))
        max_kg = float(np.log1p(kg_info["max_kg_score"]))
        return np.array(
            [max_dense, mean_top2_dense, max_bm25, kg_cov, has_ooc_src, n_linked_ents, max_kg],
            dtype=np.float64,
        )

    def fit_null_classifier(
        self, dev_queries: list[QueryItem], target_precision: float = 0.90
    ) -> dict:
        """
        Fit a lightweight Logistic Regression on the dev split to detect null_query
        for 0-token early exit, calibrating threshold for high precision (low false abstention).
        """
        X = []
        y = []
        for q in dev_queries:
            d_sc = self.score_dense_chunks(q.query)
            b_sc = self.score_bm25_chunks(q.query)
            _, kg_info = self.score_graph_articles(q.query)
            X.append(self._extract_null_features(d_sc, b_sc, kg_info))
            y.append(1 if q.question_type == "null_query" else 0)

        X_arr = np.vstack(X)
        y_arr = np.array(y, dtype=np.int32)

        clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
        clf.fit(X_arr, y_arr)
        probs = clf.predict_proba(X_arr)[:, 1]

        # Choose threshold maximizing F1 while keeping false-abstention rate on answerable <= 3%
        best_th = 0.70
        best_f1 = -1.0
        for th in np.linspace(0.30, 0.95, 66):
            preds = (probs >= th).astype(np.int32)
            tp = int(np.sum((preds == 1) & (y_arr == 1)))
            fp = int(np.sum((preds == 1) & (y_arr == 0)))
            fn = int(np.sum((preds == 0) & (y_arr == 1)))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            false_abst = fp / max(1, int(np.sum(y_arr == 0)))
            if prec >= target_precision and false_abst <= 0.03 and f1 > best_f1:
                best_f1 = f1
                best_th = float(th)

        self.null_clf = clf
        self.null_threshold = best_th
        return {
            "dev_size": len(dev_queries),
            "threshold": round(best_th, 4),
            "dev_f1_at_threshold": round(best_f1, 4),
        }

    def predict_null_prob(
        self, dense_scores: np.ndarray, bm25_scores: np.ndarray, kg_info: dict
    ) -> float:
        if self.null_clf is None:
            return 0.0
        feat = self._extract_null_features(dense_scores, bm25_scores, kg_info).reshape(1, -1)
        return float(self.null_clf.predict_proba(feat)[0, 1])

    # -----------------------------------------------------------------------
    # Context Compression: Subgraph-Guided Sentence Pruning + Community Summary
    # -----------------------------------------------------------------------
    def build_pruned_context(
        self,
        query: str,
        art_idxs: list[int],
        linked_entities: list[str],
        max_tokens: int = 600,
        sents_per_article: int = 2,
        include_community_summary: bool = True,
        best_chunks_map: dict[int, int] | None = None,
    ) -> tuple[str, int]:
        """
        Compress retrieved articles into high-density evidence snippets:
        - Compact header: [Source | Date] Title
        - Top-m sentences scored by (entity hits from KG + lexical overlap with query)
        - Optional 1 compact Community Summary for global graph context
        - Strictly bounded by max_tokens (cl100k_base)
        """
        q_words = set(_tokenize_bm25(query)) - {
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
            "both",
            "article",
            "report",
            "does",
            "did",
            "who",
            "what",
            "which",
            "when",
            "where",
            "how",
            "after",
            "before",
            "between",
        }

        blocks: list[str] = []
        used_tokens = 0

        # Optional compact community summary (~50-70 tokens) if budget allows
        if include_community_summary and linked_entities and max_tokens >= 500:
            comm_votes: dict[int, float] = defaultdict(float)
            for ent in linked_entities:
                cid = self.kg.entity_to_community.get(ent)
                if cid is not None and cid in self.kg.communities:
                    comm_votes[cid] += self.kg.entity_idf.get(ent, 1.0)
            if comm_votes:
                top_cid = max(comm_votes.items(), key=lambda x: x[1])[0]
                comm_sum = self.kg.communities[top_cid]["summary"]
                c_toks = count_tokens(comm_sum)
                if c_toks <= int(max_tokens * 0.18):
                    blocks.append(comm_sum)
                    used_tokens += c_toks

        # Allocate remaining token budget across selected articles
        n_arts = max(1, len(art_idxs))
        for rank, a_idx in enumerate(art_idxs):
            remaining = max_tokens - used_tokens
            if remaining < 35:
                break
            art = self.articles[a_idx]
            sents = self.kg.article_sentences[a_idx]  # sents[0] is title

            # Score each body sentence (idx >= 1) by KG entity hits + query overlap
            ent_sent_boost: dict[int, float] = defaultdict(float)
            for ent in linked_entities:
                for s_i in self.kg.entity_article_sents.get((ent, a_idx), []):
                    if s_i > 0:
                        ent_sent_boost[s_i] += self.kg.entity_idf.get(ent, 1.0)

            best_chunk_text = ""
            if best_chunks_map and a_idx in best_chunks_map:
                best_chunk_text = self.chunks[best_chunks_map[a_idx]].text.lower()

            scored_sents: list[tuple[float, int]] = []
            for s_i in range(1, len(sents)):
                s_words = set(_tokenize_bm25(sents[s_i]))
                overlap = len(q_words & s_words) / max(1.0, len(q_words) ** 0.6)
                sc = overlap * 3.0 + ent_sent_boost.get(s_i, 0.0) * 0.45
                # Strong fidelity boost if sentence lies inside the highest-scoring chunk
                if (
                    best_chunk_text
                    and len(sents[s_i]) >= 25
                    and sents[s_i][:45].lower() in best_chunk_text
                ):
                    sc += 1.25
                if s_i <= 4:
                    sc += 0.15
                scored_sents.append((sc, s_i))

            scored_sents.sort(reverse=True)
            chosen_idxs = sorted([s_i for _, s_i in scored_sents[:sents_per_article]])
            snippet = " ".join(sents[s_i] for s_i in chosen_idxs)
            block = f"[{art.source} | {art.date_str}] {art.title}: {snippet}"

            # Per-article token cap so early articles don't starve later hops!
            per_art_cap = max(65, int(remaining / max(1, n_arts - rank)) + 20)
            block = truncate_to_tokens(block, min(remaining, per_art_cap))
            b_toks = count_tokens(block)
            if b_toks > 0:
                blocks.append(block)
                used_tokens += b_toks

        full_ctx = "\n".join(blocks)
        return full_ctx, count_tokens(full_ctx)

    # -----------------------------------------------------------------------
    # Unified Retrieval Entrypoint for All 11 Experimental Configurations
    # -----------------------------------------------------------------------
    def retrieve(self, query: str, method: str) -> RetrievalResult:
        """
        Supported methods:
        - VectorRAG-Chunk-k10
        - VectorRAG-Chunk-k5
        - BM25-Chunk-k10
        - BM25-Chunk-k5
        - GraphRAG-Pure-k5
        - GraphRAG-Pruned-k5
        - Hybrid-Vec+BM25-k5
        - Hybrid-GraphRAG-k5
        - Hybrid-GraphRAG-Opt-1000
        - Hybrid-GraphRAG-Opt-600
        - Hybrid-GraphRAG-Opt-350
        """
        # 1. Pure Chunk Baselines (Standard Vector RAG / BM25)
        if method in ("VectorRAG-Chunk-k10", "VectorRAG-Chunk-k5"):
            k = 10 if method.endswith("k10") else 5
            scores = self.score_dense_chunks(query)
            top_c = np.argsort(scores)[::-1][:k]
            return self._pack_chunk_result(top_c)

        if method in ("BM25-Chunk-k10", "BM25-Chunk-k5"):
            k = 10 if method.endswith("k10") else 5
            scores = self.score_bm25_chunks(query)
            top_c = np.argsort(scores)[::-1][:k]
            return self._pack_chunk_result(top_c)

        # 2. Pure GraphRAG (No dense vectors, no BM25!)
        if method in ("GraphRAG-Pure-k5", "GraphRAG-Pruned-k5"):
            kg_scores, kg_info = self.score_graph_articles(query)
            ranked_arts = [
                a for a, _ in sorted(kg_scores.items(), key=lambda x: x[1], reverse=True)[:5]
            ]
            urls = [self.articles[a].url for a in ranked_arts]
            if method == "GraphRAG-Pure-k5":
                # Pick first chunk of each retrieved article (standard chunk size ~256 tok)
                chunks_txt = [self.chunks[self.art_to_chunks[a][0]].text for a in ranked_arts]
                ctx = "\n\n".join(chunks_txt)
                return RetrievalResult(
                    urls, ranked_arts, ctx, count_tokens(ctx), debug_info=kg_info
                )
            else:
                ctx, n_tok = self.build_pruned_context(
                    query,
                    ranked_arts,
                    kg_info["linked_entities"],
                    max_tokens=500,
                    sents_per_article=2,
                    include_community_summary=True,
                )
                return RetrievalResult(urls, ranked_arts, ctx, n_tok, debug_info=kg_info)

        # 3. Hybrid Methods (compute Dense + BM25, and optionally Graph)
        dense_scores = self.score_dense_chunks(query)
        bm25_scores = self.score_bm25_chunks(query)
        dense_art, dense_best_chunk = self._aggregate_chunk_scores_to_articles(dense_scores)
        bm25_art, bm25_best_chunk = self._aggregate_chunk_scores_to_articles(bm25_scores)

        if method == "Hybrid-Vec+BM25-k5":
            fused = self._rrf_fuse([dense_art, bm25_art], weights=[1.0, 0.85], rrf_k=40)
            ranked_arts = [
                a for a, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[:5]
            ]
            return self._pack_article_best_chunks(ranked_arts, dense_best_chunk, bm25_best_chunk)

        # Hybrid GraphRAG (Graph + Dense + BM25)
        kg_scores, kg_info = self.score_graph_articles(query)
        null_prob = self.predict_null_prob(dense_scores, bm25_scores, kg_info)

        # Calibrated RRF fusion: Dense (1.0) + BM25 (0.95) + Knowledge Graph (0.35)
        fused = self._rrf_fuse(
            [dense_art, bm25_art, kg_scores],
            weights=[1.0, 0.95, 0.35],
            rrf_k=40,
        )

        # Source-diversity boost for multi-source comparison queries:
        # keep Rank #1 intact (preserves MRR) and ensure 2nd named source appears in top-3!
        ranked_arts_all = [a for a, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
        if len(kg_info["in_corpus_sources"]) >= 2:
            ranked_arts_all = self._ensure_source_coverage(
                ranked_arts_all, kg_info["in_corpus_sources"]
            )

        if method == "Hybrid-GraphRAG-k5":
            ranked_arts = ranked_arts_all[:5]
            return self._pack_article_best_chunks(
                ranked_arts, dense_best_chunk, bm25_best_chunk, debug_info=kg_info
            )

        # Flagship Optimized Hybrid GraphRAG variants (with Null-Query Early Exit & Token Budgets!)
        if method.startswith("Hybrid-GraphRAG-Opt-"):
            budget = int(method.split("-")[-1])
            # Early Exit on null_query -> 0 context tokens!
            if null_prob >= self.null_threshold:
                return RetrievalResult(
                    retrieved_urls=[],
                    retrieved_art_idxs=[],
                    context_text="",
                    context_tokens=0,
                    abstained=True,
                    null_prob=null_prob,
                    debug_info=kg_info,
                )

            if budget >= 1000:
                k_arts, sents_per_art, use_comm = 7, 3, True
            elif budget >= 550:
                k_arts, sents_per_art, use_comm = 5, 2, True
            else:
                k_arts, sents_per_art, use_comm = 5, 1, False

            ranked_arts = ranked_arts_all[:k_arts]
            urls = [self.articles[a].url for a in ranked_arts]
            merged_best_chunks = {**bm25_best_chunk, **dense_best_chunk}
            ctx, n_tok = self.build_pruned_context(
                query,
                ranked_arts,
                kg_info["linked_entities"],
                max_tokens=budget,
                sents_per_article=sents_per_art,
                include_community_summary=use_comm,
                best_chunks_map=merged_best_chunks,
            )
            return RetrievalResult(
                retrieved_urls=urls,
                retrieved_art_idxs=ranked_arts,
                context_text=ctx,
                context_tokens=n_tok,
                abstained=False,
                null_prob=null_prob,
                debug_info=kg_info,
            )

        raise ValueError(f"Unknown retrieval method: {method}")

    @staticmethod
    def _rrf_fuse(
        score_dicts: list[dict[int, float]],
        weights: list[float],
        rrf_k: int = 40,
    ) -> dict[int, float]:
        fused: dict[int, float] = defaultdict(float)
        for sd, w in zip(score_dicts, weights, strict=False):
            if not sd:
                continue
            ranked = sorted(sd.items(), key=lambda x: x[1], reverse=True)[:50]
            for rank, (a_idx, _) in enumerate(ranked, start=1):
                fused[a_idx] += w / (rrf_k + rank)
        return dict(fused)

    def _ensure_source_coverage(
        self, ranked_arts: list[int], target_sources: list[str]
    ) -> list[int]:
        """Keep Rank #1 intact (preserves MRR) while ensuring each named source is in top-3."""
        if not ranked_arts:
            return ranked_arts
        top1 = ranked_arts[0]
        promoted: list[int] = [top1]
        seen: set[int] = {top1}
        for src in target_sources[:2]:
            src_set = self.kg.source_to_articles.get(src, set())
            if top1 in src_set:
                continue
            for a in ranked_arts[1:15]:
                if a in src_set and a not in seen:
                    promoted.append(a)
                    seen.add(a)
                    break
        rest = [a for a in ranked_arts if a not in seen]
        return promoted + rest

    def _pack_chunk_result(self, chunk_idxs: np.ndarray) -> RetrievalResult:
        texts = [self.chunks[int(c)].text for c in chunk_idxs]
        # Preserve ranked unique article URLs for fair Recall@k / MRR evaluation
        urls: list[str] = []
        art_idxs: list[int] = []
        seen_a: set[int] = set()
        for c in chunk_idxs:
            ch = self.chunks[int(c)]
            if ch.art_idx not in seen_a:
                seen_a.add(ch.art_idx)
                urls.append(ch.url)
                art_idxs.append(ch.art_idx)
        ctx = "\n\n".join(texts)
        return RetrievalResult(urls, art_idxs, ctx, count_tokens(ctx))

    def _pack_article_best_chunks(
        self,
        art_idxs: list[int],
        dense_best_chunk: dict[int, int],
        bm25_best_chunk: dict[int, int],
        debug_info: dict | None = None,
    ) -> RetrievalResult:
        texts = []
        urls = []
        for a in art_idxs:
            urls.append(self.articles[a].url)
            c_idx = dense_best_chunk.get(a, bm25_best_chunk.get(a, self.art_to_chunks[a][0]))
            texts.append(self.chunks[c_idx].text)
        ctx = "\n\n".join(texts)
        return RetrievalResult(urls, art_idxs, ctx, count_tokens(ctx), debug_info=debug_info or {})
