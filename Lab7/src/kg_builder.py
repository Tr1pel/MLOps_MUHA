"""
Knowledge Graph Builder for yixuantt/MultiHopRAG (609 news articles).

Builds a heterogeneous Knowledge Graph with:
- Article nodes (609)
- Source nodes (normalized canonical news outlets + aliases)
- Date nodes (YYYY-MM-DD publication dates)
- Entity nodes (extracted via fast local NER, deduplicated & IDF-pruned -> 0 LLM API tokens!)
- Edges:
    - Article --[PUBLISHED_BY]--> Source
    - Article --[PUBLISHED_ON]--> Date
    - Article --[MENTIONS {tf, tfidf, title_hit}]--> Entity
    - Entity  --[CO_OCCURS {weight, shared_articles}]--> Entity
    - Article --[TEMPORAL_NEXT {entity, delta_days}]--> Article
- Communities (Louvain on Entity co-occurrence graph) + Extractive Community Summaries
- Persistence: GraphML (standard graph format) + JSON metadata & indexing token accounting
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import networkx as nx

from src.data_loader import Article
from src.tokenizer_utils import count_tokens, split_sentences

# ---------------------------------------------------------------------------
# Stop-entities & boilerplate filters (reduces graph noise & saves tokens)
# ---------------------------------------------------------------------------
STOP_ENTITIES: set[str] = {
    "The",
    "This",
    "That",
    "These",
    "Those",
    "There",
    "Here",
    "When",
    "Where",
    "What",
    "Which",
    "While",
    "After",
    "Before",
    "Since",
    "Until",
    "Because",
    "Although",
    "Though",
    "However",
    "Moreover",
    "Furthermore",
    "Meanwhile",
    "Instead",
    "Still",
    "Also",
    "Even",
    "Just",
    "Only",
    "First",
    "Second",
    "Third",
    "Last",
    "Next",
    "New",
    "Many",
    "Some",
    "Most",
    "More",
    "Much",
    "All",
    "Both",
    "Each",
    "Every",
    "Other",
    "Another",
    "Such",
    "Same",
    "According",
    "Based",
    "During",
    "Under",
    "Over",
    "Into",
    "From",
    "With",
    "Without",
    "About",
    "Above",
    "Below",
    "Between",
    "Through",
    "Against",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Sept",
    "Oct",
    "Nov",
    "Dec",
    "Table",
    "Table of Contents",
    "Read More",
    "Related",
    "Photo",
    "Image",
    "Getty",
    "Getty Images",
    "Associated Press",
    "Reuters",
    "Credit",
    "Source",
    "Subscribe",
    "Sign Up",
    "Share",
    "Click",
    "Watch",
    "Listen",
    "Update",
    "Updated",
    "Published",
    "Editor",
    "Note",
    "Disclaimer",
    "Advertisement",
    "Yes",
    "No",
    "Not",
    "But",
    "And",
    "For",
    "Nor",
    "Yet",
    "So",
    "If",
    "As",
    "He",
    "She",
    "It",
    "They",
    "We",
    "You",
    "His",
    "Her",
    "Its",
    "Their",
    "Our",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "A",
    "An",
    "In",
    "On",
    "At",
    "To",
    "Of",
    "By",
    "Or",
    "Be",
    "Is",
    "Are",
    "Was",
    "Were",
    "Who",
    "Why",
    "How",
    "Does",
    "Did",
    "Do",
    "Has",
    "Have",
    "Had",
    "Can",
    "Could",
    "Would",
    "Should",
    "Will",
    "Might",
    "Must",
    "Article",
    "Report",
    "News",
    "Story",
    "Post",
    "Video",
    "Game",
    "Games",
    "Team",
    "Teams",
    "Season",
    "Year",
    "Years",
    "Month",
    "Week",
    "Day",
    "Days",
    "Time",
    "People",
    "Company",
    "Companies",
    "World",
    "State",
    "City",
    "Country",
    "Now",
    "Then",
    "Despite",
    "Read",
    "My",
    "Your",
    "Well",
    "Look",
    "See",
    "Get",
    "Make",
    "Take",
    "Good",
    "Best",
    "Top",
    "Big",
    "High",
    "Great",
    "Like",
    "Back",
    "Today",
    "Yesterday",
    "Tomorrow",
    "Tonight",
    "Ultimately",
    "Finally",
    "Actually",
    "Recently",
    "Currently",
    "Previously",
    "Originally",
    "Earlier",
    "Later",
    "Plus",
    "Check",
    "Follow",
    "Continue",
    "View",
    "Full",
    "List",
    "Guide",
    "Review",
    "Deals",
    "Sale",
    "Price",
    "Buy",
    "Shop",
    "Save",
    "Free",
    "Live",
    "Show",
    "Play",
    "Work",
    "Home",
    "Life",
    "Part",
    "Way",
    "Around",
    "Beyond",
    "Across",
    "Inside",
    "Outside",
    "Within",
    "Toward",
    "Towards",
    "Among",
    "Along",
    "Upon",
    "Per",
    "Via",
}

_CONTRACTION_RE = re.compile(
    r"(?:'|\u2019)(?:m|ve|re|ll|d|t|s)\b|^(?:I|We|You|They|He|She|It|That|There|Here|What|Who|Where|When|How|Let|Don|Doesn|Didn|Won|Wouldn|Can|Couldn|Shouldn|Isn|Aren|Wasn|Weren|Hasn|Haven|Hadn)(?:'|\u2019)",
    re.IGNORECASE,
)

# Canonical source aliases so queries naming "Fox News", "CNBC", "CBS Sports", etc.
# match corpus sources like "FOX News - Lifestyle", "Cnbc | World Business News Leader".
SOURCE_ALIAS_RULES: list[tuple[str, str]] = [
    ("fox news", "Fox News"),
    ("the independent", "The Independent"),
    ("cnbc", "CNBC"),
    ("cbssports", "CBS Sports"),
    ("cbs sports", "CBS Sports"),
    ("the roar", "The Roar"),
    ("live science", "Live Science"),
    ("sporting news", "Sporting News"),
    ("techcrunch", "TechCrunch"),
    ("the verge", "The Verge"),
    ("polygon", "Polygon"),
    ("the guardian", "The Guardian"),
    ("fortune", "Fortune"),
    ("engadget", "Engadget"),
    ("essentially sports", "Essentially Sports"),
    ("the age", "The Age"),
    ("sydney morning herald", "The Sydney Morning Herald"),
    ("music business worldwide", "Music Business Worldwide"),
    ("new york times", "The New York Times"),
    ("yardbarker", "Yardbarker"),
    ("mashable", "Mashable"),
    ("hacker news", "Hacker News"),
    ("business insider", "Business Insider"),
    ("bleacher report", "Bleacher Report"),
    ("espn", "ESPN"),
    ("bbc", "BBC"),
    ("reuters", "Reuters"),
    ("wired", "Wired"),
    ("ars technica", "Ars Technica"),
    ("bloomberg", "Bloomberg"),
    ("forbes", "Forbes"),
    ("washington post", "The Washington Post"),
    ("wall street journal", "The Wall Street Journal"),
    ("sky sports", "Sky Sports"),
    ("goal.com", "Goal"),
    ("talksport", "talkSPORT"),
    ("yahoo", "Yahoo"),
    ("abc news", "ABC News"),
    ("nbc", "NBC"),
    ("cnn", "CNN"),
    ("npr", "NPR"),
    ("time", "Time"),
    ("variety", "Variety"),
    ("hollywood reporter", "The Hollywood Reporter"),
    ("deadline", "Deadline"),
    ("ign", "IGN"),
    ("kotaku", "Kotaku"),
    ("eurogamer", "Eurogamer"),
    ("pc gamer", "PC Gamer"),
    ("gamespot", "GameSpot"),
    ("screen rant", "Screen Rant"),
    ("collider", "Collider"),
    ("rolling stone", "Rolling Stone"),
    ("pitchfork", "Pitchfork"),
    ("billboard", "Billboard"),
    ("nme", "NME"),
]

# Regex for capitalized entity phrases (people, orgs, products, events) and acronyms
_ENTITY_PHRASE_RE = re.compile(
    r"\b("
    r"(?:[A-Z][a-zA-Z0-9'\-\u2019]+|[A-Z]{2,}(?:&[A-Z]+)?)"
    r"(?:\s+(?:(?:of|the|and|&|for|in|on|at|to|de|van|von|al)\s+)?(?:[A-Z][a-zA-Z0-9'\-\u2019]+|[A-Z]{2,}|[0-9]{1,4}))*"
    r")\b"
)

# Regex for explicit dates in queries and articles: e.g. "October 7, 2023", "Sept. 28, 2023", "2023-10-07"
_MONTH_MAP = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_DATE_MDY_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?\b",
    re.IGNORECASE,
)
_DATE_ISO_RE = re.compile(r"\b(202[0-9])-(\d{2})-(\d{2})\b")


def canonicalize_source(raw_source: str) -> str:
    """Map raw corpus source name to canonical outlet name."""
    s = (raw_source or "").strip()
    low = s.lower()
    for substr, canon in SOURCE_ALIAS_RULES:
        if substr in low:
            return canon
    # Strip trailing category suffixes like " - Sports" or " | News"
    s = re.split(r"\s+[\-|]\s+", s)[0].strip()
    return s or "Unknown"


def extract_dates(text: str, default_year: int = 2023) -> list[str]:
    """Extract normalized YYYY-MM-DD dates from text."""
    found: list[str] = []
    seen: set[str] = set()
    for m in _DATE_ISO_RE.finditer(text):
        d = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if d not in seen:
            seen.add(d)
            found.append(d)
    for m in _DATE_MDY_RE.finditer(text):
        mon = _MONTH_MAP.get(m.group(1).lower().rstrip("."))
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else default_year
        if mon and 1 <= day <= 31:
            d = f"{year:04d}-{mon:02d}-{day:02d}"
            if d not in seen:
                seen.add(d)
                found.append(d)
    return found


def clean_entity(raw: str) -> str | None:
    """Normalize and filter raw entity mention."""
    s = raw.strip()
    # Strip possessive suffixes
    s = re.sub(r"['\u2019]s$", "", s).strip()
    s = s.strip(".,;:!?()[]\"'\u2018\u2019\u201c\u201d-–—")
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    if len(s) < 2 or len(s) > 65:
        return None
    if s.isdigit():
        return None
    if _CONTRACTION_RE.search(s):
        return None
    # Reject entities with too many words (>6) — usually noisy headlines
    words = s.split()
    if len(words) > 6:
        return None
    # Strip leading "The " only if multi-word and not a known publication/title
    if s in STOP_ENTITIES:
        return None
    if len(words) == 1 and words[0] in STOP_ENTITIES:
        return None
    # Strip leading stop-word if it's sentence-initial artifact like "According to Apple" -> "Apple"
    if len(words) > 1 and words[0] in {
        "According",
        "However",
        "Meanwhile",
        "Although",
        "Because",
        "When",
        "Where",
        "While",
        "After",
        "Before",
        "Since",
        "During",
        "Under",
        "Over",
        "In",
        "On",
        "At",
        "By",
        "For",
        "From",
        "With",
        "Without",
        "About",
        "Between",
        "Through",
        "Against",
        "This",
        "That",
        "These",
        "Those",
        "Its",
        "Their",
        "His",
        "Her",
        "Our",
        "If",
        "But",
        "And",
        "Or",
        "So",
        "Yet",
        "Still",
        "Also",
        "Even",
    }:
        s = " ".join(words[1:]).strip()
        if not s or s in STOP_ENTITIES or len(s) < 2:
            return None
    # Normalize common acronyms
    if s in {"U.S.", "U.S", "USA"}:
        return "US"
    if s in {"U.K.", "U.K"}:
        return "UK"
    return s


def extract_entities_from_text(text: str) -> list[str]:
    """Extract cleaned entity mentions from a piece of text."""
    out: list[str] = []
    for m in _ENTITY_PHRASE_RE.finditer(text):
        ent = clean_entity(m.group(1))
        if ent:
            out.append(ent)
    return out


def extract_sources_from_query(query: str, known_sources: set[str]) -> list[str]:
    """Detect news source names mentioned in a query (both in-corpus and out-of-corpus)."""
    q_low = query.lower()
    matched: list[str] = []
    seen: set[str] = set()
    # Check canonical rules
    for substr, canon in SOURCE_ALIAS_RULES:
        if re.search(r"\b" + re.escape(substr) + r"\b", q_low):
            if canon not in seen:
                seen.add(canon)
                matched.append(canon)
    # Check exact known corpus sources
    for ks in known_sources:
        if ks not in seen and len(ks) >= 3:
            if re.search(r"\b" + re.escape(ks.lower()) + r"\b", q_low):
                seen.add(ks)
                matched.append(ks)
    return matched


@dataclass
class KnowledgeGraphIndex:
    """In-memory + serializable Knowledge Graph index for MultiHopRAG."""

    graph: nx.Graph
    articles: list[Article]
    article_sentences: list[list[str]]
    entity_to_articles: dict[str, dict[int, float]]  # entity -> {art_idx: tfidf_weight}
    article_to_entities: dict[int, dict[str, float]]  # art_idx -> {entity: tfidf_weight}
    entity_article_sents: dict[tuple[str, int], list[int]]  # (entity, art_idx) -> [sent_idx]
    source_to_articles: dict[str, set[int]]
    date_to_articles: dict[str, set[int]]
    alias_map: dict[str, str]  # lower_alias -> canonical_entity
    entity_idf: dict[str, float]
    communities: dict[int, dict]  # comm_id -> {entities, summary, summary_tokens, articles}
    entity_to_community: dict[str, int]
    stats: dict = field(default_factory=dict)

    def resolve_entity(self, raw_ent: str) -> str | None:
        """Resolve a raw query entity string to a canonical KG entity node."""
        cleaned = clean_entity(raw_ent)
        if not cleaned:
            return None
        low = cleaned.lower()
        if low in self.alias_map:
            return self.alias_map[low]
        # Try stripping leading "the "
        if low.startswith("the ") and low[4:] in self.alias_map:
            return self.alias_map[low[4:]]
        return None


def build_knowledge_graph(
    articles: list[Article],
    artifacts_dir: str = "artifacts",
    min_doc_freq: int = 1,
    max_doc_freq_ratio: float = 0.40,
    max_cooccur_neighbors: int = 15,
) -> KnowledgeGraphIndex:
    """
    Construct the Knowledge Graph from the 609 MultiHopRAG articles with:
    1. Fast local NER (0 LLM API tokens!)
    2. Local & global entity deduplication (surname/case/alias merging)
    3. IDF-based node pruning & top-K co-occurrence edge pruning
    4. Temporal NEXT edges connecting chronological articles per entity
    5. Louvain community detection + compact extractive community summaries
    6. GraphML + JSON serialization
    """
    t0 = time.time()
    n_docs = len(articles)

    # Exact corpus token accounting
    total_corpus_tokens = 0
    article_token_counts: list[int] = []
    article_sentences: list[list[str]] = []

    raw_ent_counts_per_doc: list[Counter] = []
    raw_ent_sents_per_doc: list[dict[str, list[int]]] = []
    title_ents_per_doc: list[set[str]] = []
    raw_unique_entities: set[str] = set()
    raw_total_mentions = 0

    for art in articles:
        art_text = f"{art.title}. {art.body}"
        toks = count_tokens(art_text)
        article_token_counts.append(toks)
        total_corpus_tokens += toks

        sents = split_sentences(art.body)
        # Prepend title as sentence 0 for easy citation & entity lookup
        all_sents = [art.title] + sents
        article_sentences.append(all_sents)

        c: Counter = Counter()
        sent_map: dict[str, list[int]] = defaultdict(list)
        t_ents = set(extract_entities_from_text(art.title))
        title_ents_per_doc.append(t_ents)

        for s_idx, sent in enumerate(all_sents):
            ents = extract_entities_from_text(sent)
            raw_total_mentions += len(ents)
            seen_in_sent = set()
            for e in ents:
                raw_unique_entities.add(e)
                c[e] += 1
                if e not in seen_in_sent:
                    sent_map[e].append(s_idx)
                    seen_in_sent.add(e)

        raw_ent_counts_per_doc.append(c)
        raw_ent_sents_per_doc.append(sent_map)

    # -----------------------------------------------------------------------
    # Step 2: Entity Deduplication & Alias Canonicalization
    # -----------------------------------------------------------------------
    # 2a. Case-insensitive canonical form (choose most frequent surface form)
    case_groups: dict[str, Counter] = defaultdict(Counter)
    for c in raw_ent_counts_per_doc:
        for ent, cnt in c.items():
            case_groups[ent.lower()][ent] += cnt
    lower_to_canon: dict[str, str] = {
        low: counter.most_common(1)[0][0] for low, counter in case_groups.items()
    }

    # 2b. Per-document surname/last-token alias resolution
    # e.g., if "Sam Bankman-Fried" and "Bankman-Fried" both appear in the same doc,
    # merge "Bankman-Fried" -> "Sam Bankman-Fried" in that doc AND record global alias if unambiguous.
    alias_votes: dict[str, Counter] = defaultdict(Counter)
    dedup_counts_per_doc: list[Counter] = []
    dedup_sents_per_doc: list[dict[str, set[int]]] = []

    for doc_i in range(n_docs):
        c_raw = raw_ent_counts_per_doc[doc_i]
        s_raw = raw_ent_sents_per_doc[doc_i]

        # Normalize case first
        c_case: Counter = Counter()
        s_case: dict[str, set[int]] = defaultdict(set)
        for ent, cnt in c_raw.items():
            canon = lower_to_canon[ent.lower()]
            c_case[canon] += cnt
            s_case[canon].update(s_raw[ent])

        # Find multi-word entities in this doc
        multi_words = [e for e in c_case if " " in e]
        local_merge: dict[str, str] = {}
        for e in list(c_case.keys()):
            if " " not in e and len(e) >= 4:
                # Match surname or unique token of a multi-word entity in the same doc
                matches = [
                    mw
                    for mw in multi_words
                    if mw.split()[-1].lower() == e.lower() or mw.split()[0].lower() == e.lower()
                ]
                if len(matches) == 1:
                    local_merge[e] = matches[0]
                    alias_votes[e.lower()][matches[0]] += c_case[e]

        c_merged: Counter = Counter()
        s_merged: dict[str, set[int]] = defaultdict(set)
        for ent, cnt in c_case.items():
            target = local_merge.get(ent, ent)
            c_merged[target] += cnt
            s_merged[target].update(s_case[ent])

        dedup_counts_per_doc.append(c_merged)
        dedup_sents_per_doc.append(s_merged)

    # -----------------------------------------------------------------------
    # Step 3: IDF & Frequency Pruning (removes noise & overly generic hubs)
    # -----------------------------------------------------------------------
    doc_freq: Counter = Counter()
    total_freq: Counter = Counter()
    for _doc_i, c in enumerate(dedup_counts_per_doc):
        for ent, cnt in c.items():
            doc_freq[ent] += 1
            total_freq[ent] += cnt

    max_df = int(max_doc_freq_ratio * n_docs)
    kept_entities: set[str] = set()
    for ent, df in doc_freq.items():
        if df > max_df:
            continue
        # Keep if appears in >=2 docs, OR appears >=2 times in a doc, OR appears in an article title
        if df >= max(2, min_doc_freq) or total_freq[ent] >= 2:
            kept_entities.add(ent)
        else:
            # Check if it appeared in any title (important for rare single-article entities!)
            for doc_i in range(n_docs):
                if ent in dedup_counts_per_doc[doc_i] and 0 in dedup_sents_per_doc[doc_i].get(
                    ent, set()
                ):
                    kept_entities.add(ent)
                    break

    entity_idf: dict[str, float] = {
        ent: math.log((n_docs + 1.0) / (doc_freq[ent] + 1.0)) + 1.0 for ent in kept_entities
    }

    # Build global alias map for fast query-time entity linking
    alias_map: dict[str, str] = {}
    for ent in kept_entities:
        alias_map[ent.lower()] = ent
    # Add unambiguous aliases discovered during deduplication
    for low_alias, votes in alias_votes.items():
        if low_alias not in alias_map:
            top_target, top_cnt = votes.most_common(1)[0]
            total_v = sum(votes.values())
            if top_target in kept_entities and top_cnt / total_v >= 0.75:
                alias_map[low_alias] = top_target

    # -----------------------------------------------------------------------
    # Step 4: Construct Heterogeneous NetworkX Graph
    # -----------------------------------------------------------------------
    G = nx.Graph()

    entity_to_articles: dict[str, dict[int, float]] = defaultdict(dict)
    article_to_entities: dict[int, dict[str, float]] = defaultdict(dict)
    entity_article_sents: dict[tuple[str, int], list[int]] = {}
    source_to_articles: dict[str, set[int]] = defaultdict(set)
    date_to_articles: dict[str, set[int]] = defaultdict(set)

    # Add Article, Source, Date nodes & edges
    for art in articles:
        art_node = f"art::{art.idx}"
        canon_src = canonicalize_source(art.source)
        src_node = f"src::{canon_src}"
        date_node = f"date::{art.date_str}"

        G.add_node(
            art_node,
            node_type="Article",
            article_idx=art.idx,
            title=art.title,
            source=canon_src,
            category=art.category,
            published_at=art.date_str,
            url=art.url,
            tokens=article_token_counts[art.idx],
        )
        if not G.has_node(src_node):
            G.add_node(src_node, node_type="Source", name=canon_src)
        G.add_edge(art_node, src_node, rel="PUBLISHED_BY", weight=1.0)
        source_to_articles[canon_src].add(art.idx)

        if art.date_str:
            if not G.has_node(date_node):
                G.add_node(date_node, node_type="Date", name=art.date_str)
            G.add_edge(art_node, date_node, rel="PUBLISHED_ON", weight=1.0)
            date_to_articles[art.date_str].add(art.idx)

    # Add Entity nodes & Article-MENTIONS-Entity edges
    for ent in kept_entities:
        G.add_node(
            f"ent::{ent}",
            node_type="Entity",
            name=ent,
            doc_freq=doc_freq[ent],
            total_mentions=total_freq[ent],
            idf=round(entity_idf[ent], 4),
        )

    raw_cooccur: Counter = Counter()
    for doc_i in range(n_docs):
        art_node = f"art::{doc_i}"
        c = dedup_counts_per_doc[doc_i]
        s_map = dedup_sents_per_doc[doc_i]

        # Build sentence -> entities map for co-occurrence extraction
        sent_to_ents: dict[int, list[str]] = defaultdict(list)

        for ent, cnt in c.items():
            if ent not in kept_entities:
                continue
            sents_list = sorted(s_map[ent])
            in_title = 0 in s_map[ent]
            tf = 1.0 + math.log(cnt)
            tfidf = tf * entity_idf[ent] * (1.8 if in_title else 1.0)

            entity_to_articles[ent][doc_i] = tfidf
            article_to_entities[doc_i][ent] = tfidf
            entity_article_sents[(ent, doc_i)] = sents_list

            G.add_edge(
                art_node,
                f"ent::{ent}",
                rel="MENTIONS",
                weight=round(tfidf, 4),
                tf=cnt,
                title_hit=in_title,
            )

            for s_idx in sents_list:
                sent_to_ents[s_idx].append(ent)

        # Co-occurrence edges within same sentence (high precision!)
        for _s_idx, ents_in_s in sent_to_ents.items():
            if len(ents_in_s) < 2 or len(ents_in_s) > 25:
                continue
            ents_sorted = sorted(set(ents_in_s))
            for i in range(len(ents_sorted)):
                for j in range(i + 1, len(ents_sorted)):
                    raw_cooccur[(ents_sorted[i], ents_sorted[j])] += 1

    # Prune co-occurrence edges: keep only weight >= 2 OR top-K neighbors per entity
    raw_cooccur_edges = len(raw_cooccur)
    neighbor_lists: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (e1, e2), w in raw_cooccur.items():
        neighbor_lists[e1].append((w, e2))
        neighbor_lists[e2].append((w, e1))

    kept_cooccur_pairs: dict[tuple[str, str], int] = {}
    for e1, nbrs in neighbor_lists.items():
        nbrs.sort(reverse=True)
        for w, e2 in nbrs[:max_cooccur_neighbors]:
            if w >= 2 or len(nbrs) <= 5:
                pair = (e1, e2) if e1 < e2 else (e2, e1)
                kept_cooccur_pairs[pair] = w

    for (e1, e2), w in kept_cooccur_pairs.items():
        G.add_edge(f"ent::{e1}", f"ent::{e2}", rel="CO_OCCURS", weight=float(w))

    # Add TEMPORAL_NEXT edges between chronological articles sharing a high-IDF entity
    temporal_edges = 0
    for ent, art_weights in entity_to_articles.items():
        if 2 <= len(art_weights) <= 15:
            # Sort articles chronologically by published_at
            dated_arts = sorted(
                [
                    (articles[a_idx].published_at, a_idx)
                    for a_idx in art_weights
                    if articles[a_idx].date_str
                ]
            )
            for k in range(len(dated_arts) - 1):
                d1, a1 = dated_arts[k]
                d2, a2 = dated_arts[k + 1]
                if a1 == a2:
                    continue
                try:
                    dt1 = datetime.fromisoformat(d1[:19])
                    dt2 = datetime.fromisoformat(d2[:19])
                    delta_days = abs((dt2 - dt1).days)
                except ValueError:
                    delta_days = 0
                n1, n2 = f"art::{a1}", f"art::{a2}"
                if not G.has_edge(n1, n2):
                    G.add_edge(
                        n1,
                        n2,
                        rel="TEMPORAL_NEXT",
                        weight=1.0,
                        delta_days=delta_days,
                        shared_entity=ent,
                    )
                    temporal_edges += 1
                else:
                    G[n1][n2]["weight"] = G[n1][n2].get("weight", 1.0) + 1.0

    # -----------------------------------------------------------------------
    # Step 5: Louvain Community Detection + Extractive Community Summaries
    # -----------------------------------------------------------------------
    ent_nodes = [f"ent::{e}" for e in kept_entities]
    ent_subgraph = G.subgraph(ent_nodes)
    # Run Louvain on connected entity subgraph (deterministic seed=42)
    raw_comms = nx.community.louvain_communities(
        ent_subgraph, weight="weight", seed=42, resolution=1.2
    )
    # Sort communities by size descending, keep meaningful ones (>=3 entities)
    raw_comms = sorted(raw_comms, key=len, reverse=True)

    communities: dict[int, dict] = {}
    entity_to_community: dict[str, int] = {}
    total_comm_summary_tokens = 0

    for cid, node_set in enumerate(raw_comms):
        ents = [n.replace("ent::", "", 1) for n in node_set]
        for e in ents:
            entity_to_community[e] = cid
            G.nodes[f"ent::{e}"]["community_id"] = cid

        if len(ents) < 3:
            continue

        # Rank entities inside community by doc_freq * idf (hubness)
        top_ents = sorted(ents, key=lambda e: doc_freq[e] * entity_idf[e], reverse=True)[:8]
        # Aggregate articles linked to this community
        art_scores: Counter = Counter()
        for e in ents:
            for a_idx, w in entity_to_articles[e].items():
                art_scores[a_idx] += w
        top_arts = [a_idx for a_idx, _ in art_scores.most_common(3)]
        cats = Counter(articles[a].category for a in art_scores).most_common(2)
        cat_str = "/".join(c for c, _ in cats) if cats else "general"
        dates = [articles[a].date_str for a in art_scores if articles[a].date_str]
        date_span = f"{min(dates)}..{max(dates)}" if dates else "N/A"
        sample_titles = "; ".join(articles[a].title for a in top_arts[:2])

        summary = (
            f"[Community #{cid} | {cat_str} | {date_span}] "
            f"Key entities: {', '.join(top_ents[:6])}. "
            f"Core reports: {sample_titles}."
        )
        s_toks = count_tokens(summary)
        total_comm_summary_tokens += s_toks
        communities[cid] = {
            "id": cid,
            "size": len(ents),
            "top_entities": top_ents,
            "top_articles": top_arts,
            "category": cat_str,
            "date_span": date_span,
            "summary": summary,
            "summary_tokens": s_toks,
        }

    build_seconds = round(time.time() - t0, 2)

    # -----------------------------------------------------------------------
    # Step 6: Indexing Token Accounting & Serialization
    # -----------------------------------------------------------------------
    # Compare our local 0-LLM-token KG indexing vs standard LLM-based GraphRAG indexing:
    # Standard MS GraphRAG sends ~600-token chunks with ~350-token extraction prompt
    # + receives ~30% output tokens + community summarization pass (~200 tok/community).
    n_llm_chunks_est = math.ceil(total_corpus_tokens / 600)
    est_llm_extract_input = total_corpus_tokens + n_llm_chunks_est * 350
    est_llm_extract_output = int(total_corpus_tokens * 0.35)
    est_llm_comm_tokens = len(communities) * 450
    est_llm_graphrag_total_tokens = (
        est_llm_extract_input + est_llm_extract_output + est_llm_comm_tokens
    )

    node_type_counts = Counter(nx.get_node_attributes(G, "node_type").values())
    edge_rel_counts = Counter(nx.get_edge_attributes(G, "rel").values())

    stats = {
        "build_time_seconds": build_seconds,
        "corpus_articles": n_docs,
        "corpus_total_tokens_cl100k": total_corpus_tokens,
        "corpus_mean_tokens_per_article": round(total_corpus_tokens / n_docs, 1),
        "indexing_llm_tokens_used": 0,
        "indexing_method": "Local NER + Alias Dedup + IDF/Co-occur Pruning + Louvain",
        "est_ms_graphrag_llm_indexing_tokens": est_llm_graphrag_total_tokens,
        "indexing_token_savings_pct": 100.0,
        "entity_dedup_pruning": {
            "raw_unique_entities": len(raw_unique_entities),
            "raw_total_mentions": raw_total_mentions,
            "kept_canonical_entities": len(kept_entities),
            "entity_reduction_pct": round(
                100.0 * (1.0 - len(kept_entities) / max(1, len(raw_unique_entities))), 2
            ),
            "aliases_resolved": len(alias_map) - len(kept_entities),
            "raw_cooccur_edges": raw_cooccur_edges,
            "kept_cooccur_edges": len(kept_cooccur_pairs),
            "cooccur_edge_reduction_pct": round(
                100.0 * (1.0 - len(kept_cooccur_pairs) / max(1, raw_cooccur_edges)), 2
            ),
        },
        "graph_nodes_total": G.number_of_nodes(),
        "graph_edges_total": G.number_of_edges(),
        "node_types": dict(node_type_counts),
        "edge_types": dict(edge_rel_counts),
        "num_communities_total": len(raw_comms),
        "num_significant_communities": len(communities),
        "community_summaries_total_tokens": total_comm_summary_tokens,
        "top_entities_by_doc_freq": [
            {"entity": e, "doc_freq": doc_freq[e], "mentions": total_freq[e]}
            for e, _ in sorted(
                [(e, doc_freq[e]) for e in kept_entities], key=lambda x: x[1], reverse=True
            )[:15]
        ],
    }

    # Persist GraphML and JSON metadata to disk
    os.makedirs(artifacts_dir, exist_ok=True)
    graphml_path = os.path.join(artifacts_dir, "knowledge_graph.graphml")
    meta_path = os.path.join(artifacts_dir, "knowledge_graph_meta.json")

    nx.write_graphml(G, graphml_path)
    stats["storage"] = {
        "graphml_path": graphml_path,
        "graphml_size_mb": round(os.path.getsize(graphml_path) / (1024 * 1024), 2),
        "meta_path": meta_path,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stats": stats,
                "top_communities": [communities[cid] for cid in list(communities.keys())[:25]],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return KnowledgeGraphIndex(
        graph=G,
        articles=articles,
        article_sentences=article_sentences,
        entity_to_articles=dict(entity_to_articles),
        article_to_entities=dict(article_to_entities),
        entity_article_sents=entity_article_sents,
        source_to_articles=dict(source_to_articles),
        date_to_articles=dict(date_to_articles),
        alias_map=alias_map,
        entity_idf=entity_idf,
        communities=communities,
        entity_to_community=entity_to_community,
        stats=stats,
    )
