"""Token counting (cl100k_base) and text chunking/sentence splitting utilities."""

from __future__ import annotations

import re
from typing import List, Tuple

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

# Fast, robust sentence splitter preserving abbreviations like U.S., Mr., Dr., Inc.
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSr)(?<!\bJr)"
    r"(?<!\bSt)(?<!\bvs)(?<!\bInc)(?<!\bLtd)(?<!\bCorp)(?<!\bU\.S)(?<!\bU\.K)"
    r"(?<!\bJan)(?<!\bFeb)(?<!\bMar)(?<!\bApr)(?<!\bAug)(?<!\bSept)(?<!\bSep)"
    r"(?<!\bOct)(?<!\bNov)(?<!\bDec)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘(])"
)


def count_tokens(text: str) -> int:
    """Count exact cl100k_base tokens."""
    if not text:
        return 0
    return len(_ENC.encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to at most max_tokens cl100k_base tokens."""
    if max_tokens <= 0 or not text:
        return ""
    toks = _ENC.encode(text, disallowed_special=())
    if len(toks) <= max_tokens:
        return text
    return _ENC.decode(toks[:max_tokens])


def split_sentences(text: str) -> List[str]:
    """Split article body into clean sentences."""
    if not text:
        return []
    cleaned = re.sub(r"\s+", " ", text).strip()
    raw_sents = _SENT_SPLIT_RE.split(cleaned)
    out: List[str] = []
    for s in raw_sents:
        s = s.strip()
        if len(s) < 15:
            continue
        # Split overly long sentences (>120 words) on semicolons or newlines if any
        if len(s.split()) > 120:
            sub = [p.strip() for p in re.split(r"[;•|]\s+", s) if len(p.strip()) >= 15]
            out.extend(sub if sub else [s])
        else:
            out.append(s)
    return out


def chunk_article(
    title: str,
    source: str,
    published_at: str,
    body: str,
    chunk_tokens: int = 256,
    overlap_tokens: int = 32,
) -> List[Tuple[str, int]]:
    """
    Split an article into token-bounded chunks with metadata header.
    Returns list of (chunk_text, token_count).
    """
    header = f"[{source} | {published_at[:10]}] {title}\n"
    header_toks = _ENC.encode(header, disallowed_special=())
    body_toks = _ENC.encode(body or "", disallowed_special=())
    max_body = max(64, chunk_tokens - len(header_toks))
    step = max(32, max_body - overlap_tokens)

    chunks: List[Tuple[str, int]] = []
    if not body_toks:
        chunks.append((header.strip(), len(header_toks)))
        return chunks

    for start in range(0, len(body_toks), step):
        piece = body_toks[start : start + max_body]
        text = header + _ENC.decode(piece)
        chunks.append((text, len(header_toks) + len(piece)))
        if start + max_body >= len(body_toks):
            break
    return chunks
