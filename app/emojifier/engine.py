
import math
import re
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import (
    BASE_MAX_EMOJIS_PER_LINE,
    CHORUS_MULTIPLIER,
    DEVICE,
    EMBED_BATCH_SIZE,
    INTENSITY_DUP_THR,
    MODEL_NAME,
    PHRASE_CACHE_MAX,
    PHRASE_EMOJI_THRESHOLD_BASE,
    PHRASE_EMOJI_THRESHOLD_CHORUS,
    WORD_CACHE_MAX,
    WORD_EMOJI_MAX_PER_CHUNK_BASE,
    WORD_EMOJI_MAX_PER_CHUNK_CHORUS,
    WORD_EMOJI_THRESHOLD_BASE,
    WORD_EMOJI_THRESHOLD_CHORUS,
)
from .labels import EMOJI_LABELS, LABEL_DEBOOST

SPLIT_CLAUSE_RE = re.compile(r"(\s*[.,!?;:—–-]+\s*)")
WORD_RE = re.compile(r"\w+", re.UNICODE)

RU_STOPWORDS = {
    "и","да","а","но","или","ли","же","бы","не","ни","как","что","кто","где","когда","там","тут","вот",
    "в","во","на","по","за","из","из-за","с","со","к","у","ото","от","для","без","про","над","под","при",
    "я","ты","он","она","мы","вы","они","мой","твой","его","ее","их","наш","ваш","это","этот","эта","эти",
    "есть","был","была","были","буду","будем","будет","будь","же","то","все","всё","лишь","только"
}

_model = None
_label_emb = None
_label_weights = None
_label_texts = [f"passage: {desc}" for (_, desc) in EMOJI_LABELS]
_label_emojis = [e for (e, _) in EMOJI_LABELS]

def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device=DEVICE)
    return _model

def _embed_labels_once():
    global _label_emb, _label_weights
    if _label_emb is None:
        m = _get_model()
        _label_emb = m.encode(_label_texts, normalize_embeddings=True, batch_size=EMBED_BATCH_SIZE)
        ws = []
        for e in _label_emojis:
            ws.append(LABEL_DEBOOST.get(e, 1.0))
        _label_weights = np.array(ws, dtype=np.float32)

def _encode_queries(texts: List[str]) -> np.ndarray:
    m = _get_model()
    return m.encode([f"query: {t}" for t in texts], normalize_embeddings=True, batch_size=EMBED_BATCH_SIZE)

_word_vec_cache: Dict[str, np.ndarray] = {}
_phrase_vec_cache: Dict[str, np.ndarray] = {}

def _encode_words_cached(words: List[str]) -> List[np.ndarray]:
    misses = []
    keys = []
    for w in words:
        k = w.lower()
        keys.append(k)
        if k not in _word_vec_cache:
            misses.append(k)
    if misses:
        vecs = _encode_queries(misses)
        for k, v in zip(misses, vecs):
            if len(_word_vec_cache) >= WORD_CACHE_MAX:
                for key in list(_word_vec_cache.keys())[:WORD_CACHE_MAX//2]:
                    _word_vec_cache.pop(key, None)
            _word_vec_cache[k] = v
    return [_word_vec_cache[k] for k in keys]

def _encode_phrases_cached(phrases: List[str]) -> List[np.ndarray]:
    misses = []
    keys = []
    for s in phrases:
        k = s.strip().lower()
        keys.append(k)
        if k not in _phrase_vec_cache:
            misses.append(k)
    if misses:
        vecs = _encode_queries(misses)
        for k, v in zip(misses, vecs):
            if len(_phrase_vec_cache) >= PHRASE_CACHE_MAX:
                for key in list(_phrase_vec_cache.keys())[:PHRASE_CACHE_MAX//2]:
                    _phrase_vec_cache.pop(key, None)
            _phrase_vec_cache[k] = v
    return [_phrase_vec_cache[k] for k in keys]

def _normalize_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

def _intensity_score(line: str) -> float:
    ex = line.count("!")
    letters = [c for c in line if c.isalpha()]
    caps = sum(1 for c in letters if c.isupper())
    cap_ratio = (caps / len(letters)) if letters else 0.0
    reps = 1 if re.search(r"(.)\1{2,}", line.lower()) else 0
    return ex*0.4 + cap_ratio*0.8 + reps*0.8

def _best_emoji_for_qvec(qvec: np.ndarray) -> Tuple[str, float]:
    scores = _label_emb @ qvec
    if _label_weights is not None:
        scores = scores * _label_weights
    i = int(np.argmax(scores))
    return _label_emojis[i], float(scores[i])

def _pick_emojis_with_scores(text: str, top_k: int = 2) -> List[Tuple[str, float]]:
    q = _encode_phrases_cached([text])[0]
    scores = _label_emb @ q
    if _label_weights is not None:
        scores = scores * _label_weights
    k = min(top_k*3, scores.shape[0])
    idxs = np.argpartition(-scores, k-1)[:k]
    idxs = idxs[np.argsort(-scores[idxs])]
    out = []
    used = set()
    for i in idxs:
        e = _label_emojis[int(i)]
        sc = float(scores[int(i)])
        if e in used:
            continue
        out.append((e, sc))
        used.add(e)
        if len(out) >= top_k:
            break
    return out

def _insert_word_level_emojis(text, budget, word_max, word_thr, used_emojis):
    if budget <= 0 or word_max <= 0:
        return text, 0
    tokens = re.findall(r"\w+|\W+", text, flags=re.UNICODE)
    candidate_idx = []
    words = []
    for i, tok in enumerate(tokens):
        if WORD_RE.fullmatch(tok) and len(tok) >= 4 and tok.lower() not in RU_STOPWORDS:
            candidate_idx.append(i)
            words.append(tok)
    if not words:
        return text, 0

    qvecs = _encode_words_cached(words)
    candidates = []
    for idx, qv in zip(candidate_idx, qvecs):
        emoji, sc = _best_emoji_for_qvec(qv)
        candidates.append((sc, idx, emoji))
    candidates.sort(reverse=True, key=lambda x: x[0])

    placed = 0
    for sc, idx, emoji in candidates:
        if placed >= word_max or budget <= 0:
            break
        if sc < word_thr:
            continue
        if emoji in used_emojis:
            continue
        tokens[idx] = tokens[idx] + " " + emoji
        used_emojis.add(emoji)
        placed += 1
        budget -= 1
    return "".join(tokens), placed

def _emojify_line(line: str, is_chorus: bool) -> str:
    line_budget = int(math.ceil(BASE_MAX_EMOJIS_PER_LINE * (CHORUS_MULTIPLIER if is_chorus else 1.0)))
    word_max = WORD_EMOJI_MAX_PER_CHUNK_CHORUS if is_chorus else WORD_EMOJI_MAX_PER_CHUNK_BASE
    word_thr = WORD_EMOJI_THRESHOLD_CHORUS if is_chorus else WORD_EMOJI_THRESHOLD_BASE
    phrase_thr = PHRASE_EMOJI_THRESHOLD_CHORUS if is_chorus else PHRASE_EMOJI_THRESHOLD_BASE
    phrase_topk = 3 if is_chorus else 2

    parts = re.split(SPLIT_CLAUSE_RE, line)
    if not parts:
        return line

    used_emojis = set()
    out_chunks = []
    intense = _intensity_score(line) > INTENSITY_DUP_THR

    music_pending = is_chorus
    music_used = False

    for i in range(0, len(parts), 2):
        phrase = parts[i] or ""
        sep = parts[i+1] if i+1 < len(parts) else ""

        phrase_text = phrase.upper() if is_chorus else phrase

        phrase_after_words, used_now = _insert_word_level_emojis(
            phrase_text, line_budget, word_max, word_thr, used_emojis
        )
        line_budget -= used_now

        phrase_emojis = []
        if line_budget > 0:
            ems = _pick_emojis_with_scores(phrase, top_k=phrase_topk)
            for e, sc in ems:
                if sc < phrase_thr:
                    continue
                if e not in used_emojis:
                    phrase_emojis.append(e)
                    used_emojis.add(e)
                    line_budget -= 1
                    if line_budget <= 0:
                        break

        if music_pending and not music_used and line_budget > 0:
            if "🎶" not in used_emojis:
                phrase_emojis = ["🎶"] + phrase_emojis
                used_emojis.add("🎶")
                line_budget -= 1
            music_used = True

        if phrase_emojis:
            phrase_after_words = (phrase_after_words + " " + " ".join(phrase_emojis)).rstrip()

        if intense and "!" in (sep or "") and line_budget > 0 and "⚡️" not in used_emojis:
            sep = sep.rstrip() + " ⚡️"
            used_emojis.add("⚡️")
            line_budget -= 1

        out_chunks.append(phrase_after_words + (sep or ""))

    result = "".join(out_chunks)

    if intense and "⚡️" not in used_emojis and line_budget > 0 and "!" not in line:
        result = result.rstrip() + " ⚡️"

    return result

def emojify_lines(lines: List[str]) -> List[str]:
    _embed_labels_once()
    counts = {}
    for l in lines:
        k = _normalize_key(l)
        if k:
            counts[k] = counts.get(k, 0) + 1
    out = []
    for line in lines:
        if not line.strip():
            out.append("")
            continue
        is_chorus = counts.get(_normalize_key(line), 0) >= 2
        out.append(_emojify_line(line, is_chorus))
    return out

def emojify_text(text: str) -> str:
    lines = text.splitlines()
    rendered = emojify_lines(lines)
    return "\n".join(rendered)
