import math
from collections import Counter

import spacy

# ── NER label sets ranked by priority ──────────────────────────────
_HIGH_PRIORITY = {"PERSON", "ORG", "GPE", "LOC", "EVENT", "FAC",
                  "WORK_OF_ART", "LAW", "PRODUCT"}
_MED_PRIORITY  = {"DATE", "NORP", "LANGUAGE"}
_LOW_PRIORITY  = {"CARDINAL", "MONEY", "QUANTITY", "ORDINAL",
                  "TIME", "PERCENT"}
ALL_NER_LABELS = _HIGH_PRIORITY | _MED_PRIORITY | _LOW_PRIORITY


def load_nlp():
    """Load the spaCy English model (small)."""
    return spacy.load("en_core_web_sm")


# ───────────────────────────────────────────────────────────────────
#  Answer extraction
# ───────────────────────────────────────────────────────────────────
def extract_answers(content: str, nlp) -> list[dict]:
    """
    Extract potential answer spans from *content*.

    Returns a list of dicts, each with keys:
        text, type ('entity' | 'noun_chunk'), label, start, end
    Ordered by priority: high-NER → med-NER → low-NER → noun chunks.
    """
    doc = nlp(content)
    answers: list[dict] = []
    seen: set[str] = set()

    def _add(text, kind, label, start, end):
        key = text.strip().lower()
        if key in seen or len(key) < 2:
            return
        seen.add(key)
        answers.append({
            "text": text.strip(),
            "type": kind,
            "label": label,
            "start": start,
            "end": end,
        })

    # Pass 1 — Named entities (priority-sorted)
    for priority_set in (_HIGH_PRIORITY, _MED_PRIORITY, _LOW_PRIORITY):
        for ent in doc.ents:
            if ent.label_ in priority_set:
                _add(ent.text, "entity", ent.label_,
                     ent.start_char, ent.end_char)

    # Pass 2 — Significant noun chunks (only when entities are sparse)
    if len(answers) < 8:
        chunk_freq: Counter = Counter()
        for chunk in doc.noun_chunks:
            root = chunk.root
            if root.pos_ in ("PRON", "DET") or len(chunk.text.strip()) < 3:
                continue
            chunk_freq[chunk.text.strip().lower()] += 1

        scored_chunks = []
        for chunk in doc.noun_chunks:
            text = chunk.text.strip()
            root = chunk.root
            if root.pos_ in ("PRON", "DET") or len(text) < 3:
                continue
            if text.lower() in seen:
                continue
            # TF-IDF–like importance: longer & rarer → higher score
            score = len(text.split()) / max(chunk_freq[text.lower()], 1)
            scored_chunks.append((score, text, chunk))

        # Take top chunks by score
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        for score, text, chunk in scored_chunks[:10]:
            if score >= 0.5:
                _add(text, "noun_chunk", "NOUN_CHUNK",
                     chunk.start_char, chunk.end_char)

    def _deduplicate_spans(answers: list[dict]) -> list[dict]:
        filtered = []
        for ans in answers:
            if not any(
                ans["text"].lower() in other["text"].lower() and ans["text"].lower() != other["text"].lower()
                for other in answers
            ):
                filtered.append(ans)
        return filtered

    # FIX 3
    answers = _deduplicate_spans(answers)
    return answers


# ───────────────────────────────────────────────────────────────────
#  Soft-threshold question count
# ───────────────────────────────────────────────────────────────────
def compute_question_count(
    content: str,
    answers: list[dict],
    nlp,
) -> tuple[int, dict]:
    """
    Determine how many questions to generate using three NLP signals:

      1. **Content length** (log-scaled word count)
      2. **Information density** (named-entity count / sentence count)
      3. **Lexical diversity** (type–token ratio on lemmas)

    Returns (count, stats_dict).
    """
    doc = nlp(content)

    tokens    = [t for t in doc if not t.is_punct and not t.is_space]
    word_count = len(tokens)
    sentences  = list(doc.sents)
    sent_count = len(sentences)
    entities   = list(doc.ents)
    unique_lemmas = {t.lemma_.lower() for t in tokens if t.is_alpha}

    # Signal 1 — content length (logarithmic, base-1.8)
    length_signal = math.log(word_count / 40 + 1) / math.log(1.8)

    # Signal 2 — information density
    info_density  = len(entities) / max(sent_count, 1)
    density_signal = min(info_density, 3.0)

    # Signal 3 — lexical diversity (TTR)
    ttr = len(unique_lemmas) / max(word_count, 1)
    diversity_signal = ttr * 2

    raw = length_signal + density_signal + diversity_signal

    max_possible = min(len(answers), 5)   # capped at 5 for CPU speed
    count = max(1, min(round(raw), max_possible))

    stats = {
        "word_count":               word_count,
        "sentence_count":           sent_count,
        "entity_count":             len(entities),
        "unique_entities":          len({e.text.lower() for e in entities}),
        "lexical_diversity_ttr":    round(ttr, 3),
        "info_density_ent_per_sent": round(info_density, 3),
        "raw_threshold_score":      round(raw, 2),
        "available_answers":        len(answers),
        "final_question_count":     count,
    }
    return count, stats
