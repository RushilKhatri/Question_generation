"""
distractor_generator.py — Smart MCQ Distractor Generation

Generates plausible wrong options for MCQs using a fully dynamic, context-aware 4-tier strategy:
  1. Same-type NER entities found *in the content*
  2. Datamuse API semantic search ("Means Like" / Related words)
  3. WordNet coordinate terms (hypernym siblings)
  4. Other entities / noun-chunks from content (last resort)

No hardcoded word lists are used.
"""

import random
import re
import requests

# ── Attempt NLTK WordNet import ───────────────────────────────────
try:
    from nltk.corpus import wordnet as wn
    _HAS_WORDNET = True
except Exception:
    _HAS_WORDNET = False


# ══════════════════════════════════════════════════════════════════
#  TIER 1: SAME NER TYPE FROM CONTENT
# ══════════════════════════════════════════════════════════════════

def _same_type_from_content(answer: str, ner_label: str, doc, question: str = "") -> list[str]:
    """Tier 1: Find entities in *doc* that share the answer's NER label."""
    pool = []
    ans_low = answer.lower()
    question_low = question.lower()
    
    for ent in doc.ents:
        ent_text = ent.text.strip()
        ent_low = ent_text.lower()
        
        # Don't use the answer itself, and try not to use words already in the question
        if (
            ent.label_ == ner_label 
            and ent_low != ans_low 
            and ent_low not in ans_low and ans_low not in ent_low # FIX 2
            and ent_low not in question_low
        ):
            pool.append(ent_text)
            
    seen = set()
    unique = []
    for w in pool:
        if w.lower() not in seen:
            seen.add(w.lower())
            unique.append(w)
    return unique


# ══════════════════════════════════════════════════════════════════
#  TIER 2: CONCEPTNET API
# ══════════════════════════════════════════════════════════════════

def _conceptnet_search(answer: str, num: int = 6, question: str = "") -> list[str]:
    """Tier 2: Use ConceptNet API to find siblings under the same category."""
    candidates = []
    ans_low = answer.lower()
    question_low = question.lower()
    
    ans_fmt = answer.replace(" ", "_").lower()
    url1 = f"http://api.conceptnet.io/query?node=/c/en/{ans_fmt}&rel=/r/IsA&limit=5"
    
    try:
        res1 = requests.get(url1, timeout=3)
        if res1.status_code != 200:
            return []
            
        edges1 = res1.json().get("edges", [])
        categories = []
        for edge in edges1:
            start_node = edge.get("start", {}).get("@id", "")
            end_node = edge.get("end", {}).get("@id", "")
            
            # We want cases where answer is the start, and end is the category
            if start_node.startswith(f"/c/en/{ans_fmt}") and end_node.startswith("/c/en/"):
                categories.append(end_node)
                
        for cat in categories:
            url2 = f"http://api.conceptnet.io/query?node={cat}&rel=/r/IsA&limit=20"
            res2 = requests.get(url2, timeout=3)
            if res2.status_code != 200:
                continue
                
            edges2 = res2.json().get("edges", [])
            for edge in edges2:
                start_label = edge.get("start", {}).get("label", "")
                end_node = edge.get("end", {}).get("@id", "")
                
                # Check if the end node is exactly our category
                if end_node == cat and start_label:
                    word = start_label.strip()
                    
                    # FIX 4
                    prefixes = [
                        "alternative ", "different ", "other ", "a type of ",
                        "a kind of ", "a form of ", "another ", "related ", "similar "
                    ]
                    for p in prefixes:
                        if word.lower().startswith(p):
                            word = word[len(p):].strip()
                            
                    if not word or len(word) < 3 or not word[0].isupper():
                        continue
                        
                    word_low = word.lower()
                    
                    if (
                        len(word) < 3
                        or word_low in ["thing", "entity", "concept", "object"]
                        or word_low == ans_low
                        or word_low in ans_low or ans_low in word_low # FIX 2
                        or word_low in question_low
                        or word_low in {c.lower() for c in candidates}
                    ):
                        continue
                        
                    if answer.istitle():
                        word = word.title()
                        
                    candidates.append(word)
                    if len(candidates) >= num:
                        return candidates
    except Exception as e:
        print(f"[Distractor Gen] ConceptNet API error: {e}")
        
    return candidates


# ══════════════════════════════════════════════════════════════════
#  TIER 3: WIKIPEDIA CATEGORIES API
# ══════════════════════════════════════════════════════════════════

def _wikipedia_category_search(answer: str, num: int = 6, question: str = "") -> list[str]:
    """Tier 3: Use Wikipedia API to find members of the same categories."""
    candidates = []
    ans_low = answer.lower()
    question_low = question.lower()
    
    url1 = f"https://en.wikipedia.org/w/api.php?action=query&titles={answer}&prop=categories&cllimit=50&clshow=!hidden&redirects=1&format=json"
    headers = {"User-Agent": "NLPProjectBot/1.0 (contact@example.com)"}
    
    try:
        res1 = requests.get(url1, headers=headers, timeout=3)
        if res1.status_code != 200:
            return []
            
        data = res1.json()
        pages = data.get("query", {}).get("pages", {})
        
        valid_cats = []
        skip_words = ["articles", "cs1", "wikipedia", "pages", "use ", "births", "deaths", "living", "stubs"]
        
        for page_id, page_info in pages.items():
            if page_id == "-1": continue
            cats = page_info.get("categories", [])
            for c in cats:
                cat_title = c.get("title", "")
                if not cat_title.startswith("Category:"): continue
                
                cat_title_clean = cat_title.replace("Category:", "")
                cat_low = cat_title_clean.lower()
                
                if any(sk in cat_low for sk in skip_words):
                    continue
                valid_cats.append(cat_title_clean)
                
        # Take top 2 valid categories
        for cat in valid_cats[:2]:
            url2 = f"https://en.wikipedia.org/w/api.php?action=query&list=categorymembers&cmtitle=Category:{cat}&cmlimit=20&format=json"
            res2 = requests.get(url2, headers=headers, timeout=3)
            if res2.status_code != 200:
                continue
                
            cm_data = res2.json()
            members = cm_data.get("query", {}).get("categorymembers", [])
            
            for m in members:
                word = m.get("title", "")
                word_low = word.lower()
                
                if (
                    not word
                    or word.startswith("Category:")
                    or word.startswith("Template:")
                    or word.startswith("Wikipedia:")
                    or len(word) < 3
                    or word_low == ans_low
                    or word_low in ans_low or ans_low in word_low # FIX 2
                    or word_low in question_low
                    or word_low in {c.lower() for c in candidates}
                ):
                    continue
                    
                candidates.append(word)
                if len(candidates) >= num:
                    return candidates
                    
    except Exception as e:
        print(f"[Distractor Gen] Wikipedia API error: {e}")
        
    return candidates


# ══════════════════════════════════════════════════════════════════
#  TIER 3: WORDNET
# ══════════════════════════════════════════════════════════════════

def _wordnet_siblings(answer: str, num: int = 6, question: str = "") -> list[str]:
    """Tier 3: Return coordinate terms (siblings under the same hypernym)."""
    if not _HAS_WORDNET:
        return []
        
    lookup = answer.replace(" ", "_").lower()
    question_low = question.lower()
    synsets = wn.synsets(lookup)
    
    if not synsets:
        first_word = answer.split()[0].lower() if answer.split() else ""
        synsets = wn.synsets(first_word)
        
    if not synsets:
        return []

    siblings: list[str] = []
    ans_low = answer.lower()
    
    for syn in synsets[:3]:
        for hyper in syn.hypernyms():
            for hypo in hyper.hyponyms():
                name = hypo.lemmas()[0].name().replace("_", " ")
                name_low = name.lower()
                
                if (
                    name_low != ans_low 
                    and name_low not in ans_low and ans_low not in name_low # FIX 2
                    and name_low not in {s.lower() for s in siblings}
                    and name_low not in question_low
                ):
                    # Maintain capitalization style
                    if answer.istitle():
                        name = name.title()
                    siblings.append(name)
                    
                if len(siblings) >= num:
                    return siblings
    return siblings


# ══════════════════════════════════════════════════════════════════
#  NUMERIC HELPER
# ══════════════════════════════════════════════════════════════════

def _numeric_neighbours(answer: str, num: int = 6) -> list[str]:
    """Generate plausible numeric distractors close to the answer."""
    nums = re.findall(r"\d+", answer)
    if not nums:
        return []
        
    base = int(nums[0])
    candidates = []
    
    # Try different magnitudes of variation based on the number size
    deltas = [1, 2, 3, 5, 10, 15, 20, 50, 100]
    if base > 1000:
        deltas.extend([500, 1000, 2000, 5000, 10000])
        
    for delta in deltas:
        for val in (base + delta, base - delta):
            if val > 0 and val != base:
                repl = answer.replace(nums[0], str(val), 1)
                candidates.append(repl)
                
    random.shuffle(candidates)
    return candidates[:num]


# ══════════════════════════════════════════════════════════════════
#  PUBLIC API
# ══════════════════════════════════════════════════════════════════

# FIX 1 (Modified to handle spaCy's failure on single words)
def _type_matches(candidate: str, expected_label: str, nlp) -> bool:
    doc = nlp(candidate)
    if not doc.ents:
        # If spaCy fails to tag a single proper noun (like "Pune"), trust the APIs if it's title cased
        if expected_label in ("GPE", "PERSON", "ORG", "LOC", "FAC") and candidate.istitle():
            return True
        return expected_label in ("", "NOUN", "CONCEPT")
    return doc.ents[0].label_ == expected_label

def generate_distractors(
    answer: str,
    content: str,
    nlp,
    ner_label: str = "",
    num_distractors: int = 3,
    question: str = "",  # Adding question to help filter out obvious wrong choices
) -> list[str]:
    """
    Return *num_distractors* plausible wrong options for *answer*.

    Strategy (dynamic waterfall):
      1. Same-type NER entities found in *content*
      2. ConceptNet API
      3. Wikipedia Categories API
      4. WordNet coordinate terms
      5. Noun-chunks / other entities from content (last resort)
    """
    doc = nlp(content)
    collected: list[str] = []
    ans_low = answer.lower()
    question_low = question.lower()
    
    # Simple extraction to try and avoid words already in the question
    question_words = set(re.findall(r'\b\w+\b', question_low)) if question else set()

    def _extend(candidates: list[str]):
        for c in candidates:
            c_low = c.lower()
            # Avoid the answer, avoid already collected, avoid single-char unless numeric
            if (
                c_low != ans_low 
                and c_low not in ans_low and ans_low not in c_low # FIX 2
                and c_low not in {x.lower() for x in collected}
                and (len(c) > 1 or c.isnumeric())
            ):
                collected.append(c)

    # Fast path for numbers
    if ner_label in ("CARDINAL", "QUANTITY", "ORDINAL") or answer.isnumeric():
        _extend(_numeric_neighbours(answer))
        if len(collected) >= num_distractors:
            distractors = collected[:num_distractors]
            random.shuffle(distractors)
            return distractors

    # Tier 1 — same NER type from content
    if ner_label:
        _extend(_same_type_from_content(answer, ner_label, doc, question))

    # Tier 2 — ConceptNet API (Category siblings)
    if len(collected) < num_distractors:
        cnet_pool = _conceptnet_search(answer, num=6, question=question)
        _extend(cnet_pool)
        
    # Tier 3 — Wikipedia Categories API
    if len(collected) < num_distractors:
        wiki_pool = _wikipedia_category_search(answer, num=6, question=question)
        _extend(wiki_pool)

    # Tier 4 — WordNet siblings
    if len(collected) < num_distractors:
        wn_pool = _wordnet_siblings(answer, num=6, question=question)
        _extend(wn_pool)

    # Tier 5 — any other entities / noun-chunks from content
    if len(collected) < num_distractors:
        for ent in doc.ents:
            t = ent.text.strip()
            t_low = t.lower()
            if (
                t_low != ans_low
                and t_low not in ans_low and ans_low not in t_low # FIX 2
                and t_low not in {x.lower() for x in collected}
                and t_low not in question_low
                and len(t) > 1
            ):
                collected.append(t)
                
        for chunk in doc.noun_chunks:
            t = chunk.text.strip()
            t_low = t.lower()
            if (
                chunk.root.pos_ not in ("PRON", "DET")
                and t_low != ans_low
                and t_low not in ans_low and ans_low not in t_low # FIX 2
                and t_low not in {x.lower() for x in collected}
                and t_low not in question_low
                and len(t) > 2
            ):
                collected.append(t)

    # FIX 1
    if ner_label:
        collected = [c for c in collected if _type_matches(c, ner_label, nlp)]

    # Select and shuffle
    distractors = collected[:num_distractors]
    
    random.shuffle(distractors)
    return distractors
