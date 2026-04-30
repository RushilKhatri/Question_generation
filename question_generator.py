"""
question_generator.py — T5 Question Generation Orchestrator

Loads the fine-tuned T5-v1.1-small model and coordinates:
  • answer extraction / user-provided answers
  • question generation via beam search
  • MCQ / Short-Answer formatting
"""

import os
import random
import time
import re
from pathlib import Path

import torch
from transformers import T5ForConditionalGeneration, AutoTokenizer

from nlp_engine import load_nlp, extract_answers, compute_question_count
from distractor_generator import generate_distractors

# ── Constants ──────────────────────────────────────────────────────
_MODEL_DIR = Path(__file__).resolve().parent   # model files sit in repo root
_DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
_QUESTION_PREFIX = "generate question: "


# ───────────────────────────────────────────────────────────────────
#  Model / tokenizer singleton
# ───────────────────────────────────────────────────────────────────
_model     = None
_tokenizer = None
_nlp       = None


def _ensure_loaded():
    """Lazy-load model, tokenizer, and spaCy pipeline (once)."""
    global _model, _tokenizer, _nlp

    if _nlp is None:
        _nlp = load_nlp()

    if _model is None:
        t0 = time.perf_counter()
        print(f"[QG] Loading T5 model from {_MODEL_DIR} ...")
        _tokenizer = AutoTokenizer.from_pretrained(str(_MODEL_DIR))

        _model = T5ForConditionalGeneration.from_pretrained(
            str(_MODEL_DIR), torch_dtype=torch.float32
        ).to(_DEVICE)

        _model.eval()
        elapsed = time.perf_counter() - t0
        print(f"[QG] Model loaded on {_DEVICE} in {elapsed:.1f}s.")


# ───────────────────────────────────────────────────────────────────
#  Core T5 inference
# ───────────────────────────────────────────────────────────────────
def _generate_question(context: str, answer: str) -> str:
    """
    Generate a single question for *answer* given *context*.

    Input format matching training:
        ``generate question: <context> </s> answer: <answer>``
    """
    _ensure_loaded()

    # Clean up whitespace in context and answer
    ctx_clean = re.sub(r"\s+", " ", context.strip())
    ans_clean = re.sub(r"\s+", " ", answer.strip())

    # Build input in the EXACT format used during training
    source_text = f"{_QUESTION_PREFIX}{ctx_clean} </s> answer: {ans_clean}"

    inputs = _tokenizer(
        source_text,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    ).to(_DEVICE)

    with torch.no_grad():
        output_ids = _model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=64,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )

    question = _tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    # Post-process — capitalise & ensure trailing "?"
    if question:
        question = question[0].upper() + question[1:]
        if not question.endswith("?"):
            question += "?"
    return question


# ───────────────────────────────────────────────────────────────────
#  Deduplication helper
# ───────────────────────────────────────────────────────────────────
def _is_duplicate(new_q: str, existing: list[str], threshold: float = 0.7) -> bool:
    """Rough word-overlap duplicate check."""
    new_words = set(new_q.lower().split())
    for eq in existing:
        eq_words = set(eq.lower().split())
        if not new_words or not eq_words:
            continue
        overlap = len(new_words & eq_words) / max(len(new_words), len(eq_words))
        if overlap >= threshold:
            return True
    return False


# ───────────────────────────────────────────────────────────────────
#  Public orchestrator
# ───────────────────────────────────────────────────────────────────
def generate_questions(
    content: str,
    question_type: str = "Both",
    potential_answers: str = "",
) -> tuple[str, dict]:
    """
    End-to-end pipeline:

    Parameters
    ----------
    content : str
        User-provided passage / article text.
    question_type : str
        ``"MCQ"`` | ``"Short Answer"`` | ``"Both"``
    potential_answers : str
        Comma-separated answer strings (optional).  If blank the engine
        auto-extracts answers from *content* via NER + noun chunks.

    Returns
    -------
    (formatted_output, stats)
    """
    _ensure_loaded()

    if not content or not content.strip():
        return "⚠️ Please provide some content first.", {}

    # ── 1. Resolve answers ────────────────────────────────────────
    if potential_answers and potential_answers.strip():
        raw_answers = [a.strip() for a in potential_answers.split(",") if a.strip()]
        answers = []
        for ans in raw_answers:
            # Try to find NER label for user-supplied answer
            label = ""
            doc = _nlp(content)
            for ent in doc.ents:
                if ent.text.strip().lower() == ans.lower():
                    label = ent.label_
                    break
            answers.append({
                "text": ans,
                "type": "user_provided",
                "label": label,
                "start": content.lower().find(ans.lower()),
                "end": content.lower().find(ans.lower()) + len(ans),
            })
        answer_source = "user-provided"
    else:
        answers = extract_answers(content, _nlp)
        answer_source = "auto-extracted (NER + noun chunks)"

    if not answers:
        return ("⚠️ Could not identify any answer spans in the content. "
                "Try providing potential answers manually."), {}

    # ── 2. Compute question count ─────────────────────────────────
    q_count, stats = compute_question_count(content, answers, _nlp)
    stats["answer_source"] = answer_source
    stats["answers_used"] = [a["text"] for a in answers[:q_count]]

    # ── 3. Generate questions ─────────────────────────────────────
    selected = answers[:q_count]
    results: list[dict] = []
    seen_questions: list[str] = []

    for idx, ans_info in enumerate(selected):
        answer_text = ans_info["text"]
        # Skip if answer not actually in content
        if answer_text.lower() not in content.lower():
            continue

        t_q = time.perf_counter()
        question = _generate_question(content, answer_text)
        elapsed_q = time.perf_counter() - t_q
        print(f"[QG] Q{idx+1}/{len(selected)} for '{answer_text}' -> {elapsed_q:.1f}s")

        if not question or _is_duplicate(question, seen_questions):
            continue
        seen_questions.append(question)

        entry = {
            "question": question,
            "answer": answer_text,
            "answer_label": ans_info.get("label", ""),
        }

        # MCQ distractors
        if question_type in ("MCQ", "Both"):
            distractors = generate_distractors(
                answer_text, content, _nlp,
                ner_label=ans_info.get("label", ""),
                num_distractors=3,
                question=question,
            )
            options = distractors + [answer_text]
            random.shuffle(options)
            entry["options"] = options
            entry["correct_index"] = options.index(answer_text)

        results.append(entry)

    if not results:
        return ("⚠️ The model could not generate meaningful questions for this "
                "content. Try a longer passage or provide specific answers."), stats

    # ── 4. Format output ──────────────────────────────────────────
    output = _format_output(results, question_type)
    stats["questions_generated"] = len(results)
    return output, stats


# ───────────────────────────────────────────────────────────────────
#  Pretty-print helpers
# ───────────────────────────────────────────────────────────────────
_OPTION_LETTERS = "ABCDEFGHIJ"


def _format_output(results: list[dict], question_type: str) -> str:
    """Render questions as styled Markdown."""
    lines: list[str] = []
    lines.append("---")
    lines.append("")

    for i, r in enumerate(results, 1):
        q = r["question"]

        if question_type == "Short Answer":
            lines.append(f"### 📝 Question {i}  (Short Answer)")
            lines.append(f"**Q:** {q}")
            lines.append(f"")
            lines.append(f"**A:** {r['answer']}")
            lines.append("")
            lines.append("---")
            lines.append("")

        elif question_type == "MCQ":
            lines.append(f"### 📋 Question {i}  (MCQ)")
            lines.append(f"**{q}**")
            lines.append("")
            opts = r.get("options", [])
            correct_idx = r.get("correct_index", -1)
            for j, opt in enumerate(opts):
                letter = _OPTION_LETTERS[j]
                if j == correct_idx:
                    lines.append(f"  {letter}) **{opt}** ✅")
                else:
                    lines.append(f"  {letter}) {opt}")
            lines.append("")
            lines.append("---")
            lines.append("")

        else:  # Both
            lines.append(f"### 📋 Question {i}  (MCQ)")
            lines.append(f"**{q}**")
            lines.append("")
            opts = r.get("options", [])
            correct_idx = r.get("correct_index", -1)
            for j, opt in enumerate(opts):
                letter = _OPTION_LETTERS[j]
                if j == correct_idx:
                    lines.append(f"  {letter}) **{opt}** ✅")
                else:
                    lines.append(f"  {letter}) {opt}")
            lines.append("")
            lines.append(f"**Short Answer:** {r['answer']}")
            lines.append("")
            lines.append("---")
            lines.append("")

    return "\n".join(lines)
