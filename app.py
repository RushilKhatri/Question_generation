"""
app.py — Gradio UI for the T5 Question Generator

Launch with:  python app.py
Opens a local web server at http://localhost:7860
"""

import json
import os
import socket
import gradio as gr
from question_generator import generate_questions

# ── Custom CSS for a premium dark-glass look ──────────────────────
_CSS = """
/* ── Global ─────────────────────────────────────────── */
.gradio-container {
    max-width: 960px !important;
    margin: auto !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ── Header banner ──────────────────────────────────── */
#header-banner {
    text-align: center;
    padding: 28px 20px 16px;
    border-radius: 16px;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
    color: #fff;
    margin-bottom: 12px;
    box-shadow: 0 8px 30px rgba(99, 102, 241, .35);
}
#header-banner h1 { margin: 0 0 4px; font-size: 2rem; font-weight: 800; letter-spacing: -0.5px; }
#header-banner p  { margin: 0; opacity: .88; font-size: .95rem; }

/* ── Cards ──────────────────────────────────────────── */
.input-card, .output-card {
    border-radius: 14px !important;
    border: 1px solid rgba(99,102,241,.18) !important;
    box-shadow: 0 2px 12px rgba(0,0,0,.06) !important;
}

/* ── Generate button ────────────────────────────────── */
#generate-btn {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: #fff !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 0 !important;
    box-shadow: 0 4px 16px rgba(99,102,241,.30) !important;
    transition: transform .15s ease, box-shadow .15s ease !important;
}
#generate-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(99,102,241,.45) !important;
}

/* ── Output markdown ────────────────────────────────── */
#output-md h3 { color: #6366f1; }
#output-md hr { border-color: rgba(99,102,241,.15); }

/* ── Stats JSON ─────────────────────────────────────── */
#stats-json { font-size: .85rem !important; }

/* ── Footer ─────────────────────────────────────────── */
#footer-text {
    text-align: center;
    opacity: .55;
    font-size: .8rem;
    padding-top: 8px;
}
"""

# ── Sample content for quick demo ─────────────────────────────────
_SAMPLE_CONTENT = (
    "Delhi, officially known as the National Capital Territory of Delhi, "
    "is the capital of India and a union territory. Delhi has a population "
    "of over 20 million people, making it one of the most populous cities "
    "in the world. The city was founded by the Tomara dynasty in 736 AD "
    "and has served as a capital of several empires including the Delhi "
    "Sultanate and the Mughal Empire. Major landmarks include the Red Fort, "
    "Qutub Minar, India Gate, and Lotus Temple. The Delhi Metro, opened in "
    "2002, is one of the largest metro networks in India. Delhi is also "
    "known for its street food, historical monuments, and vibrant culture. "
    "Jawaharlal Nehru, the first Prime Minister of India, hoisted the "
    "national flag at the Red Fort on 15 August 1947, marking India's "
    "independence from British rule."
)


def _select_server_port() -> int:
    """Pick a free local port for Gradio, preferring a configured value."""
    preferred = os.getenv("GRADIO_SERVER_PORT")
    candidates = []
    if preferred:
        try:
            candidates.append(int(preferred))
        except ValueError:
            pass
    candidates.extend([7861, 7860])

    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ── Gradio event handler ─────────────────────────────────────────
def _on_generate(content: str, q_type: str, answers: str):
    """Called when the user clicks *Generate Questions*."""
    if not content or not content.strip():
        return "⚠️ Please paste or type some content first.", "{}"

    output, stats = generate_questions(content, q_type, answers)
    stats_str = json.dumps(stats, indent=2, ensure_ascii=False) if stats else "{}"
    return output, stats_str


# ── Theme (module-level so launch() can use it) ──────────────────
_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)


# ── Build the Gradio interface ────────────────────────────────────
def build_app() -> gr.Blocks:
    with gr.Blocks(title="QuizForge — AI Question Generator") as app:

        # ── Header ────────────────────────────────────────────────
        gr.HTML(
            '<div id="header-banner">'
            "  <h1>🧠 QuizForge</h1>"
            "  <p>AI-powered Question Generator &nbsp;·&nbsp; "
            "Fine-tuned T5 &nbsp;·&nbsp; MCQ &amp; Short Answer</p>"
            "</div>"
        )

        # ── Input section ─────────────────────────────────────────
        with gr.Group(elem_classes="input-card"):
            gr.Markdown("#### 📄 Input Content")
            content_box = gr.Textbox(
                label="Paste your passage / article here",
                placeholder="Enter or paste the content you want to generate questions from…",
                lines=10,
                max_lines=30,
                elem_id="content-input",
            )

            with gr.Row():
                q_type = gr.Radio(
                    choices=["MCQ", "Short Answer"],
                    value="MCQ",
                    label="Question Type",
                    elem_id="qtype-radio",
                )
                answers_box = gr.Textbox(
                    label="Potential Answers (optional)",
                    placeholder="e.g.  Delhi, 1947, Red Fort  — leave blank for auto-detect",
                    elem_id="answers-input",
                )

            generate_btn = gr.Button(
                "✨  Generate Questions",
                variant="primary",
                elem_id="generate-btn",
            )

            gr.Markdown(
                "<small>💡 <b>Tip:</b> Leave the answers field empty and the "
                "engine will automatically identify key facts using NER &amp; "
                "noun-chunk analysis.</small>"
            )

        # ── Output section ────────────────────────────────────────
        with gr.Group(elem_classes="output-card"):
            gr.Markdown("#### 📝 Generated Questions")
            output_md = gr.Markdown(
                value="*Your questions will appear here…*",
                elem_id="output-md",
            )

        # ── Stats accordion ───────────────────────────────────────
        with gr.Accordion("📊 NLP Analysis Stats", open=False):
            stats_json = gr.Code(
                label="Threshold & NLP metrics",
                language="json",
                elem_id="stats-json",
            )

        # ── Example button ────────────────────────────────────────
        with gr.Accordion("📌 Try a Demo Example", open=False):
            gr.Markdown("Click below to load a sample paragraph about **Delhi**.")
            example_btn = gr.Button("Load Delhi Example", size="sm")

            def _load_example():
                return _SAMPLE_CONTENT, "MCQ", ""

            example_btn.click(
                fn=_load_example,
                outputs=[content_box, q_type, answers_box],
            )

        # ── Footer ────────────────────────────────────────────────
        gr.HTML(
            '<p id="footer-text">'
            "Built with a fine-tuned T5-v1.1-small &nbsp;|&nbsp; "
            "spaCy NER &nbsp;|&nbsp; WordNet &nbsp;|&nbsp; Gradio"
            "</p>"
        )

        # ── Wire event ────────────────────────────────────────────
        generate_btn.click(
            fn=_on_generate,
            inputs=[content_box, q_type, answers_box],
            outputs=[output_md, stats_json],
        )

    return app


# ── Entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=_select_server_port(),
        share=False,
        show_error=True,
        theme=_THEME,
        css=_CSS,
    )
