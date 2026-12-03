"""Local interface for the fine-tuned XLM-RoBERTa Hinglish sentiment model.

From the project folder, after the libraries are installed:

    streamlit run app/streamlit_app.py

The app reads models/xlmr, which is the saved fine-tune. It does not train
and it does not download a new checkpoint. The first analysis loads the
weights on the CPU. Later sentences reuse that loaded model.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "xlmr"
MAX_LENGTH = 128
LABELS = ("negative", "neutral", "positive")

EXAMPLES = (
    ("Movie acchi thi", "Yeh movie bahut acchi thi, maja aa gaya"),
    ("Dil se thank you", "Dil se thank you, aapne bahut help ki"),
    ("Service bakwaas", "Service bakwaas thi, dobara nahi jaunga"),
    ("Khana bekar tha", "Khana bilkul bekar tha aur wait bhi bahut lamba"),
    ("Kal meeting hai", "Kal meeting hai shaam ko 5 baje"),
    ("Mausam theek hai", "Aaj mausam theek hai, na zyada garmi na thand"),
)

FAVICON = ROOT / "app" / "ms-favicon.png"
THEMES = {
    "light": {
        "page": (
            "radial-gradient(900px 420px at 8% -10%, rgba(196, 82, 42, 0.18), transparent 55%), "
            "radial-gradient(720px 380px at 100% 0%, rgba(31, 122, 77, 0.12), transparent 50%), "
            "#f4efe6"
        ),
        "ink": "#1c1916",
        "muted": "#5e564e",
        "card": "#fffdf8",
        "soft": "rgba(255, 253, 248, 0.86)",
        "line": "#e4d8c8",
        "track": "#efe7dc",
        "accent": "#c4522a",
        "accent-deep": "#9a3f1e",
        "accent-ink": "#fffaf6",
        "kicker": "#8a5a3a",
        "neg": "#b33b36",
        "neu": "#5d6b76",
        "pos": "#1f7a4d",
        "shadow": "rgba(70, 46, 24, 0.08)",
        "glow": "rgba(196, 82, 42, 0.28)",
        "bar": "rgba(244, 239, 230, 0.94)",
    },
    "dark": {
        "page": (
            "radial-gradient(880px 460px at 0% -8%, rgba(224, 122, 69, 0.28), transparent 56%), "
            "radial-gradient(680px 400px at 100% 0%, rgba(93, 206, 147, 0.14), transparent 48%), "
            "#12100e"
        ),
        "ink": "#f6f0e8",
        "muted": "#c3b5a6",
        "card": "#241f1b",
        "soft": "rgba(36, 31, 27, 0.92)",
        "line": "#4a4036",
        "track": "#3a322b",
        "accent": "#e88855",
        "accent-deep": "#f0a070",
        "accent-ink": "#1a120e",
        "kicker": "#e7b089",
        "neg": "#ff8d84",
        "neu": "#a9b8c6",
        "pos": "#5dce93",
        "shadow": "rgba(0, 0, 0, 0.35)",
        "glow": "rgba(232, 136, 85, 0.45)",
        "bar": "rgba(18, 16, 14, 0.94)",
    },
}

def page_style(mode: str) -> str:
    """Return the page CSS for the light or dark theme."""
    theme = THEMES[mode]
    variables = "\n".join(
        f"    --{name}: {value};" for name, value in theme.items() if name != "page"
    )
    return f"""
<style>
  .stApp {{
{variables}
    background: {theme["page"]} !important;
    color: var(--ink);
  }}
{BASE_CSS}
</style>
"""


BASE_CSS = """
  header[data-testid="stHeader"] {
    background: transparent;
  }
  div[data-testid="stToolbar"] {
    display: none;
  }
  footer[data-testid="stFooter"],
  div[data-testid="stStatusWidget"] {
    display: none;
  }
  section.main > div.block-container,
  div[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    width: 100% !important;
    padding-top: 1.6rem;
    padding-bottom: 8.5rem;
    padding-left: 1.35rem !important;
    padding-right: 1.35rem !important;
  }
  .mast {
    margin: 0 0 1.5rem 0;
    animation: rise 0.55s ease both;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-height: 3.4rem;
  }
  .logo {
    display: grid;
    width: 3.15rem;
    height: 3.15rem;
    place-items: center;
    border-radius: 1rem;
    background: linear-gradient(145deg, var(--accent-deep), var(--accent));
    color: var(--accent-ink);
    font-family: Fraunces, Georgia, serif;
    font-size: 1.15rem;
    font-weight: 640;
    letter-spacing: -0.04em;
    box-shadow: 0 10px 24px var(--glow);
    animation: glow 3.4s ease-in-out infinite;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
  }
  .logo:hover {
    transform: translateY(-3px) rotate(-8deg) scale(1.06);
    box-shadow: 0 16px 28px var(--glow);
  }
  .eyebrow {
    margin: 0;
    color: var(--kicker);
    font-size: 0.78rem;
    font-weight: 650;
    letter-spacing: 0.16em;
    text-transform: uppercase;
  }
  .mast h1 {
    margin: 0.85rem 0 0 0;
    color: var(--ink);
    font-family: Fraunces, Georgia, serif;
    font-size: 3.15rem;
    font-weight: 560;
    letter-spacing: -0.03em;
    line-height: 1.02;
  }
  .lede {
    max-width: none;
    margin: 0.85rem 0 0 0;
    color: var(--muted);
    font-size: 1.12rem;
    line-height: 1.5;
  }
  .class-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1.15rem;
  }
  .class-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.7rem 0.28rem 0.45rem;
    border-radius: 999px;
    background: var(--soft);
    color: var(--ink);
    border: 1px solid var(--line);
    font-size: 0.92rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
  }
  .class-pill:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 16px var(--shadow);
  }
  .dot {
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 999px;
  }
  .dot-negative { background: var(--neg); }
  .dot-neutral { background: var(--neu); }
  .dot-positive { background: var(--pos); }
  .field-label {
    margin: 0.35rem 0 0.35rem 0;
    color: var(--ink);
    font-size: 0.98rem;
    font-weight: 650;
  }
  div[data-testid="stTextArea"] textarea {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 18px;
    color: var(--ink);
    font-size: 1.12rem;
    line-height: 1.55;
    padding: 0.9rem 1rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
  }
  div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 4px var(--glow);
  }
  div[data-testid="stHorizontalBlock"] {
    gap: 0.55rem;
  }
  button[data-testid="stBaseButton-secondary"] {
    background: var(--card);
    border: 1px solid var(--line);
    color: var(--ink);
    font-weight: 560;
    min-height: 2.7rem;
    white-space: nowrap;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, background 0.2s ease;
  }
  button[data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--accent);
    color: var(--accent);
    transform: translateY(-3px);
    box-shadow: 0 10px 18px var(--shadow);
  }
  button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(180deg, var(--accent-deep), var(--accent));
    border: 1px solid var(--accent);
    color: var(--accent-ink);
    font-weight: 650;
    min-height: 3rem;
    letter-spacing: 0.01em;
    transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
  }
  button[data-testid="stBaseButton-primary"]:hover {
    color: var(--accent-ink);
    transform: translateY(-3px);
    box-shadow: 0 14px 24px var(--glow);
    filter: saturate(1.08);
  }
  .st-key-theme-light button,
  .st-key-theme-dark button {
    min-height: 2.35rem;
    border-radius: 999px;
  }
  div[data-testid="stAlert"] {
    border: none;
    border-radius: 16px;
  }
  .result {
    margin-top: 0.4rem;
    padding: 1.25rem 1.3rem 1.15rem;
    border-radius: 22px;
    background: var(--card);
    box-shadow: inset 0 0 0 1px var(--line), 0 16px 40px var(--shadow);
    animation: rise 0.45s ease both;
  }
  .result-negative { box-shadow: inset 4px 0 0 var(--neg), 0 16px 40px var(--shadow); }
  .result-neutral { box-shadow: inset 4px 0 0 var(--neu), 0 16px 40px var(--shadow); }
  .result-positive { box-shadow: inset 4px 0 0 var(--pos), 0 16px 40px var(--shadow); }
  .kicker {
    margin: 0;
    color: var(--kicker);
    font-size: 0.75rem;
    font-weight: 650;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }
  .result h2 {
    margin: 0.2rem 0 0 0;
    font-family: Fraunces, Georgia, serif;
    font-size: 2.5rem;
    font-weight: 560;
    letter-spacing: -0.03em;
    line-height: 1.05;
  }
  .result-negative h2 { color: var(--neg); }
  .result-neutral h2 { color: var(--neu); }
  .result-positive h2 { color: var(--pos); }
  .confidence {
    margin: 0.25rem 0 1rem 0;
    color: var(--muted);
    font-size: 1.02rem;
  }
  .meter { margin-top: 0.75rem; }
  .meter-row {
    display: flex;
    justify-content: space-between;
    color: var(--ink);
    font-size: 0.95rem;
    font-weight: 600;
  }
  .track {
    height: 0.48rem;
    margin-top: 0.32rem;
    overflow: hidden;
    border-radius: 999px;
    background: var(--track);
  }
  .fill {
    height: 100%;
    border-radius: 999px;
    transform-origin: left center;
    animation: grow 0.7s ease both;
  }
  .meter-negative .fill { background: var(--neg); }
  .meter-neutral .fill { background: var(--neu); }
  .meter-positive .fill { background: var(--pos); }
  .scored {
    margin: 1.05rem 0 0.15rem 0;
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 650;
    letter-spacing: 0.12em;
    text-transform: uppercase;
  }
  .quote {
    margin: 0;
    color: var(--ink);
    font-size: 1.05rem;
    line-height: 1.45;
  }
  .fine {
    margin: 0.7rem 0 0 0;
    color: var(--muted);
    font-size: 0.9rem;
  }
  .page-note {
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--line);
    color: var(--muted);
  }
  .site-footer {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    z-index: 30;
    margin: 0;
    padding: 0.75rem 1.25rem 0.9rem;
    border-top: 1px solid var(--line);
    background: var(--bar);
    color: var(--muted);
    text-align: center;
    backdrop-filter: blur(12px);
  }
  .footer-title {
    margin: 0;
    color: var(--ink);
    font-family: Fraunces, Georgia, serif;
    font-size: 1.15rem;
    font-weight: 560;
  }
  .footer-line {
    margin: 0.2rem 0 0 0;
    font-size: 0.98rem;
  }
  .footer-note {
    margin: 0.45rem 0 0 0;
    font-size: 0.92rem;
    line-height: 1.45;
  }
  .footer-credit {
    margin: 0;
    color: var(--ink);
    font-family: Fraunces, Georgia, serif;
    font-size: 1.02rem;
    line-height: 1.35;
  }
  .footer-credit + .footer-credit {
    margin-top: 0.12rem;
    color: var(--muted);
    font-family: "Source Sans 3", "Source Sans Pro", sans-serif;
    font-size: 0.95rem;
  }
  [data-testid="stAppViewContainer"],
  section.main,
  div[data-testid="stMainBlockContainer"] {
    background: transparent;
  }
  div[data-testid="stTextArea"] textarea::placeholder {
    color: var(--muted);
  }
  @keyframes rise {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: none; }
  }
  @keyframes glow {
    0%, 100% { box-shadow: 0 8px 18px var(--glow); }
    50% { box-shadow: 0 14px 28px var(--glow); }
  }
  @keyframes grow {
    from { transform: scaleX(0); }
    to { transform: scaleX(1); }
  }
  @media (prefers-reduced-motion: reduce) {
    .logo, .mast, .result, .fill,
    button[data-testid="stBaseButton-secondary"],
    button[data-testid="stBaseButton-primary"] {
      animation: none;
      transition: none;
    }
  }
"""


def input_error(text: str) -> str | None:
    """Return a message when the box should not be sent to the model."""
    if text is None or not str(text).strip():
        return "Enter a Hinglish sentence, then press Analyze."
    return None


@st.cache_resource(show_spinner=False)
def load_classifier() -> tuple[object, object]:
    """Load the saved tokenizer and classification head once."""
    if not (MODEL_DIR / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Saved weights were not found at {MODEL_DIR}. "
            "Run the XLM-RoBERTa training notebook before starting the app."
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    model.to(torch.device("cpu"))
    model.eval()
    label_map = {int(key): value.lower() for key, value in model.config.id2label.items()}
    if [label_map[index] for index in range(3)] != list(LABELS):
        raise RuntimeError(f"This model does not use the expected labels: {label_map}")
    return tokenizer, model


def predict(text: str) -> dict:
    """Return the three class probabilities for one sentence."""
    tokenizer, model = load_classifier()
    cleaned = text.strip()
    full_ids = tokenizer(cleaned, add_special_tokens=True, truncation=False)["input_ids"]
    encoded = tokenizer(
        cleaned,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**encoded).logits
    probabilities = torch.softmax(logits.float(), dim=-1)[0]
    scores = {label: float(probabilities[index]) for index, label in enumerate(LABELS)}
    predicted = max(LABELS, key=lambda label: scores[label])
    return {
        "text": cleaned,
        "label": predicted,
        "scores": scores,
        "truncated": len(full_ids) > MAX_LENGTH,
    }


def use_example(sentence: str) -> None:
    """Fill the box from a button. Streamlit runs this before the page is drawn."""
    st.session_state.sentence = sentence
    st.session_state.analysis = None


def render_result(result: dict) -> None:
    label = result["label"]
    bars = []
    for class_name in LABELS:
        score = result["scores"][class_name]
        bars.append(
            "<div class='meter meter-"
            f"{class_name}'>"
            "<div class='meter-row'>"
            f"<span>{html.escape(class_name.title())}</span>"
            f"<span>{score:.1%}</span>"
            "</div>"
            f"<div class='track'><div class='fill' style='width:{score * 100:.2f}%'></div></div>"
            "</div>"
        )
    note = ""
    if result["truncated"]:
        note = (
            "<p class='fine'>Only the first 128 tokens were scored. "
            "The rest of a very long sentence is left out.</p>"
        )
    st.html(
        (
            f"<section class='result result-{label}'>"
            "<p class='kicker'>Prediction</p>"
            f"<h2>{html.escape(label.title())}</h2>"
            f"<p class='confidence'>{result['scores'][label]:.1%} confidence</p>"
            f"<div class='meters'>{''.join(bars)}</div>"
            "<p class='scored'>Scored sentence</p>"
            f"<p class='quote'>{html.escape(result['text'])}</p>"
            f"{note}"
            "</section>"
        )
    )


def render_footer() -> None:
    st.html(
        (
            "<div class='page-note'>"
            "<p class='footer-title'>Hinglish sentiment</p>"
            "<p class='footer-line'>Fine-tuned XLM-RoBERTa · positive, negative, and neutral</p>"
            "<p class='footer-note'>The first analysis loads the saved model on the CPU. "
            "Later sentences reuse it.</p>"
            "</div>"
            "<footer class='site-footer'>"
            "<p class='footer-credit'>Made with love by Manya Shukla, 2026</p>"
            "<p class='footer-credit'>SOE · for Krishnan Sir's project — NLP</p>"
            "</footer>"
        )
    )


def set_theme(mode: str) -> None:
    """Remember the chosen light or dark theme."""
    st.session_state.theme = mode


def main() -> None:
    st.set_page_config(
        page_title="Hinglish sentiment",
        page_icon=str(FAVICON),
        layout="wide",
    )
    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    st.html(page_style(st.session_state.theme))
    brand, switch = st.columns([5, 2.1], vertical_alignment="center")
    with brand:
        st.html(
            (
                "<div class='brand'>"
                "<div class='logo' aria-hidden='true'>MS</div>"
                "<p class='eyebrow'>Hinglish sentiment</p>"
                "</div>"
            )
        )
    with switch:
        light, dark = st.columns(2)
        light.button(
            "Light",
            key="theme-light",
            type="primary" if st.session_state.theme == "light" else "secondary",
            use_container_width=True,
            on_click=set_theme,
            args=("light",),
        )
        dark.button(
            "Dark",
            key="theme-dark",
            type="primary" if st.session_state.theme == "dark" else "secondary",
            use_container_width=True,
            on_click=set_theme,
            args=("dark",),
        )
    st.html(
        (
            "<header class='mast'>"
            "<h1>Read the feeling in one sentence.</h1>"
            "<p class='lede'>Score a Hinglish sentence with the fine-tuned "
            "XLM-RoBERTa model saved in this project.</p>"
            "<div class='class-row'>"
            "<span class='class-pill'><span class='dot dot-negative'></span>Negative</span>"
            "<span class='class-pill'><span class='dot dot-neutral'></span>Neutral</span>"
            "<span class='class-pill'><span class='dot dot-positive'></span>Positive</span>"
            "</div>"
            "</header>"
        )
    )

    opening_sentence = "hey gorgerous manya shukla"
    if st.session_state.get("sentence_prefill") != opening_sentence:
        st.session_state.sentence = opening_sentence
        st.session_state.sentence_prefill = opening_sentence

    st.html("<p class='field-label'>Sentence</p>")
    st.text_area(
        "Sentence",
        height=110,
        placeholder="Type a Hinglish sentence, or choose an example below.",
        label_visibility="collapsed",
        key="sentence",
    )

    st.html("<p class='field-label'>Examples</p>")
    columns = st.columns(3)
    for index, (short, sentence) in enumerate(EXAMPLES):
        columns[index % 3].button(
            short,
            key=f"example-{index}",
            use_container_width=True,
            on_click=use_example,
            args=(sentence,),
        )

    if st.button("Analyze", type="primary", use_container_width=True):
        message = input_error(st.session_state.sentence)
        if message:
            st.session_state.analysis = {"ok": False, "kind": "empty", "message": message}
        else:
            try:
                with st.spinner("Scoring the sentence..."):
                    st.session_state.analysis = {"ok": True, "result": predict(st.session_state.sentence)}
            except FileNotFoundError as error:
                st.session_state.analysis = {"ok": False, "kind": "error", "message": str(error)}
            except Exception as error:
                st.session_state.analysis = {
                    "ok": False,
                    "kind": "error",
                    "message": f"The sentence could not be scored. {error}",
                }

    analysis = st.session_state.get("analysis")
    if analysis and not analysis["ok"]:
        if analysis.get("kind") == "empty":
            st.warning(analysis["message"])
        else:
            st.error(analysis["message"])
    elif analysis and analysis["ok"]:
        render_result(analysis["result"])
    render_footer()


if __name__ == "__main__":
    main()
