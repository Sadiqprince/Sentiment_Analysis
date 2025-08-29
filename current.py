"""
Advanced Sentiment Analysis Dashboard (Streamlit)
------------------------------------------------
Features
- Text input box (single text)
- Image upload -> OCR (pytesseract) -> sentiment on extracted text
- Percent + verbal sentiment (Positive/Neutral/Negative)
- Emotion analysis (GoEmotions)
- Toxicity screening (optional)
- Keyphrase extraction (YAKE)
- Word Cloud
- Named Entity Recognition (NER)
- Optional summarization for long text
- Downloadable JSON report
"""

import io
import json
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
# import tesseract 
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import streamlit as st
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Optional deps; handle gracefully if missing
try:
    import pytesseract  # OCR
except Exception:  # pragma: no cover
    pytesseract = None

try:
    import yake  # keyphrase extraction
except Exception:  # pragma: no cover
    yake = None

from wordcloud import WordCloud
import matplotlib.pyplot as plt

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

# -----------------------------
# Config & Helpers
# -----------------------------
st.set_page_config(
    page_title="Advanced Sentiment Analysis",
    page_icon="🧠",
    layout="wide",
)

@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    model_id = "cardiffnlp/twitter-roberta-base-sentiment-latest"  # pos/neu/neg
    clf = pipeline("text-classification", model=model_id, top_k=None, truncation=True)
    return clf

@st.cache_resource(show_spinner=False)
def load_emotion_pipeline():
    # 28-label GoEmotions distilled
    model_id = "SamLowe/roberta-base-go_emotions"
    clf = pipeline("text-classification", model=model_id, top_k=None, truncation=True)
    labels = clf.model.config.id2label
    return clf, labels

@st.cache_resource(show_spinner=False)
def load_toxic_pipeline():
    model_id = "unitary/toxic-bert"  # multi-label toxicity
    clf = pipeline("text-classification", model=model_id, top_k=None, truncation=True)
    labels = clf.model.config.id2label
    return clf, labels

@st.cache_resource(show_spinner=False)
def load_ner_pipeline():
    model_id = "dslim/bert-base-NER"
    nlp = pipeline("ner", model=model_id, aggregation_strategy="simple")
    return nlp

@st.cache_resource(show_spinner=False)
def load_summarizer():
    model_id = "facebook/bart-large-cnn"
    summ = pipeline("summarization", model=model_id)
    return summ


def softmax_to_percent(scores: List[Dict[str, float]]) -> Dict[str, float]:
    """Convert HF return_all_scores to {label: percent} dict for pos/neu/neg."""
    out = {}
    for item in scores:
        out[item["label"].lower()] = round(float(item["score"]) * 100, 2)
    return out


def overall_label_from_scores(pcts: Dict[str, float]) -> Tuple[str, float]:
    label = max(pcts, key=pcts.get)
    return label.capitalize(), pcts[label]


def prettify_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t


def draw_wordcloud(text: str) -> plt.Figure:
    wc = WordCloud(width=1200, height=600, background_color="white").generate(text)
    fig = plt.figure(figsize=(8, 4.5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    return fig


def extract_keyphrases(text: str, max_k=10) -> List[Tuple[str, float]]:
    if not yake or not text:
        return []
    kw = yake.KeywordExtractor(lan="en", n=1, top=max_k)
    return kw.extract_keywords(text)


def run_ocr(img: Image.Image) -> str:
    if not pytesseract:
        return "[OCR unavailable: install pytesseract & Tesseract engine]"
    # Preprocess for better OCR
    gray = ImageOps.grayscale(img)
    sharp = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    text = pytesseract.image_to_string(sharp)
    return prettify_text(text)


@dataclass
class AnalysisResult:
    source: str
    text: str
    sentiment: Dict[str, float]
    overall_label: str
    overall_percent: float
    emotions: List[Tuple[str, float]]
    toxicity: List[Tuple[str, float]]
    keyphrases: List[Tuple[str, float]]
    entities: List[Dict]
    summary: str


# -----------------------------
# Sidebar: Settings
# -----------------------------
st.sidebar.title("⚙️ Settings")
use_emotions = st.sidebar.checkbox("Enable emotion analysis", value=True)
use_toxic = st.sidebar.checkbox("Enable toxicity check", value=False)
use_ner = st.sidebar.checkbox("Enable NER", value=False)
use_summary = st.sidebar.checkbox("Summarize long text (>400 chars)", value=False)

st.sidebar.markdown("---")
st.sidebar.caption("Tip: Disable heavy features on low resource machines.")

# Model warmup (lazy: only when needed)
sentiment_pipe = load_sentiment_pipeline()

# -----------------------------
# Header
# -----------------------------
st.title("🧠 Advanced Sentiment Analysis")
st.caption("Text ▶️ Sentiment ▶️ Emotions ▶️ Insights — with OCR for images")

# -----------------------------
# Tabs
# -----------------------------
text_tab, image_tab = st.tabs(["✍️ Text Input", "🖼️ Image OCR"])


# =============================
# Text tab
# =============================
with text_tab:
    st.subheader("Analyze Text")
    user_text = st.text_area("Enter text", placeholder="Type or paste text here…", height=160)
    colA, colB, colC = st.columns([1,1,1])
    with colA:
        analyze_btn = st.button("Analyze", use_container_width=True)
    with colB:
        clear_btn = st.button("Clear", use_container_width=True)
    with colC:
        demo_btn = st.button("Load demo", use_container_width=True)

    if demo_btn:
        user_text = (
            "I absolutely love this product! The design is elegant, the performance is outstanding, "
            "and customer support was super helpful. However, delivery was a bit slow."
        )
        st.session_state["demo_text_loaded"] = True
        st.experimental_rerun()

    if clear_btn:
        user_text = ""
        st.experimental_rerun()

    if user_text and analyze_btn:
        text = prettify_text(user_text)
        # Sentiment
        raw_scores = sentiment_pipe(text)[0]
        pcts = softmax_to_percent(raw_scores)
        label, pct = overall_label_from_scores(pcts)

        # Display
        st.markdown(f"### Overall: **{label}**  ({pct:.2f}%)")
        st.progress(int(pct))

        col1, col2, col3 = st.columns(3)
        col1.metric("Positive %", pcts.get("positive", 0.0))
        col2.metric("Neutral %", pcts.get("neutral", 0.0))
        col3.metric("Negative %", pcts.get("negative", 0.0))

        # Emotion analysis
        emotions = []
        if use_emotions:
            emo_pipe, emo_labels = load_emotion_pipeline()
            emo_scores = emo_pipe(text)[0]
            emotions = sorted([(e["label"], round(float(e["score"]) * 100, 2)) for e in emo_scores], key=lambda x: -x[1])
            st.markdown("#### Emotion Breakdown")
            emo_df = pd.DataFrame(emotions, columns=["Emotion", "Percent"]).head(8)
            st.bar_chart(emo_df.set_index("Emotion"))

        # Toxicity
        toxicity = []
        if use_toxic:
            tox_pipe, tox_labels = load_toxic_pipeline()
            tox_scores = tox_pipe(text)[0]
            toxicity = sorted([(t["label"], round(float(t["score"]) * 100, 2)) for t in tox_scores], key=lambda x: -x[1])
            st.markdown("#### Toxicity (Top 5)")
            tox_df = pd.DataFrame(toxicity, columns=["Label", "Percent"]).head(5)
            st.dataframe(tox_df, width="stretch")

        # Keyphrases
        keyphr = extract_keyphrases(text)
        if keyphr:
            st.markdown("#### Key Phrases")
            st.write(", ".join([k for k, _ in keyphr[:10]]))

        # Wordcloud
        try:
            st.markdown("#### Word Cloud")
            fig = draw_wordcloud(text)
            st.pyplot(fig, use_container_width=True)
        except Exception:
            st.info("WordCloud unavailable (missing dependency)")

        # NER
        entities = []
        if use_ner:
            ner = load_ner_pipeline()
            ents = ner(text)
            entities = [
                {"text": e["word"], "label": e["entity_group"], "score": round(float(e["score"]) * 100, 2)}
                for e in ents
            ]
            if entities:
                st.markdown("#### Named Entities")
                ent_df = pd.DataFrame(entities)
                st.dataframe(ent_df, width="stretch")

        # Summarize if long
        summary_text = ""
        if use_summary and len(text) > 400:
            with st.spinner("Summarizing…"):
                summ = load_summarizer()
                summary_text = summ(text, max_length=120, min_length=60, do_sample=False)[0]["summary_text"]
                st.markdown("#### Summary")
                st.write(summary_text)

        # Report
        result = AnalysisResult(
            source="text",
            text=text,
            sentiment=pcts,
            overall_label=label,
            overall_percent=pct,
            emotions=emotions,
            toxicity=toxicity,
            keyphrases=keyphr,
            entities=entities,
            summary=summary_text,
        )
        st.download_button(
            label="Download JSON Report",
            data=json.dumps(asdict(result), indent=2).encode("utf-8"),
            file_name="sentiment_report.json",
            mime="application/json",
        )


# =============================
# Image OCR tab
# =============================
with image_tab:
    st.subheader("Analyze Text from Image (OCR)")
    up = st.file_uploader("Upload image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"], accept_multiple_files=False)

    ocr_col1, ocr_col2 = st.columns([1,1])
    with ocr_col1:
        do_ocr = st.button("Extract & Analyze", use_container_width=True)
    with ocr_col2:
        st.caption("Tip: Clear backgrounds & sharp text work best.")

    if up and do_ocr:
        if not pytesseract:
            st.error("OCR not available. Please install pytesseract and Tesseract engine.")
        else:
            img = Image.open(up).convert("RGB")
            st.image(img, caption="Uploaded Image", use_column_width=True)

            with st.spinner("Running OCR…"):
                text = run_ocr(img)

            st.markdown("#### Extracted Text")
            st.code(text or "<no text detected>")

            if text:
                raw_scores = sentiment_pipe(text)[0]
                pcts = softmax_to_percent(raw_scores)
                label, pct = overall_label_from_scores(pcts)

                st.markdown(f"### Overall: **{label}**  ({pct:.2f}%)")
                st.progress(int(pct))

                c1, c2, c3 = st.columns(3)
                c1.metric("Positive %", pcts.get("positive", 0.0))
                c2.metric("Neutral %", pcts.get("neutral", 0.0))
                c3.metric("Negative %", pcts.get("negative", 0.0))

                emotions = []
                if use_emotions:
                    emo_pipe, emo_labels = load_emotion_pipeline()
                    emo_scores = emo_pipe(text)[0]
                    emotions = sorted([(e["label"], round(float(e["score"]) * 100, 2)) for e in emo_scores], key=lambda x: -x[1])
                    st.markdown("#### Emotion Breakdown")
                    emo_df = pd.DataFrame(emotions, columns=["Emotion", "Percent"]).head(8)
                    st.bar_chart(emo_df.set_index("Emotion"))

                keyphr = extract_keyphrases(text)
                if keyphr:
                    st.markdown("#### Key Phrases")
                    st.write(", ".join([k for k, _ in keyphr[:10]]))

                try:
                    st.markdown("#### Word Cloud")
                    fig = draw_wordcloud(text)
                    st.pyplot(fig, use_container_width=True)
                except Exception:
                    pass

                entities = []
                if use_ner:
                    ner = load_ner_pipeline()
                    ents = ner(text)
                    entities = [
                        {"text": e["word"], "label": e["entity_group"], "score": round(float(e["score"]) * 100, 2)}
                        for e in ents
                    ]
                    if entities:
                        st.markdown("#### Named Entities")
                        ent_df = pd.DataFrame(entities)
                        st.dataframe(ent_df, width="stretch")

                result = AnalysisResult(
                    source="image",
                    text=text,
                    sentiment=pcts,
                    overall_label=label,
                    overall_percent=pct,
                    emotions=emotions,
                    toxicity=[],
                    keyphrases=keyphr,
                    entities=entities,
                    summary="",
                )
                st.download_button(
                    label="Download JSON Report",
                    data=json.dumps(asdict(result), indent=2).encode("utf-8"),
                    file_name="sentiment_report_from_image.json",
                    mime="application/json",
                )

st.markdown("---")
st.caption("Models: cardiffnlp/twitter-roberta-base-sentiment-latest, SamLowe/roberta-base-go_emotions, unitary/toxic-bert, dslim/bert-base-NER, facebook/bart-large-cnn.")
