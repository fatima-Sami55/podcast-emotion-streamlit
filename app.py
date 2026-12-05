import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
from transformers import AutoModel, AutoTokenizer

st.set_page_config(
    page_title="Urdu Podcast Emotion & Trend Analyzer",
    page_icon="🎙️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
WEIGHTS_PATH = os.path.join(MODEL_DIR, "emotion_model.pt")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")

EMOTION_COLORS = {
    "neutral": "#64748B",
    "anger": "#DC2626",
    "happy": "#16A34A",
    "hopeful": "#0EA5E9",
    "sad": "#2563EB",
    "sarcastic": "#D97706",
    "contempt": "#9333EA",
    "excited": "#F59E0B",
    "surprise": "#EC4899",
    "sympathetic": "#14B8A6",
    "disgust": "#65A30D",
    "fear": "#4F46E5",
}


class EmotionMLP(nn.Module):
    """Lightweight residual MLP emotion classifier operating on frozen text embeddings."""

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 192, dropout: float = 0.3):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.res_block(h)
        return self.head(h)


@st.cache_resource(show_spinner="Loading encoder and emotion classifier (cached once)...")
def load_models():
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            "Model artifacts not found. Place `config.json` and `emotion_model.pt` inside `model/`."
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    encoder_name = cfg["encoder_name"]
    classes = cfg["classes"]

    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()

    classifier = EmotionMLP(
        in_dim=int(cfg["in_dim"]),
        num_classes=len(classes),
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    classifier.load_state_dict(state_dict)
    classifier.eval()

    return tokenizer, encoder, classifier, cfg


def predict_episode(df: pd.DataFrame, tokenizer, encoder, classifier, cfg: dict) -> pd.DataFrame:
    classes = cfg["classes"]
    max_len = int(cfg.get("max_length", 160))
    batch_size = 32

    texts = [
        str(t).strip() if pd.notna(t) and str(t).strip() else " "
        for t in df["transcript"].tolist()
    ]
    total = len(texts)
    all_probs = []

    progress = st.progress(0.0, text="Encoding clips and predicting emotions on CPU...")
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            hidden = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = F.normalize(emb, p=2, dim=1)

            logits = classifier(emb)
            probs = F.softmax(logits, dim=1).numpy()
            all_probs.append(probs)

            done = min(start + batch_size, total)
            progress.progress(done / total, text=f"Processed {done} / {total} clips...")

    progress.empty()
    prob_mat = np.vstack(all_probs)
    pred_idx = prob_mat.argmax(axis=1)

    out = df.copy()
    out["time_min"] = out["start_s"] / 60.0
    out["bin_5min"] = (out["start_s"] // 300).astype(int) * 5
    out["predicted_emotion"] = [classes[i] for i in pred_idx]
    out["confidence"] = prob_mat.max(axis=1).round(3)
    return out


def plot_five_min_trends(pred_df: pd.DataFrame):
    counts = pd.crosstab(pred_df["bin_5min"], pred_df["predicted_emotion"], normalize="index")
    counts = counts.sort_index()
    # Keep neutral plus up to top 5 active emotions for readable plotting
    top_emos = (
        pred_df["predicted_emotion"]
        .value_counts()
        .head(6)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for emo in top_emos:
        if emo in counts.columns:
            ax.plot(
                counts.index + 2.5,
                counts[emo].values,
                marker="o",
                linewidth=2,
                label=emo,
                color=EMOTION_COLORS.get(emo, None),
            )
    ax.set_title("Emotion Share per 5-Minute Bin")
    ax.set_xlabel("Episode Time (minutes)")
    ax.set_ylabel("Share of Clips")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_clip_timeline(pred_df: pd.DataFrame, classes: list[str]):
    present = [c for c in classes if c in set(pred_df["predicted_emotion"])]
    y_map = {c: i for i, c in enumerate(present)}

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for emo in present:
        sub = pred_df[pred_df["predicted_emotion"] == emo]
        ax.scatter(
            sub["time_min"],
            [y_map[emo]] * len(sub),
            label=emo,
            color=EMOTION_COLORS.get(emo, "#253577"),
            s=48,
            alpha=0.88,
        )
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present)
    ax.set_xlabel("Episode Time (minutes)")
    ax.set_title("Per-Clip Emotion Timeline")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def main():
    st.title("Urdu Podcast Emotion & Trend Analyzer")
    st.caption(
        "Upload a transcribed podcast episode CSV (with `start_s` and `transcript`) to classify clip emotions, "
        "visualize 5-minute emotion trends, and inspect the clip-by-clip timeline."
    )

    try:
        tokenizer, encoder, classifier, cfg = load_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "After running Phase 2 Colab notebook, copy `streamlit_bundle/config.json` and "
            "`streamlit_bundle/emotion_model.pt` into this app's `model/` folder."
        )
        st.stop()

    uploaded = st.file_uploader("Upload Episode CSV", type=["csv"])
    if uploaded is None:
        st.info("Select a CSV file containing at least `start_s` (seconds) and `transcript` columns to begin.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV file: {exc}")
        return

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    required = ["start_s", "transcript"]
    missing = [col for col in required if col not in raw_df.columns]
    if missing:
        st.error(
            f"Missing required column(s): **{', '.join(missing)}**. "
            f"Your CSV must include both `start_s` and `transcript`. "
            f"Found columns: `{', '.join(raw_df.columns)}`"
        )
        return

    if len(raw_df) == 0:
        st.error("The uploaded CSV has 0 rows.")
        return

    raw_df["start_s"] = pd.to_numeric(raw_df["start_s"], errors="coerce")
    if raw_df["start_s"].isna().all():
        st.error("Column `start_s` does not contain valid numeric timestamps (in seconds).")
        return
    raw_df["start_s"] = raw_df["start_s"].ffill().fillna(0.0)

    t0 = time.perf_counter()
    pred_df = predict_episode(raw_df, tokenizer, encoder, classifier, cfg)
    elapsed = time.perf_counter() - t0

    duration_min = pred_df["start_s"].max() / 60.0
    dominant_emo = pred_df["predicted_emotion"].value_counts().index[0]
    non_neutral = (pred_df["predicted_emotion"] != "neutral").mean() * 100.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clips Processed", f"{len(pred_df):,}")
    c2.metric("Episode Length", f"{duration_min:.1f} min")
    c3.metric("Dominant Emotion", dominant_emo)
    c4.metric("Non-Neutral Share", f"{non_neutral:.1f}%")
    c5.metric("CPU Inference Time", f"{elapsed:.1f} s")

    st.subheader("Emotion Trends Over Podcast (5-Minute Bins)")
    st.pyplot(plot_five_min_trends(pred_df), use_container_width=True)

    st.subheader("Per-Clip Emotion Timeline")
    st.pyplot(plot_clip_timeline(pred_df, cfg["classes"]), use_container_width=True)

    st.subheader("Clip-Level Predictions")
    display_cols = [c for c in ["segment_id", "start_s", "time_min", "predicted_emotion", "confidence", "transcript"] if c in pred_df.columns]
    st.dataframe(pred_df[display_cols], use_container_width=True, height=360)

    csv_bytes = pred_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Download Predictions CSV",
        data=csv_bytes,
        file_name="predicted_emotions.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
