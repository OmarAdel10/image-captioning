"""Streamlit demo for the image captioning model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from captioning.config import Config, get_device  # noqa: E402
from captioning.inference.predictor import CaptionPredictor  # noqa: E402
from captioning.viz.attention_map import attention_overlay  # noqa: E402

CONFIG = Config()
DEVICE = get_device()
MODEL_NAMES = ["attention", "baseline"]

st.set_page_config(
    page_title="Image Captioning Studio",
    page_icon="🖼️",
    layout="wide",
)


def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_predictor(model_name: str, checkpoint: str) -> CaptionPredictor | Exception | None:
    path = Path(checkpoint)
    if not path.exists():
        return None
    try:
        return CaptionPredictor.from_checkpoint(path, DEVICE)
    except Exception as error:  # pragma: no cover - surfaced in the UI
        return error


def checkpoint_status(model_name: str) -> bool:
    return CONFIG.checkpoint_path(model_name).exists()


def device_label() -> str:
    if DEVICE.type == "cuda":
        return f"CUDA · {torch.cuda.get_device_name(0)}"
    return DEVICE.type.upper()


st.sidebar.title("Image Captioning Studio")
st.sidebar.caption("CNN encoder · Bahdanau attention · LSTM decoder")
st.sidebar.write(f"Device: **{device_label()}**")
for name in MODEL_NAMES:
    status = "✅ ready" if checkpoint_status(name) else "⏳ not trained"
    st.sidebar.write(f"{name}: {status}")
st.sidebar.divider()
st.sidebar.caption("Flickr8k · ResNet50 features · beam search")

tab_caption, tab_metrics, tab_gallery, tab_about = st.tabs(
    ["Caption Studio", "Training & Metrics", "Gallery", "About"]
)

# ---------------------------------------------------------------------------
# Caption Studio
# ---------------------------------------------------------------------------
with tab_caption:
    st.header("Caption Studio")
    st.write("Upload an image or pick a test image, then generate a caption.")

    source = st.radio("Image source", ["Upload", "Test sample"], horizontal=True)
    image: Image.Image | None = None
    image_label = ""

    if source == "Upload":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            image_label = uploaded.name
    else:
        splits = load_json(CONFIG.splits_path) or {}
        test_ids = (splits.get("test") or [])[:24]
        if test_ids:
            image_id = st.selectbox("Test image", test_ids)
            image_path = CONFIG.images_dir / image_id
            if image_path.exists():
                image = Image.open(image_path).convert("RGB")
                image_label = image_id
        else:
            st.info("No test split yet. Run `python scripts/download_data.py` first.")

    left, right = st.columns([1, 1])
    with left:
        if image is not None:
            st.image(image, caption=image_label, use_container_width=True)
    with right:
        model_name = st.radio("Model", MODEL_NAMES, horizontal=True)
        beam_size = st.slider("Beam size", min_value=1, max_value=5, value=3)
        ready = checkpoint_status(model_name)
        if not ready:
            st.warning(f"No checkpoint for `{model_name}` yet. Train it first.")
        generate = st.button(
            "Generate caption", type="primary", disabled=not ready or image is None
        )

    if generate and image is not None:
        predictor = load_predictor(model_name, str(CONFIG.checkpoint_path(model_name)))
        if isinstance(predictor, Exception):
            st.error(f"Could not load checkpoint: {predictor}")
        elif predictor is None:
            st.error("Checkpoint missing.")
        else:
            with st.spinner("Looking at the image..."):
                result = predictor.predict(image, beam_size=beam_size)
            st.session_state["result"] = {**result, "image": image, "model": model_name}

    result = st.session_state.get("result")
    if result:
        st.divider()
        st.subheader("Generated caption")
        st.markdown(f"### {result['caption'] or '(empty)'}")
        cols = st.columns(3)
        cols[0].metric("Latency", f"{result['latency_ms']:.0f} ms")
        cols[1].metric("Feature pass", f"{result['feature_ms']:.0f} ms")
        cols[2].metric("Log score", f"{result['score']:.1f}")

        if result.get("beams"):
            with st.expander("Beam candidates"):
                for index, beam in enumerate(result["beams"], start=1):
                    st.write(f"{index}. {beam['caption']}  ·  score {beam['score']:.2f}")

        attention = result.get("attention")
        words = result.get("words") or []
        if attention is not None and words:
            st.subheader("Where the model looked")
            word_index = st.select_slider(
                "Word", options=list(range(len(words))), format_func=lambda index: words[index]
            )
            weights = attention[min(word_index, len(attention) - 1)]
            overlay = attention_overlay(result["image"], weights, image_size=CONFIG.image_size)
            st.image(
                overlay, caption=f"Attention for '{words[word_index]}'", use_container_width=True
            )
            st.caption(
                "Red = high attention, blue = low attention. "
                "Each word can focus on a different region."
            )
        elif result.get("model") == "baseline":
            st.info("The baseline has no spatial attention to visualise.")

# ---------------------------------------------------------------------------
# Training & Metrics
# ---------------------------------------------------------------------------
with tab_metrics:
    st.header("Training & Metrics")
    metrics = {name: load_json(CONFIG.metrics_path(name)) for name in MODEL_NAMES}
    histories = {name: load_json(CONFIG.history_path(name)) for name in MODEL_NAMES}

    if not any(metrics.values()):
        st.info("No evaluation artifacts yet. Train and evaluate a model first.")
    else:
        rows = []
        for name in MODEL_NAMES:
            item = metrics.get(name)
            if not item:
                continue
            rows.append(
                {
                    "model": name,
                    "BLEU-1": item["bleu"]["bleu1"],
                    "BLEU-2": item["bleu"]["bleu2"],
                    "BLEU-3": item["bleu"]["bleu3"],
                    "BLEU-4": item["bleu"]["bleu4"],
                    "perplexity": item["perplexity"],
                    "params": item["trainable_params"],
                    "latency (ms)": item["latency_ms_mean"],
                }
            )
        st.subheader("Ablation")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if len(rows) == 2:
            attention_row = next(row for row in rows if row["model"] == "attention")
            baseline_row = next(row for row in rows if row["model"] == "baseline")
            delta = attention_row["BLEU-4"] - baseline_row["BLEU-4"]
            st.success(
                f"Attention changes BLEU-4 by {delta:+.3f} and perplexity by "
                f"{attention_row['perplexity'] - baseline_row['perplexity']:+.2f}."
            )

        available_histories = {name: item for name, item in histories.items() if item}
        if available_histories:
            st.subheader("Learning curves")
            figure, axes = plt.subplots(1, 2, figsize=(12, 4))
            for name, history in available_histories.items():
                epochs = [record["epoch"] for record in history["epochs"]]
                axes[0].plot(
                    epochs,
                    [record["train_loss"] for record in history["epochs"]],
                    linestyle="--",
                    label=f"{name} train",
                )
                axes[0].plot(
                    epochs,
                    [record["val_loss"] for record in history["epochs"]],
                    label=f"{name} val",
                )
                axes[1].plot(
                    epochs,
                    [record["val_ppl"] for record in history["epochs"]],
                    label=f"{name} val",
                )
            axes[0].set_title("Cross-entropy loss")
            axes[0].set_xlabel("epoch")
            axes[0].legend()
            axes[1].set_title("Validation perplexity")
            axes[1].set_xlabel("epoch")
            axes[1].legend()
            st.pyplot(figure)
            plt.close(figure)

        st.subheader("Dataset")
        stats = load_json(CONFIG.stats_path)
        if stats:
            columns = st.columns(3)
            columns[0].metric("Train images", stats["splits"]["train"])
            columns[1].metric("Val images", stats["splits"]["val"])
            columns[2].metric("Test images", stats["splits"]["test"])
            st.json(stats["caption_length"])
        else:
            st.caption("Run scripts/download_data.py to generate dataset stats.")

# ---------------------------------------------------------------------------
# Gallery
# ---------------------------------------------------------------------------
with tab_gallery:
    st.header("Gallery")
    st.write("Best and worst captions from the test set, with BLEU-4 per image.")
    if not any(CONFIG.predictions_path(name).exists() for name in MODEL_NAMES):
        st.info("No predictions yet. Run scripts/evaluate.py after training.")
    else:
        model_name = st.radio("Predictions from", MODEL_NAMES, horizontal=True, key="gallery_model")
        predictions = load_json(CONFIG.predictions_path(model_name)) or []
        if not predictions:
            st.warning("No predictions for this model.")
        else:
            order = st.radio("Show", ["Best", "Worst"], horizontal=True)
            count = st.slider("How many", 3, 24, 9, step=3)
            chosen = predictions[:count] if order == "Best" else predictions[-count:][::-1]
            for row in range(0, len(chosen), 3):
                columns = st.columns(3)
                for column, item in zip(columns, chosen[row : row + 3], strict=False):
                    path = CONFIG.images_dir / item["image_id"]
                    with column:
                        if path.exists():
                            st.image(str(path), use_container_width=True)
                        st.markdown(f"**{item['hypothesis']}**")
                        st.caption(f"BLEU-4: {item['bleu4']:.3f}")
                        with st.expander("References"):
                            for reference in item["references"]:
                                st.write(f"- {reference}")

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
with tab_about:
    st.header("About")
    st.markdown("""
        **Image Captioning Studio** generates a sentence for an image with a
        CNN encoder, additive attention, and an LSTM decoder.

        ### Architecture

        - **Encoder:** frozen ImageNet ResNet50 produces a 7×7×2048 feature map.
        - **Projection:** each of the 49 regions is projected to 512 dimensions.
        - **Attention:** at every word, the decoder scores all 49 regions:

        $$e_{t,i} = v^\\top \\tanh(W_h h_{t-1} + W_f f_i)$$

        $$\\alpha_{t,i} = \\mathrm{softmax}(e_{t,i}), \\qquad
        c_t = \\sum_i \\alpha_{t,i} f_i$$

        - **Decoder:** an LSTM consumes the previous word embedding and the
          attention context, then predicts the next word.
        - **Search:** greedy when beam size is 1, beam search otherwise.
        - **Baseline:** the same decoder with a mean-pooled image vector and no
          spatial attention. The ablation isolates attention's contribution.

        ### Reproduce

        ```bash
        python scripts/download_data.py
        python scripts/extract_features.py
        python scripts/train.py --model attention
        python scripts/train.py --model baseline
        python scripts/evaluate.py --model attention
        python scripts/evaluate.py --model baseline
        streamlit run app/streamlit_app.py
        ```

        ### Lab mapping

        | Lab | Topic | Where it appears |
        | --- | --- | --- |
        | 1 | Data cleaning / stats | caption cleaning, corrupt-image filtering, splits, stats |
        | 2 | ANN training | loss, optimizer, epochs, batches |
        | 3 | Regularization | dropout, weight decay, early stopping, LR schedule |
        | 4 | CNN feature maps | 7×7 spatial grid from ResNet50 |
        | 6 | Transfer learning | pretrained frozen ResNet50 |
        | 7 | Fine-tuning / localization | attention as learned localization, frozen vs fine-tuned |
        | 8 | RNN / BPTT | sequence decoder, teacher forcing, gradient clipping |
        | 9 | LSTM | gated decoder cell |

        ### Limitations

        - Flickr8k captions are short and repetitive; BLEU is a proxy, not truth.
        - Frozen ImageNet features miss some fine-grained distinctions.
        - Beam search improves fluency at the cost of latency.
        """)
