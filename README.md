# Image Captioning Studio

CNN encoder + **LSTM decoder with Bahdanau attention** image captioner, built as a 4th-year deep-learning course project. Upload an image, generate a caption, and see exactly where the model looked via per-word attention heatmaps. Includes a no-attention baseline for an apples-to-apples ablation study, BLEU metrics, training/evaluation curves, and a Streamlit demo app.

## What the professor asked for

> "أنت في سنة رابعة جامعة، البروجيكت دا بسيط. خليه أقوى وزود فيه حاجات من السكاشن."

Translation: *"You're a 4th-year university student; this project is too simple. Make it stronger and add things from the course labs/sections."*

This project answers that by moving from a single-image classifier to a **full encoder–decoder captioning pipeline with attention**, evaluated against an ablation baseline, using techniques directly from the labs:

| Lab | Technique used |
|-----|----------------|
| Lab 1 | Data cleaning, corrupted-image filtering, train/val/test splits, dataset stats |
| Lab 2 | Training loop, loss, optimizer, epochs/batches |
| Lab 3 | Dropout, weight decay (L2), early stopping, LR scheduling |
| Lab 4 | CNN feature maps (7×7 grid from ResNet50) |
| Lab 6 | Pretrained ResNet50, transfer learning, frozen encoder |
| Lab 7 | Feature extraction vs fine-tuning, attention as localization |
| Lab 8 | Sequence modeling, teacher forcing, gradient clipping |
| Lab 9 | LSTM gates/cell state |

## Repo structure

```
image-captioning/
├── src/captioning/            # package: data, models, train, inference, viz
├── app/streamlit_app.py       # Streamlit demo (4 tabs)
├── scripts/                   # CLI: download_data, extract_features, train, evaluate
├── tests/                     # pytest unit tests (CPU, no dataset/GPU needed)
├── artifacts/                 # gitignored: features, checkpoints, reports
├── data/flickr8k/             # gitignored: downloaded Flickr8k dataset
├── pyproject.toml             # uv-managed deps, ruff/black, pytest
├── .github/workflows/ci.yml   # CI (CPU-only tests + lint)
└── README.md
```

## Quick start

```bash
# 1. Create venv (Python 3.12 via uv) and install
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'

# 2. Download + prepare Flickr8k (images + captions), build vocab + stats
python scripts/download_data.py

# 3. Extract ResNet50 image features once (needs CUDA for speed)
python scripts/extract_features.py --device cuda

# 4. Train both models
python scripts/train.py --model attention --device cuda
python scripts/train.py --model baseline --device cuda

# 5. Evaluate both models (writes metrics + predictions + ablation table)
python scripts/evaluate.py --model attention --checkpoint artifacts/checkpoints/attention.pt --device cuda
python scripts/evaluate.py --model baseline --checkpoint artifacts/checkpoints/baseline.pt --device cuda

# 6. Run the demo app
streamlit run app/streamlit_app.py
```

### Tests (CPU-only, no dataset/GPU needed)

```bash
pytest
```

## Results (Flickr8k test set)

| Model | BLEU-1 | BLEU-4 | Perplexity | Params | Latency |
|-------|--------|--------|------------|--------|---------|
| Attention LSTM | 0.640 | **0.226** | 17.42 | 6.67M | 30ms |
| No-attention baseline | 0.633 | 0.223 | **16.38** | 6.15M | **16ms** |

- Attention gives a small but real BLEU-4 edge (+0.0035) over the baseline — an honest ablation showing attention helps caption quality at the cost of ~2× latency and ~0.5M extra params.
- Baseline is faster and smaller, slightly better perplexity. See `artifacts/reports/ablation.json`.
- Attention heatmaps show where the model looked for each generated word (caption tab in the app).

## Demo app tabs

1. **Caption Studio** — upload an image (or pick a sample), choose model + beam width, get caption + per-word confidence, step through attention heatmaps per word, view top beam candidates.
2. **Training & Metrics** — ablation comparison, loss/perplexity/BLEU curves, dataset stats.
3. **Gallery** — test images with ground-truth vs generated captions, sorted best/worst BLEU (built-in error analysis).
4. **About** — architecture equations, reproduction commands, lab mapping, limitations.

## Environment

- Python 3.12 (uv), PyTorch 2.15 + torchvision 0.29 (CUDA), Streamlit
- GPU: NVIDIA RTX 3050 Ti 4GB VRAM (training + inference); CPU fallback
- Tests/CI run CPU-only (GitHub runners have no GPU)

## Model cards

Checkpoints are saved with vocabulary, config, and a SHA-256 sidecar so a checkpoint is never ambiguous:

- `artifacts/checkpoints/attention.pt` — best val loss 2.9088 (epoch 14, early stopping)
- `artifacts/checkpoints/baseline.pt` — best val loss 2.8409 (epoch 15)

## Limitations

- No Transformer decoder or pretrained BLIP/ViT-GPT2 baseline (scope decision — kept to lab material: LSTM + attention).
- Fine-tuning the ResNet encoder was deferred (frozen features used) to fit 4GB VRAM and avoid overfitting on 8k images.
- BLEU is the headline metric; human captions are diverse so BLEU underestimates quality.
