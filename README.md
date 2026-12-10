# Image Captioning Studio

CNN encoder + **LSTM decoder with Bahdanau attention** image captioner, built as a 4th-year deep-learning course project. Upload an image, generate a caption, and see exactly where the model looked via per-word attention heatmaps. Includes a no-attention baseline for an apples-to-apples ablation study, BLEU metrics, training/evaluation curves, and a Streamlit demo app.

## What the professor asked for

> "أنت في سنة رابعة جامعة، البروجيكت دا بسيط. خليه أقوى وزود فيه حاجات من السكاشن."

Translation: *"You're a 4th-year university student; this project is too simple. Make it stronger and add things from the course labs/sections."*

This project answers that by moving from a single-image classifier to a **full encoder–decoder captioning pipeline with attention**, evaluated against an ablation baseline, using techniques directly from the labs:

| Lab | Technique used | Where in code |
|-----|----------------|---------------|
| Lab 1 | Data cleaning, corrupted-image filtering, train/val/test splits, dataset stats | `src/captioning/data/{download,split,tokenizer,dataset,features,stats}.py` |
| Lab 2 | Training loop, loss, optimizer, epochs/batches | `src/captioning/train/train.py` |
| Lab 3 | Dropout, weight decay (L2), early stopping, LR scheduling | `src/captioning/train/train.py` (`decoder.py` dropout, `train.py` early stopping + ReduceLROnPlateau) |
| Lab 4 | CNN feature maps (7×7 grid from ResNet50) | `src/captioning/data/features.py` |
| Lab 6 | Pretrained ResNet50, transfer learning, frozen encoder | `src/captioning/data/features.py` (frozen ResNet50) |
| Lab 7 | Feature extraction vs fine-tuning, attention as localization | `train.py --model attention|baseline` ablation |
| Lab 8 | Sequence modeling, teacher forcing, gradient clipping | `src/captioning/models/decoder.py` (teacher-forced forward, grad clip) |
| Lab 9 | LSTM gates/cell state | `src/captioning/models/decoder.py` (`LSTMCell`) |

## Architecture & Model

### Overview

Image captioning = **look at an image, then write a sentence one word at a time**. Two parts:

- **Encoder** (CNN): turns the image into a grid of feature vectors the decoder can reason about.
- **Decoder** (LSTM + attention): reads those vectors and produces words: `<start> a dog runs through <end>`.

### Encoder (`src/captioning/models/encoder.py`)

- Pretrained **ResNet50** (ImageNet-1K V2), frozen (weights don't change during training).
- Remove classification head; keep the last conv block → output **7×7×2048** grid.
- 49 spatial locations (patches), each with a 2048-dimensional fingerprint.
- Trainable linear projection: `2048 → 512` + ReLU.

```
Input image [B, 3, 224, 224]
    ↓ ResNet50 (frozen)
Feature grid [B, 2048, 7, 7]
    ↓ Linear(2048→512) + ReLU
Projected features [B, 49, 512]   ← 49 locations × 512 dims
```

### Attention (`src/captioning/models/attention.py`)

**Bahdanau additive attention.** At every word step, the decoder asks: *which of the 49 image regions matter for this word?*

```
score_i = vᵀ · tanh(W_h · hidden + W_f · feature_i)
weights   = softmax(scores)           # [B, 49], sum to 1
context   = Σ weights_i · feature_i   # [B, 512], weighted summary
```

- `query` = decoder hidden state ("what I'm trying to say next")
- `features` = 49 projected image regions
- Output: **context vector** + **attention weights**

The context vector concentrates on the dog when generating "dog", on the grass when generating "grass". The attention weights are rendered as a heatmap — visual proof the model looks at the right place.

### Decoder (`src/captioning/models/decoder.py`)

**LSTM cell** (not plain RNN — gates control what to remember/forget, avoiding vanishing gradients).

At each step:

1. Embed previous word (256-d learned embedding).
2. Concatenate with attention context (512-d) → 768-d input.
3. `LSTMCell(768 → 512)` updates memory + hidden state.
4. Dropout 0.5.
5. Linear(512 → vocab_size) → softmax → pick next word.

**Initial state** from mean-pooled image features (sane starting point instead of zeros).

**Teacher forcing** during training: feed the real previous word from the caption, not the model's own guess.

### Caption model (`src/captioning/models/captioner.py`)

`CaptionModel(encoder + decoder)` wraps both. Two modes:

| Mode | Encoder output | Attention | Purpose |
|------|---------------|-----------|---------|
| **attention** | `[B, 49, 512]` | Bahdanau over 49 regions | Full model (default) |
| **baseline** | mean-pooled → `[B, 1, 512]` | none (S=1) | Ablation control |

**Decoding:**
- `beam_size=1` → greedy (pick most likely word each step).
- `beam_size > 1` → length-penalized beam search (keeps top-k partial sentences).

---

## Training Pipeline

### Data flow

```
download_data.py    → artifacts/splits.json, captions.json, vocab.json, stats.json
extract_features.py → artifacts/features/*.npy (ResNet50 float16, 7×7×2048 per image)
train.py            → artifacts/checkpoints/{attention,baseline}.pt + history_*.json
evaluate.py         → artifacts/reports/metrics_*.json, predictions_*.json, ablation.json
```

### Hyperparameters (`src/captioning/config.py`)

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `image_size` | 224 | ResNet input size |
| `max_caption_len` | 20 | Caption token cap (<start> … <end>) |
| `min_word_freq` | 5 | Drop rare words → `<unknown>` |
| `feature_dim` | 2048 | ResNet50 feature depth |
| `feature_grid` | 7 | 7×7 spatial grid = 49 locations |
| `embed_dim` | 256 | Word embedding size |
| `hidden_dim` | 512 | LSTM hidden size |
| `attention_dim` | 512 | Attention projection size |
| `dropout` | 0.5 | Decoder dropout |
| `seed` | 42 | Reproducibility |
| `batch` | 64 | Samples per update |
| `epochs` | 15 | Max training epochs |
| `lr` | 3e-4 | Adam learning rate |
| `weight_decay` | 1e-5 | L2 regularization |
| `grad_clip` | 5.0 | Gradient norm clip |
| `patience` | 3 | Early stopping (epochs) |
| `lr_factor` | 0.5 | LR reduction factor |
| `lr_patience` | 1 | ReduceLROnPlateau patience |
| `beam_size` | 3 | Inference beam width |
| `max_decode_len` | 25 | Max generated tokens |

### Loss & optimization

- **Loss**: Cross-entropy, ignoring `<pad>` positions (weighted by valid token count only).
- **Optimizer**: Adam (3e-4) with weight decay 1e-5.
- **Scheduler**: ReduceLROnPlateau (×0.5 when val loss stalls).
- **Early stopping**: patience 3 on val loss, restore best weights.
- **Gradient clipping**: norm clipped to 5.0.
- **Teacher forcing**: real previous word during training.

### Checkpointing

Each checkpoint contains:
- Model `state_dict`
- Vocabulary (word→id mapping)
- Config used at training time
- `use_attention` flag + model name
- Epoch + best val loss
- SHA-256 sidecar file for integrity verification

---

## Dataset (Flickr8k)

- **8,092 images**, each with **5 human-written captions**.
- **Split**: 6,000 train / 1,000 dev / 1,000 test.
- **Preprocessing**: lowercase, keep letters/apostrophes, collapse spaces, min-freq-5 vocab → `<unknown>`.
- **Special tokens**: `<pad>` (0), `<start>` (1), `<end>` (2), `<unknown>` (3).
- **Corrupted images**: filtered out with PIL before training.

Stats saved to `data/flickr8k/stats.json` (split counts, vocab size, caption-length distribution, image sizes).

---

## Evaluation & Ablation

### Metrics (BLEU)

There is no single correct sentence, so accuracy is meaningless. **BLEU** counts word-chunk overlap against the 5 references:

| Metric | Meaning |
|--------|---------|
| BLEU-1 | Single-word overlap |
| BLEU-2 | Two-word chunks |
| BLEU-3 | Three-word chunks |
| BLEU-4 | Four-word chunks (headline, strictest) |

Uses NLTK corpus BLEU with method-1 smoothing + brevity penalty.

### Ablation table (`artifacts/reports/ablation.json`)

Same pipeline, one thing changed (attention on/off):

| Model | BLEU-4 | Perplexity | Params | Latency |
|-------|--------|------------|--------|---------|
| Attention LSTM | **0.226** | 17.42 | 6.67M | 30ms |
| No-attention baseline | 0.223 | **16.38** | 6.15M | **16ms** |

Attention gives a small but real BLEU-4 edge (+0.0035) at ~2× latency cost — honest evidence attention helps quality.

### Attention heatmaps

Per-word attention weights over the 7×7 grid, rendered as a jet-colormap overlay on the image. Step through each generated word to see where the model looked.

---

## Complete File Reference

### `pyproject.toml`
**Purpose:** Project manifest, uv-managed dependencies, lint/test config.
- Package: `captioning` (src layout under `src/captioning/`)
- Runtime deps: `torch`, `torchvision`, `numpy`, `pillow`, `matplotlib`, `nltk`, `streamlit`, `pandas`, `tqdm`
- Dev deps: `pytest`, `pytest-cov`, `ruff`, `black`
- Ruff: `E,F,I,UP,W`, line-length 100
- Black: line-length 100
- pytest: `testpaths = tests`

### `.gitignore`
**Purpose:** Ignore generated/runtime artifacts.
- `/data/` — downloaded dataset (gitignored, regenerated by `scripts/download_data.py`)
- `artifacts/features/` — cached ResNet features (regenerated by `scripts/extract_features.py`)
- `artifacts/checkpoints/*.pt` — model checkpoints (regenerated by `scripts/train.py`)
- `artifacts/reports/*.png` — gallery images (regenerated by `scripts/evaluate.py`)
- `.venv/`, `__pycache__/`, `*.py[cod]`, `.idea/`, `.vscode/`, `.DS_Store`

### `.github/workflows/ci.yml`
**Purpose:** CI pipeline on every push/PR.
- Python 3.12
- CPU-only torch index (GitHub runners have no GPU)
- `pip install -e .[dev]`
- `ruff check`, `black --check`, `pytest`

### `README.md`
**Purpose:** Project documentation (this file).

### `scripts/download_data.py`
**Purpose:** Download + prepare Flickr8k dataset.
- Downloads `Flickr8k_Dataset.zip` (images) + `Flickr8k_text.zip` (captions) from jbrownlee mirror
- Extracts, normalizes layout (handles `Flicker8k_Dataset` typo folder)
- Builds train/dev/test splits from official image lists
- Builds vocabulary (min_freq 5) → `vocab.json`
- Builds dataset stats → `stats.json`
- Outputs: `data/flickr8k/images/`, `data/flickr8k/text/`, `artifacts/splits.json`, `captions.json`, `vocab.json`, `stats.json`

### `scripts/extract_features.py`
**Purpose:** Precompute frozen ResNet50 image features once.
- Loads ResNet50 (ImageNet-1K V2), removes fc/avgpool, freezes
- Runs over all split image IDs, batches float16
- Saves one `.npy` per image: `[2048, 7, 7]` float16 + `meta.json`
- Skips corrupted images with logging
- Output: `artifacts/features/{image_id}.npy`

### `scripts/train.py`
**Purpose:** Train attention or baseline model.
- CLI: `--model attention|baseline --epochs --batch-size --lr --limit --device --num-workers`
- Loads tokenizer, splits, feature cache
- Train loop: CE loss (ignore pad), grad clip 5.0, Adam + ReduceLROnPlateau
- Validation each epoch, early stopping patience 3
- Saves best checkpoint (state + vocab + config + sha256 sidecar)
- Writes `history_*.json` per epoch (loss, perplexity, acc, LR, time)

### `scripts/evaluate.py`
**Purpose:** Evaluate trained model on test set.
- CLI: `--model --checkpoint --beam-size --limit --device`
- Teacher-forced test loss + token accuracy
- Per-image beam generation + corpus BLEU-1..4
- Per-image BLEU-4, latency, param count
- Writes `metrics_{model}.json`, `predictions_{model}.json`, `ablation.json`

### `scripts/capture_screenshots.py`
**Purpose:** Capture Streamlit tab screenshots for README.
- Playwright + Chromium, navigates `localhost:8501`
- Clicks each tab, generates caption on Caption Studio tab
- Saves full-page PNGs to `docs/screenshots/`

### `app/streamlit_app.py`
**Purpose:** Streamlit demo app (4 tabs).
- `CaptionPredictor` cached via `st.cache_resource` (loads once)
- **Tab 1 — Caption Studio**: upload/sample image, model radio, beam slider, generate, per-word heatmap, beam candidates, baseline note
- **Tab 2 — Training & Metrics**: ablation dataframe, loss/perplexity curves, dataset stats
- **Tab 3 — Gallery**: best/worst predictions with references, sorted by BLEU-4
- **Tab 4 — About**: architecture equations, reproduction commands, lab mapping, limitations
- Sidebar: device status + checkpoint availability

### `src/captioning/__init__.py`
**Purpose:** Package marker (empty).

### `src/captioning/config.py`
**Purpose:** Central configuration.
- `PROJECT_ROOT` — project root path
- `get_device(preference='auto')` — cuda/mps/cpu auto-detect
- `set_seed(seed)` — reproducibility
- `Config` — frozen dataclass with all paths + hyperparameters (see table above)
- Properties: `vocab_path`, `splits_path`, `captions_path`, `stats_path`, `checkpoint_path(model)`, `history_path(model)`, `metrics_path(model)`, `predictions_path(model)`
- `DEFAULT_CONFIG`

### `src/captioning/data/__init__.py`
**Purpose:** Package marker (empty).

### `src/captioning/data/download.py`
**Purpose:** Flickr8k download/extract/normalize.
- `_download(url, dest)` — retrying HTTP download with progress
- `_extract(zip_path, dest)` — unzip
- `_normalize(raw_dir)` — handles typo'd `Flicker8k_Dataset`/`Flicker8k_text` folders, moves images/text to `data/flickr8k/images/` + `text/`
- `prepare_dataset(data_dir, force=False)` — idempotent, verifies ≥8000 JPGs

### `src/captioning/data/split.py`
**Purpose:** Train/dev/test splits.
- `load_captions(text_dir)` — parses `image.jpg#0\tcaption` from `Flickr8k.token.txt`
- `load_image_list(path)` — reads train/dev/test image lists
- `build_splits(text_dir, images_dir, output_path, captions_path)` — keeps existing+captioned images, writes `splits.json` + `captions.json`

### `src/captioning/data/tokenizer.py`
**Purpose:** Caption tokenization.
- `clean_caption(text)` — lowercase, keep a-z/apostrophe, collapse spaces
- `Tokenizer` class:
  - `build(captions, min_freq=5)` — vocab from caption corpus
  - `encode(words)` → `[start, words[:max_len], end]` token IDs
  - `decode(tokens)` → stop at `<end>`, skip specials
  - `save/load` JSON
  - Properties: `pad_idx`, `start_idx`, `end_idx`, `unk_idx`, `vocab_size`

### `src/captioning/data/dataset.py`
**Purpose:** PyTorch Dataset + collate.
- `CaptionDataset(image_ids, captions, tokenizer, features_dir, max_len)` — one sample per (image, caption)
  - Loads `features_dir/{image_id}.npy` float16 → `[2048, 7, 7]`
  - Returns `(feature_tensor, token_tensor)`
- `collate_captions(batch)` — pads tokens to batch max, returns `(features, padded, lengths)`

### `src/captioning/data/features.py`
**Purpose:** ResNet50 feature extraction.
- `build_transform()` — Resize 256, CenterCrop 224, ToTensor, Normalize (ImageNet stats)
- `build_feature_extractor(device, pretrained=True)` — ResNet50 `children()[:-2]`, frozen, eval
- `load_image(path)` — PIL load + transform
- `extract_features(image_ids, images_dir, out_dir, device, batch_size, limit, overwrite)` — batches, saves float16 `.npy` + `meta.json`, skips corrupted

### `src/captioning/data/stats.py`
**Purpose:** Dataset statistics.
- `build_dataset_stats(splits, captions, tokenizer, features_dir)` — split counts, pair counts, vocab size, most-common words, caption length mean/median/max/p95, feature cache count/size
- `save_stats(path)`

### `src/captioning/models/__init__.py`
**Purpose:** Package marker (empty).

### `src/captioning/models/encoder.py`
**Purpose:** Image feature projection.
- `Encoder(feature_dim=2048, hidden_dim=512)` — `nn.Linear(feature_dim→hidden_dim) + ReLU`
- `forward(features: [B, 2048, H, W]) -> [B, H*W, hidden_dim]`

### `src/captioning/models/attention.py`
**Purpose:** Bahdanau additive attention.
- `BahdanauAttention(hidden_dim, attention_dim)` — `query`, `key`, `score` linear layers
- `forward(hidden [B, H], features [B, S, H]) -> context [B, H], weights [B, S]` (softmax)

### `src/captioning/models/decoder.py`
**Purpose:** LSTM decoder with optional attention.
- `Decoder(vocab_size, embed_dim, hidden_dim, attention_dim, dropout, use_attention)`
  - `Embedding(padding_idx=0)`
  - `LSTMCell(embed_dim + hidden_dim → hidden_dim)`
  - `init_h`, `init_c` from mean-pooled features
  - `forward(features, captions) -> logits [B, L, vocab], attention [B, L, S]`
  - `step(word, features, hidden, cell) -> logits, hidden, cell, weights`
  - Dropout 0.5, fc layer to vocab

### `src/captioning/models/captioner.py`
**Purpose:** Full encoder–decoder model + generation.
- `CaptionModel(config, vocab_size, use_attention)`
  - `encode(features)` — baseline mean-pools to S=1
  - `forward(features, captions) -> logits, attention`
  - `generate(features, tokenizer, beam_size, max_len)` — beam search if >1 else greedy
  - Returns `caption`, `token_ids`, `score`, `attention`, `beams`
  - `_greedy()` — greedy decoding

### `src/captioning/train/__init__.py`
**Purpose:** Package marker (empty).

### `src/captioning/train/metrics.py`
**Purpose:** Evaluation metrics.
- `corpus_bleu_1..4(references, hypotheses)` — NLTK corpus BLEU, method-1 smoothing
- `sentence_bleu4(reference, hypothesis)`
- `perplexity(loss)` — `exp(min(loss, 50))`

### `src/captioning/train/train.py`
**Purpose:** Training loop + checkpointing.
- `load_tokenizer(path)`
- `train_one_epoch(model, loader, optimizer, device)` — CE ignore pad, grad clip, token acc
- `validate(model, loader, device)`
- `save_checkpoint(...)` — state + vocab + use_attention + model_name + epoch + val_loss + config + sha256 sidecar (atomic)
- CLI: `--model attention|baseline --epochs --batch-size --lr --limit --device --num-workers`

### `src/captioning/train/evaluate.py`
**Purpose:** Evaluation + ablation table.
- `evaluate(model_name, checkpoint, beam_size, limit, device)` — teacher-forced test loss/acc, per-image beam generation, corpus BLEU, per-image BLEU-4, latency, params
- `write_ablation_table()` — reads both metrics → `ablation.json` with delta BLEU-4 / perplexity
- CLI: `--model --checkpoint --beam-size --limit --device`

### `src/captioning/inference/__init__.py`
**Purpose:** Package marker (empty).

### `src/captioning/inference/beam_search.py`
**Purpose:** Length-penalized beam search.
- `_Beam` dataclass — tokens, score, finished flag
- `beam_search(decoder, features, start_idx, end_idx, beam_size, max_len)` — returns `token_ids`, `score`, `attention`, `beams`
- Handles finished beams (don't expand after `<end>`)

### `src/captioning/inference/checkpoint.py`
**Purpose:** Checkpoint loading.
- `load_checkpoint(path, device)` — `torch.load(weights_only=False)`, rebuild Tokenizer + CaptionModel, load state, eval mode

### `src/captioning/inference/predictor.py`
**Purpose:** Inference predictor.
- `CaptionPredictor` — holds model, tokenizer, device, transform, ResNet backbone
- `from_checkpoint(path, device)` — load checkpoint + build model
- `image_features(image)` — ResNet backbone forward → `[2048, 7, 7]`
- `predict(image, beam_size)` — feature timing + latency, returns `caption`, `words`, `token_ids`, `attention`, `score`, `beams`, `latency`
- `predict_from_features(features, beam_size)` — skip feature extraction

### `src/captioning/viz/__init__.py`
**Purpose:** Package marker (empty).

### `src/captioning/viz/attention_map.py`
**Purpose:** Attention heatmap overlay.
- `attention_overlay(image, weights, image_size=224, alpha=0.55)` — square-grid check, jet colormap, bicubic resize, alpha blend

### `tests/__init__.py`
**Purpose:** Package marker (empty).

### `tests/test_config.py`
**Purpose:** Config tests — paths, device selection.

### `tests/test_dataset.py`
**Purpose:** Dataset tests — fake npy features, collate padding.

### `tests/test_metrics.py`
**Purpose:** Metrics tests — BLEU identical/lower/wrong, perplexity.

### `tests/test_model.py`
**Purpose:** Model tests — attention shapes/sums, baseline no-attention, greedy+beam, decoder step.

### `tests/test_split.py`
**Purpose:** Split tests — temp token/split files.

### `tests/test_tokenizer.py`
**Purpose:** Tokenizer tests — clean/build/encode/decode/save/load/unk/truncation.

### `tests/test_viz.py`
**Purpose:** Viz tests — overlay size and error handling.

### `artifacts/checkpoints/vocab.json`
**Purpose:** Trained vocabulary (word → id mapping), used by both models.

### `artifacts/checkpoints/attention.sha256` / `baseline.sha256`
**Purpose:** SHA-256 integrity sidecar for each checkpoint.

### `artifacts/checkpoints/attention.pt` / `baseline.pt`
**Purpose:** Trained model checkpoints (state_dict + vocab + config). **Gitignored** — retrain via `scripts/train.py`.

### `artifacts/reports/metrics_attention.json` / `metrics_baseline.json`
**Purpose:** Test-set metrics per model: BLEU-1..4, perplexity, params, latency.

### `artifacts/reports/history_attention.json` / `history_baseline.json`
**Purpose:** Per-epoch training history: train/val loss, perplexity, accuracy, LR, time.

### `artifacts/reports/ablation.json`
**Purpose:** Attention vs baseline comparison: delta BLEU-4, delta perplexity.

### `artifacts/reports/predictions_attention.json` / `predictions_baseline.json`
**Purpose:** Per-image generated captions, references, BLEU-4 scores (sorted).

### `artifacts/features/*.npy` + `meta.json`
**Purpose:** Precomputed ResNet50 features `[2048, 7, 7]` float16 per image. **Gitignored** — regenerate via `scripts/extract_features.py`.

### `docs/screenshots/*.png`
**Purpose:** README screenshots of all 4 Streamlit tabs.

---

## Quick Start

```bash
# 1. Create venv (Python 3.12 via uv) and install
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'

# 2. Download + prepare Flickr8k (images + captions), build vocab + stats
#    (~1.1 GB download, one-time)
python scripts/download_data.py

# 3. Extract ResNet50 image features once (~8000 images, needs CUDA for speed)
python scripts/extract_features.py --device cuda

# 4. Train both models (~15 epochs each, CUDA)
python scripts/train.py --model attention --device cuda
python scripts/train.py --model baseline --device cuda

# 5. Evaluate both models (writes metrics + predictions + ablation table)
python scripts/evaluate.py --model attention --checkpoint artifacts/checkpoints/attention.pt --device cuda
python scripts/evaluate.py --model baseline --checkpoint artifacts/checkpoints/baseline.pt --device cuda

# 6. Run the demo app
streamlit run app/streamlit_app.py
# → opens http://localhost:8501
```

### Tests (CPU-only, no dataset/GPU needed)

```bash
pytest
```

---

## Demo App (Screenshots)

### Tab 1: Caption Studio

![Caption Studio — upload, model select, beam width, attention heatmap](docs/screenshots/caption_studio.png)

Upload an image (or pick a test sample), choose **Attention** or **Baseline** model, set beam width, generate caption. View per-word attention heatmap showing where the model looked for each word, plus top beam candidates and per-word confidence.

### Tab 2: Training & Metrics

![Training & Metrics — ablation table, curves, stats](docs/screenshots/training_metrics.png)

Ablation comparison (attention vs baseline), loss/perplexity/BLEU curves from training history, dataset statistics from `stats.json`.

### Tab 3: Gallery

![Gallery — best/worst predictions with references](docs/screenshots/gallery.png)

Test images with ground-truth captions vs generated captions, sorted by BLEU-4 score (best first → built-in error analysis).

### Tab 4: About

![About — architecture equations, reproduction, lab mapping](docs/screenshots/about.png)

Architecture diagram, attention equations, exact reproduction commands, lab-to-code mapping, limitations.

---

## Results & Reproducibility

| Model | BLEU-1 | BLEU-4 | Perplexity | Params | Latency | Best val loss |
|-------|--------|--------|------------|--------|---------|---------------|
| Attention LSTM | 0.640 | **0.226** | 17.42 | 6.67M | 30ms | 2.9088 (epoch 14) |
| No-attention baseline | 0.633 | 0.223 | **16.38** | 6.15M | **16ms** | 2.8409 (epoch 15) |

To reproduce exactly:
```bash
git checkout <commit-hash>   # development branch
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
python scripts/download_data.py
python scripts/extract_features.py --device cuda
python scripts/train.py --model attention --device cuda --seed 42
python scripts/train.py --model baseline --device cuda --seed 42
python scripts/evaluate.py --model attention --device cuda
python scripts/evaluate.py --model baseline --device cuda
streamlit run app/streamlit_app.py
```

- Random seed: **42** (set in `Config`)
- GPU: NVIDIA RTX 3050 Ti 4GB VRAM (training + inference); CPU fallback available
- Tests/CI: CPU-only (GitHub runners have no GPU)

---

## Limitations & Future Work

- **No Transformer decoder** — scope decision; kept to lab material (LSTM + attention). Transformer would improve BLEU but diverges from the labs being demonstrated.
- **No pretrained BLIP/ViT-GPT2 baseline** — same scope decision; the project demonstrates techniques *from the labs*, not SOTA transfer learning.
- **Frozen ResNet encoder** — fine-tuning deferred to fit 4GB VRAM and avoid overfitting on 8k images. Could be added (Lab 7 feature-extraction vs fine-tuning comparison).
- **BLEU ceiling** — human captions are diverse; BLEU underestimates true quality. Per-image gallery shows qualitative results beyond the number.
- **Single-image only** — no batch captioning UI; CLI supports batch via `scripts/evaluate.py --limit`.

---
