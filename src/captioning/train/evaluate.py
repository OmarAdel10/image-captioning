"""Evaluate a checkpoint: teacher-forced loss and corpus BLEU."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from captioning.config import Config, get_device
from captioning.data.dataset import CaptionDataset, collate_captions
from captioning.data.tokenizer import clean_caption
from captioning.inference.checkpoint import load_checkpoint
from captioning.train.metrics import corpus_bleu_scores, perplexity, sentence_bleu4


def _predictions_payload(model_name: str) -> dict:
    return {"model": model_name, "predictions": []}


def evaluate(
    model_name: str,
    checkpoint: Path,
    beam_size: int,
    limit: int | None,
    device: torch.device,
) -> dict:
    config = Config()
    splits = json.loads(config.splits_path.read_text(encoding="utf-8"))
    captions = json.loads(config.captions_path.read_text(encoding="utf-8"))
    model, tokenizer, payload = load_checkpoint(checkpoint, device)

    test_ids = splits["test"][:limit] if limit else splits["test"]
    dataset = CaptionDataset(
        test_ids,
        captions,
        tokenizer,
        config.features_dir,
        config.max_caption_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_captions,
        pin_memory=device.type == "cuda",
    )

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_idx)
    total_loss, correct, total_tokens = 0.0, 0, 0
    model.eval()
    with torch.no_grad():
        for features, captions_tensor, _ in loader:
            features = features.to(device)
            captions_tensor = captions_tensor.to(device)
            inputs, targets = captions_tensor[:, :-1], captions_tensor[:, 1:]
            logits, _ = model(features, inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            valid_tokens = int((targets != tokenizer.pad_idx).sum().item())
            total_loss += float(loss.item()) * valid_tokens
            predictions = logits.argmax(dim=-1)
            mask = targets != tokenizer.pad_idx
            correct += int(((predictions == targets) & mask).sum().item())
            total_tokens += valid_tokens
    val_loss = total_loss / max(total_tokens, 1)
    token_accuracy = correct / max(total_tokens, 1)

    hypotheses: list[list[str]] = []
    references: list[list[list[str]]] = []
    predictions: list[dict] = []
    latencies: list[float] = []

    for image_id in test_ids:
        feature = (
            torch.from_numpy(np.load(config.features_dir / f"{image_id}.npy")).float().unsqueeze(0)
        )
        started = time.perf_counter()
        result = model.generate(
            feature.to(device),
            tokenizer,
            beam_size=beam_size,
            max_len=config.max_decode_len,
        )
        latencies.append((time.perf_counter() - started) * 1000)
        hypothesis = result["caption"].split()
        image_references = [clean_caption(text).split() for text in captions[image_id]]
        hypotheses.append(hypothesis)
        references.append(image_references)
        score = sentence_bleu4(hypothesis, image_references)
        predictions.append(
            {
                "image_id": image_id,
                "references": captions[image_id],
                "hypothesis": result["caption"],
                "bleu4": round(score, 4),
            }
        )

    bleu = corpus_bleu_scores(hypotheses, references)
    predictions.sort(key=lambda item: item["bleu4"], reverse=True)
    for rank, item in enumerate(predictions, start=1):
        item["rank"] = rank

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    metrics = {
        "model": model_name,
        "use_attention": bool(payload["use_attention"]),
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": int(payload["epoch"]),
        "checkpoint_val_loss": float(payload["val_loss"]),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "num_images": len(test_ids),
        "beam_size": beam_size,
        "bleu": {key: round(value, 4) for key, value in bleu.items()},
        "loss": round(val_loss, 4),
        "perplexity": round(perplexity(val_loss), 2),
        "token_accuracy": round(token_accuracy, 4),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "latency_ms_mean": round(float(np.mean(latencies)), 2),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2),
    }

    config.metrics_path(model_name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    config.predictions_path(model_name).write_text(
        json.dumps(predictions, indent=2), encoding="utf-8"
    )
    return metrics


def write_ablation_table(config: Config) -> dict:
    rows = []
    for name in ("attention", "baseline"):
        path = config.metrics_path(name)
        if not path.exists():
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "model": name,
                "bleu1": metrics["bleu"]["bleu1"],
                "bleu4": metrics["bleu"]["bleu4"],
                "perplexity": metrics["perplexity"],
                "params": metrics["trainable_params"],
                "latency_ms": metrics["latency_ms_mean"],
            }
        )
    table = {"models": rows}
    if len(rows) == 2:
        attention = next(row for row in rows if row["model"] == "attention")
        baseline = next(row for row in rows if row["model"] == "baseline")
        table["delta_bleu4"] = round(attention["bleu4"] - baseline["bleu4"], 4)
        table["delta_perplexity"] = round(baseline["perplexity"] - attention["perplexity"], 2)
    (config.reports_dir / "ablation.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["attention", "baseline"], default="attention")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="limit test images")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = Config()
    device = get_device(args.device)
    checkpoint = args.checkpoint or config.checkpoint_path(args.model)
    metrics = evaluate(args.model, checkpoint, args.beam_size, args.limit, device)
    print(json.dumps(metrics, indent=2))
    table = write_ablation_table(config)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
