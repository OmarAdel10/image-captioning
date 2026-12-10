"""Train the attention model or the no-attention baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from captioning.config import Config, get_device, set_seed
from captioning.data.dataset import CaptionDataset, collate_captions
from captioning.data.stats import build_dataset_stats, save_stats
from captioning.data.tokenizer import Tokenizer
from captioning.models.captioner import CaptionModel
from captioning.train.metrics import perplexity


def load_tokenizer(config: Config, captions: dict[str, list[str]], splits: dict) -> Tokenizer:
    if config.vocab_path.exists():
        return Tokenizer.load(config.vocab_path)
    train_captions = [
        caption for image_id in splits["train"] for caption in captions.get(image_id, [])
    ]
    tokenizer = Tokenizer.build(train_captions, min_freq=config.min_word_freq)
    tokenizer.save(config.vocab_path)
    print(f"Built vocabulary: {tokenizer.vocab_size} tokens -> {config.vocab_path}")
    return tokenizer


def train_one_epoch(
    model: CaptionModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
    pad_idx: int,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total_tokens = 0.0, 0, 0
    for features, captions, _ in loader:
        features = features.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        inputs, targets = captions[:, :-1], captions[:, 1:]
        logits, _ = model(features, inputs)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        valid_tokens = int((targets != pad_idx).sum().item())
        total_loss += float(loss.item()) * valid_tokens
        predictions = logits.argmax(dim=-1)
        mask = targets != pad_idx
        correct += int(((predictions == targets) & mask).sum().item())
        total_tokens += valid_tokens
    return total_loss / max(total_tokens, 1), correct / max(total_tokens, 1)


@torch.no_grad()
def validate(
    model: CaptionModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pad_idx: int,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total_tokens = 0.0, 0, 0
    for features, captions, _ in loader:
        features = features.to(device, non_blocking=True)
        captions = captions.to(device, non_blocking=True)
        inputs, targets = captions[:, :-1], captions[:, 1:]
        logits, _ = model(features, inputs)
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        valid_tokens = int((targets != pad_idx).sum().item())
        total_loss += float(loss.item()) * valid_tokens
        predictions = logits.argmax(dim=-1)
        mask = targets != pad_idx
        correct += int(((predictions == targets) & mask).sum().item())
        total_tokens += valid_tokens
    return total_loss / max(total_tokens, 1), correct / max(total_tokens, 1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: Path,
    model: CaptionModel,
    tokenizer: Tokenizer,
    config: Config,
    model_name: str,
    epoch: int,
    val_loss: float,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "vocab": tokenizer.word2idx,
        "use_attention": model.use_attention,
        "model_name": model_name,
        "epoch": epoch,
        "val_loss": val_loss,
        "config": {
            key: value
            for key, value in asdict(config).items()
            if isinstance(value, (int, float, str, bool)) or value is None
        },
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    checksum = _sha256(path)
    path.with_suffix(".sha256").write_text(checksum + "\n", encoding="utf-8")
    return checksum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["attention", "baseline"], default="attention")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None, help="limit training images")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    config = Config()
    device = get_device(args.device)
    set_seed(config.seed)
    epochs = args.epochs or config.epochs
    batch_size = args.batch_size or config.batch_size
    lr = args.lr or config.lr
    num_workers = args.num_workers if args.num_workers is not None else config.num_workers

    splits = json.loads(config.splits_path.read_text(encoding="utf-8"))
    captions = json.loads(config.captions_path.read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(config, captions, splits)
    use_attention = args.model == "attention"

    train_dataset = CaptionDataset(
        splits["train"],
        captions,
        tokenizer,
        config.features_dir,
        config.max_caption_len,
        limit=args.limit,
    )
    val_limit = max((args.limit or 0) // 5, 32) if args.limit else None
    val_dataset = CaptionDataset(
        splits["val"],
        captions,
        tokenizer,
        config.features_dir,
        config.max_caption_len,
        limit=val_limit,
    )
    print(f"train pairs: {len(train_dataset)}, val pairs: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_captions,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_captions,
        pin_memory=device.type == "cuda",
    )

    model = CaptionModel(config, tokenizer.vocab_size, use_attention=use_attention).to(device)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(f"model={args.model} trainable_params={parameter_count:,} device={device}")

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_idx)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=config.lr_factor, patience=config.lr_patience
    )

    history = {
        "model": args.model,
        "trainable_params": parameter_count,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": config.weight_decay,
        "epochs": [],
    }
    best_loss = float("inf")
    epochs_without_improvement = 0
    checkpoint = config.checkpoint_path(args.model)

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, config.grad_clip, tokenizer.pad_idx
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device, tokenizer.pad_idx)
        scheduler.step(val_loss)
        elapsed = time.perf_counter() - started
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "train_ppl": perplexity(train_loss),
            "val_ppl": perplexity(val_loss),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(elapsed, 1),
        }
        history["epochs"].append(record)
        config.history_path(args.model).write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"epoch {epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_ppl={record['val_ppl']:.1f} val_acc={val_acc:.3f} "
            f"lr={record['lr']:.2e} {elapsed:.1f}s"
        )

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            epochs_without_improvement = 0
            checksum = save_checkpoint(
                checkpoint, model, tokenizer, config, args.model, epoch, val_loss
            )
            print(f"  saved {checkpoint} (sha256 {checksum[:12]}...)")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"early stopping after {epoch} epochs")
                break

    stats = build_dataset_stats(splits, captions, tokenizer, config.features_dir)
    stats["feature_cache"] = {
        **stats.get("feature_cache", {}),
        "extracted": len(list(config.features_dir.glob("*.npy"))),
    }
    save_stats(stats, config.stats_path)
    print(f"best val loss: {best_loss:.4f} -> {checkpoint}")


if __name__ == "__main__":
    main()
