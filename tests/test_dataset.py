import numpy as np
import torch

from captioning.data.dataset import CaptionDataset, collate_captions
from captioning.data.tokenizer import Tokenizer


def test_caption_dataset_and_collate(tmp_path):
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    for image_id in ("a.jpg", "b.jpg"):
        np.save(features_dir / f"{image_id}.npy", np.zeros((2048, 7, 7), dtype=np.float16))

    captions = {"a.jpg": ["a dog runs", "a dog sits"], "b.jpg": ["a cat sleeps"]}
    tokenizer = Tokenizer.build([caption for values in captions.values() for caption in values])
    dataset = CaptionDataset(["a.jpg", "b.jpg"], captions, tokenizer, features_dir, max_len=20)
    assert len(dataset) == 3
    feature, token_ids = dataset[0]
    assert feature.shape == (2048, 7, 7)
    assert token_ids[0].item() == tokenizer.start_idx
    assert token_ids[-1].item() == tokenizer.end_idx

    batch = [dataset[0], dataset[2]]
    features, padded, lengths = collate_captions(batch)
    assert features.shape == (2, 2048, 7, 7)
    assert padded.shape[0] == 2
    assert padded.shape[1] == int(lengths.max())
    assert torch.equal(padded[0, : lengths[0]], batch[0][1])
