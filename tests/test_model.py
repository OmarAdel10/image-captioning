import numpy as np
import torch

from captioning.config import Config
from captioning.data.tokenizer import Tokenizer
from captioning.models.captioner import CaptionModel
from captioning.models.decoder import Decoder


def _tokenizer():
    return Tokenizer.build(["a dog runs", "a cat sits", "a dog sits"])


def test_attention_forward_shapes():
    config = Config()
    tokenizer = _tokenizer()
    model = CaptionModel(config, tokenizer.vocab_size, use_attention=True)
    features = torch.randn(2, 2048, 7, 7)
    captions = torch.randint(0, tokenizer.vocab_size, (2, 6))
    logits, attention = model(features, captions)
    assert logits.shape == (2, 6, tokenizer.vocab_size)
    assert attention is not None
    assert attention.shape == (2, 6, 49)
    assert torch.allclose(attention.sum(dim=-1), torch.ones(2, 6), atol=1e-5)


def test_baseline_has_no_attention():
    config = Config()
    tokenizer = _tokenizer()
    model = CaptionModel(config, tokenizer.vocab_size, use_attention=False)
    features = torch.randn(2, 2048, 7, 7)
    captions = torch.randint(0, tokenizer.vocab_size, (2, 5))
    logits, attention = model(features, captions)
    assert logits.shape == (2, 5, tokenizer.vocab_size)
    assert attention is None
    assert model.encode(features).shape == (2, 1, config.hidden_dim)


def test_greedy_and_beam_generation():
    config = Config()
    tokenizer = _tokenizer()
    model = CaptionModel(config, tokenizer.vocab_size, use_attention=True).eval()
    features = torch.randn(1, 2048, 7, 7)

    greedy = model.generate(features, tokenizer, beam_size=1, max_len=5)
    assert greedy["token_ids"][0] == tokenizer.start_idx
    assert len(greedy["token_ids"]) <= 6
    assert isinstance(greedy["caption"], str)
    assert greedy["attention"] is not None

    beam = model.generate(features, tokenizer, beam_size=2, max_len=5)
    assert beam["token_ids"][0] == tokenizer.start_idx
    assert len(beam["beams"]) <= 2
    assert isinstance(beam["caption"], str)


def test_decoder_step_shapes():
    decoder = Decoder(vocab_size=12, embed_dim=8, hidden_dim=16, attention_dim=8, dropout=0.0)
    features = torch.randn(1, 49, 16)
    hidden, cell = decoder.init_hidden(features)
    logits, next_h, next_c, weights = decoder.step(torch.tensor([[1]]), features, hidden, cell)
    assert logits.shape == (1, 12)
    assert next_h.shape == (1, 16)
    assert next_c.shape == (1, 16)
    assert weights.shape == (1, 49)
    assert np.isclose(float(weights.sum()), 1.0, atol=1e-5)
