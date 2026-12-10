from captioning.data.tokenizer import (
    END_TOKEN,
    PAD_TOKEN,
    START_TOKEN,
    UNK_TOKEN,
    Tokenizer,
    clean_caption,
)


def test_clean_caption():
    assert clean_caption("A dog, running!!!") == "a dog running"
    assert clean_caption("  Two   dogs  ") == "two dogs"


def test_build_and_encode_decode(tmp_path):
    tokenizer = Tokenizer.build(
        ["a dog runs", "a dog sits", "a cat sits", "a dog runs fast"], min_freq=1
    )
    assert tokenizer.word2idx[PAD_TOKEN] == 0
    assert tokenizer.word2idx[START_TOKEN] == 1
    assert tokenizer.word2idx[END_TOKEN] == 2
    assert tokenizer.word2idx[UNK_TOKEN] == 3
    assert "dog" in tokenizer.word2idx
    assert "fast" in tokenizer.word2idx
    assert "cat" in tokenizer.word2idx

    ids = tokenizer.encode("a dog runs", max_len=20)
    assert ids[0] == tokenizer.start_idx
    assert ids[-1] == tokenizer.end_idx
    assert tokenizer.decode(ids) == "a dog runs"

    path = tmp_path / "vocab.json"
    tokenizer.save(path)
    loaded = Tokenizer.load(path)
    assert loaded.word2idx == tokenizer.word2idx


def test_unknown_and_truncation():
    tokenizer = Tokenizer.build(["a dog"], min_freq=2)
    ids = tokenizer.encode("a zebra runs quickly", max_len=2)
    assert ids[1] == tokenizer.unk_idx
    assert len(ids) == 4
