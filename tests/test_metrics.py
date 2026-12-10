from captioning.train.metrics import corpus_bleu_scores, perplexity, sentence_bleu4


def test_identical_caption_scores_one():
    hypothesis = ["a", "dog", "runs", "fast", "in", "the", "park"]
    references = [
        ["a", "dog", "runs", "fast", "in", "the", "park"],
        ["the", "dog", "is", "running"],
    ]
    scores = corpus_bleu_scores([hypothesis], [references])
    assert scores["bleu1"] == 1.0
    assert scores["bleu2"] == 1.0
    assert scores["bleu4"] == 1.0
    assert sentence_bleu4(hypothesis, references) == 1.0


def test_wrong_caption_scores_lower():
    references = [[["a", "dog", "runs", "fast"]]]
    good = corpus_bleu_scores([["a", "dog", "runs", "fast"]], references)["bleu4"]
    bad = corpus_bleu_scores([["a", "cat", "sleeps", "inside"]], references)["bleu4"]
    assert good > bad


def test_perplexity():
    assert perplexity(0.0) == 1.0
    assert perplexity(1.0) > 2.7
