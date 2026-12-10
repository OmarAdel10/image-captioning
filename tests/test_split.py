import json

from captioning.data.split import build_splits, load_captions


def test_load_captions_and_splits(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (images_dir / name).write_bytes(b"not-a-real-jpeg")

    text_dir = tmp_path / "text"
    text_dir.mkdir()
    (text_dir / "Flickr8k.token.txt").write_text(
        "a.jpg#0\tA dog runs\n"
        "a.jpg#1\tA dog is running\n"
        "b.jpg#0\tA cat sits\n"
        "c.jpg#0\tA bird flies\n",
        encoding="utf-8",
    )
    (text_dir / "Flickr_8k.trainImages.txt").write_text("a.jpg\nb.jpg\nmissing.jpg\n")
    (text_dir / "Flickr_8k.devImages.txt").write_text("c.jpg\n")
    (text_dir / "Flickr_8k.testImages.txt").write_text("a.jpg\n")

    captions = load_captions(text_dir / "Flickr8k.token.txt")
    assert captions["a.jpg"] == ["A dog runs", "A dog is running"]

    output = tmp_path / "splits.json"
    captions_path = tmp_path / "captions.json"
    splits = build_splits(text_dir, images_dir, output, captions_path)

    assert splits["train"] == ["a.jpg", "b.jpg"]
    assert splits["val"] == ["c.jpg"]
    assert splits["test"] == ["a.jpg"]
    assert json.loads(output.read_text()) == splits
    assert set(json.loads(captions_path.read_text())) == {"a.jpg", "b.jpg", "c.jpg"}
