from captioning.config import Config, get_device


def test_config_paths():
    config = Config()
    assert config.checkpoint_path("attention").name == "attention.pt"
    assert config.history_path("baseline").name == "history_baseline.json"
    assert config.metrics_path("attention").name == "metrics_attention.json"
    assert config.predictions_path("attention").name == "predictions_attention.json"


def test_cpu_device():
    assert get_device("cpu").type == "cpu"
