import pytest

from src.config import load_config


def test_load_config_reads_yaml_dict(tmp_path):
    config_path = tmp_path / "test.yaml"
    config_path.write_text("date_range:\n  start: '2015-01-01'\n  end: '2025-12-31'\n")

    result = load_config(config_path)

    assert result == {"date_range": {"start": "2015-01-01", "end": "2025-12-31"}}


def test_load_config_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_non_dict_yaml_raises(tmp_path):
    config_path = tmp_path / "list.yaml"
    config_path.write_text("- a\n- b\n")

    with pytest.raises(ValueError, match="did not parse to a dict"):
        load_config(config_path)


from pathlib import Path


def test_data_yaml_has_required_keys():
    config = load_config(Path(__file__).parent.parent / "config" / "data.yaml")

    assert config["date_range"]["start"] == "2015-01-01"
    assert config["date_range"]["end"] == "2025-12-31"
    assert "VIXCLS" in config["macro"]["series"]
    assert config["network"]["price_batch_size"] > 0
    assert config["paths"]["raw_dir"] == "data/raw"
