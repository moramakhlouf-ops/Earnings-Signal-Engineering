import logging

from src.logging_utils import get_logger


def test_get_logger_returns_logger_with_handlers(tmp_path):
    logger = get_logger("test.module.one", log_dir=tmp_path)

    assert isinstance(logger, logging.Logger)
    assert len(logger.handlers) == 2  # console + file
    assert (tmp_path / "test.module.one.log").exists()


def test_get_logger_does_not_duplicate_handlers(tmp_path):
    first = get_logger("test.module.two", log_dir=tmp_path)
    second = get_logger("test.module.two", log_dir=tmp_path)

    assert first is second
    assert len(second.handlers) == 2


def test_get_logger_writes_messages_to_file(tmp_path):
    logger = get_logger("test.module.three", log_dir=tmp_path)

    logger.info("hello from test")

    log_file = tmp_path / "test.module.three.log"
    assert "hello from test" in log_file.read_text(encoding="utf-8")
