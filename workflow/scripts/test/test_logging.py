"""Log records longer than MAX_LOG_MESSAGE_LENGTH are cut on the handlers configure_logging sets up."""

import logging

from _helpers import MAX_LOG_MESSAGE_LENGTH, TruncateLongMessages


def record(msg, args=None):
    return logging.LogRecord("pypsa.optimization.constraints", logging.WARNING, __file__, 1, msg, args, None)


def test_long_message_is_cut_with_the_count_left_out():
    names = [f"p{i} battery" for i in range(20000)]
    rec = record("StorageUnits %s: per-period cyclic overrides global cyclic.", (names,))
    full = len(rec.getMessage())
    assert TruncateLongMessages().filter(rec)
    message = rec.getMessage()
    assert message.startswith("StorageUnits ['p0 battery'")
    assert message.endswith(f"... [{full - MAX_LOG_MESSAGE_LENGTH:,} more characters]")
    assert len(message) < MAX_LOG_MESSAGE_LENGTH + 40


def test_short_message_is_untouched():
    rec = record("Added %d TCT constraints.", (12,))
    assert TruncateLongMessages().filter(rec)
    assert rec.getMessage() == "Added 12 TCT constraints."
    assert rec.args == (12,)
