import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.predictor.timing import estimate_remaining, format_duration


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, "0:00:00"),
        (0.4, "0:00:00"),
        (59.6, "0:01:00"),
        (61, "0:01:01"),
        (3599.7, "1:00:00"),
        (3661, "1:01:01"),
        (100 * 3600, "100:00:00"),
    ],
)
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


def test_estimate_remaining_uses_the_average_epoch():
    assert estimate_remaining(100.0, completed=1, total=30) == pytest.approx(2900.0)
    assert estimate_remaining(300.0, completed=4, total=10) == pytest.approx(450.0)
    assert estimate_remaining(500.0, completed=5, total=5) == 0.0


@pytest.mark.parametrize(("completed", "total"), [(0, 5), (6, 5)])
def test_estimate_remaining_rejects_impossible_progress(completed, total):
    with pytest.raises(ValueError):
        estimate_remaining(10.0, completed, total)
