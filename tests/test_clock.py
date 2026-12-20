"""Tests for foursight.clock. Run: python -m pytest tests/test_clock.py -v"""

import pytest

from foursight.clock import COMMON_TIME_CONTROLS, Clocks, TimeControl
from foursight.pieces import Color


@pytest.mark.parametrize(
    "text, base, increment",
    [
        ("1|7", 60, 7),
        ("1|1", 60, 1),
        ("10 min", 600, 0),
        ("10m", 600, 0),
        ("1 min", 60, 0),
        ("4 min", 240, 0),
        ("3 min", 180, 0),
        ("8 min", 480, 0),
        ("30 sec", 30, 0),
        ("15 sec", 15, 0),
        ("15s", 15, 0),
    ],
)
def test_parse(text, base, increment):
    assert TimeControl.parse(text) == TimeControl(base, increment)


def test_all_common_time_controls_parse():
    for text in COMMON_TIME_CONTROLS:
        TimeControl.parse(text)


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        TimeControl.parse("fast")


def test_charge_subtracts_then_adds_increment():
    clocks = Clocks(TimeControl.parse("1|7"))

    assert clocks.charge(Color.RED, 10) is False
    assert clocks.remaining[Color.RED] == 57
    assert clocks.remaining[Color.BLUE] == 60


def test_flagging_when_time_is_used_up():
    clocks = Clocks(TimeControl.parse("15 sec"))

    assert clocks.charge(Color.RED, 14.9) is False
    assert clocks.charge(Color.RED, 15) is True
    assert clocks.remaining[Color.RED] == 0.0


def test_no_increment_is_given_on_a_flag():
    clocks = Clocks(TimeControl.parse("1|7"))

    assert clocks.charge(Color.RED, 60) is True
    assert clocks.remaining[Color.RED] == 0.0
