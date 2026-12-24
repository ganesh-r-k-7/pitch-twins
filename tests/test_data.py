import pandas as pd
import pytest

import conftest as fx
from pitchtwins import config, data

END1 = 47 * 60 + 30
END2 = 93 * 60


def span(position, start, stop=None, from_period=1, to_period=None):
    return {"position": position, "from": start, "to": stop,
            "from_period": from_period, "to_period": to_period}


def minutes(positions, cards=(), replaced_at=None):
    spans = data.player_intervals(positions, cards, END1, END2, replaced_at)
    return sum(stop - start for _, start, stop in spans) / 60


def test_full_match_includes_both_stoppages():
    assert minutes([span("Left Back", "00:00")]) == pytest.approx(95.5)


def test_substitution_after_first_half_stoppage():
    # 60:00 on the clock is 47.5 + 15 minutes of play
    off = span("Left Wing", "00:00", "60:00", to_period=2)
    on = span("Left Wing", "60:00", from_period=2)
    assert minutes([off]) == pytest.approx(62.5)
    assert minutes([on]) == pytest.approx(33.0)
    assert minutes([off]) + minutes([on]) == pytest.approx(95.5)


def test_first_half_stoppage_clock_is_not_the_second_half():
    assert minutes([span("Left Back", "00:00", "46:00", to_period=1)]) == pytest.approx(46.0)


def test_red_card_cuts_an_open_interval():
    card = {"card_type": "Second Yellow", "time": "70:00", "period": 2}
    assert minutes([span("Right Back", "00:00")], [card]) == pytest.approx(72.5)
    yellow = dict(card, card_type="Yellow Card")
    assert minutes([span("Right Back", "00:00")], [yellow]) == pytest.approx(95.5)


def test_substituted_player_cannot_return():
    # seen in real lineups: off injured, "Player On" interval left open, then replaced
    positions = [span("Left Back", "00:00", "40:00", to_period=1), span("Left Back", "41:00")]
    assert minutes(positions, replaced_at=41 * 60) == pytest.approx(40.0)


def test_off_and_back_on_and_position_change():
    positions = [span("Left Back", "00:00", "20:00", to_period=1),
                 span("Left Back", "23:00", "75:00", to_period=2),
                 span("Left Wing", "75:00", from_period=2)]
    spans = data.player_intervals(positions, [], END1, END2)
    assert [p for p, _, _ in spans] == ["Left Back", "Left Back", "Left Wing"]
    assert minutes(positions) == pytest.approx(95.5 - 3)
    assert data.explained_absence(spans, [], [20 * 60], END1, END2) == 3 * 60


@pytest.mark.parametrize("name, group", [
    ("Goalkeeper", "GK"), ("Center Back", "CB"), ("Left Center Back", "CB"),
    ("Right Back", "FB"), ("Left Wing Back", "FB"), ("Center Defensive Midfield", "DM"),
    ("Right Defensive Midfield", "DM"), ("Left Center Midfield", "CM"), ("Center Midfield", "CM"),
    ("Center Attacking Midfield", "CM"), ("Left Midfield", "W"), ("Right Attacking Midfield", "W"),
    ("Left Wing", "W"), ("Center Forward", "ST"), ("Right Center Forward", "ST"),
    ("Secondary Striker", "ST"),
])
def test_position_groups(name, group):
    assert config.position_group(name) == group


def test_unknown_position_raises():
    with pytest.raises(ValueError):
        config.position_group("Sweeper")


def test_event_row_clips_and_marks_completion():
    event = {"type": {"name": "Pass"}, "period": 1, "team": {"id": 1}, "player": {"id": 2},
             "location": [120.5, -0.4], "pass": {"end_location": [121, 81], "length": 3.0}}
    row = data.event_row(event, 9)
    assert (row["x"], row["y"], row["end_x"], row["end_y"]) == (120, 0, 120, 80)
    assert row["completed"] and not row["penalty"]
    event["pass"]["outcome"] = {"name": "Incomplete"}
    assert not data.event_row(event, 9)["completed"]
    assert data.event_row({k: v for k, v in event.items() if k != "player"}, 9) is None


def read(home, name):
    return pd.read_parquet(home / "outputs" / f"{name}.parquet")


def test_built_tables(prepared_home):
    events = read(prepared_home, "events")
    assert events.x.between(0, 120).all() and events.y.between(0, 80).all()
    assert events.penalty.sum() == 1
    assert not events[events.type != "Pass"].completed.any()

    appearances = read(prepared_home, "appearances").set_index(["match_id", "player_id"])
    assert appearances.minutes[(9001, fx.RED_CARD_PLAYER)] == pytest.approx(72.5)
    assert appearances.minutes[(9001, fx.SUBBED_PLAYER)] == pytest.approx(62.5)
    assert appearances.minutes[(9001, fx.SUB_PLAYER)] == pytest.approx(33.0)
    moved = read(prepared_home, "position_minutes")
    moved = moved[(moved.match_id == 9002) & (moved.player_id == fx.MOVED_PLAYER)]
    assert dict(zip(moved.position, moved.minutes)) == pytest.approx(
        {"Right Wing": 77.5, "Left Back": 18.0})

    meta = pd.read_csv(prepared_home / "metadata.csv")
    assert "GK" not in set(meta.group)
    assert set(meta.group) == set(config.GROUPS)
    assert len(meta) >= 40 and (meta.minutes >= fx.FIXTURE_MIN_MINUTES).all()
    assert meta.name.notna().all()


def test_ids_stable_across_two_builds(prepared_home):
    first = (prepared_home / "metadata.csv").read_text()
    events = read(prepared_home, "events")
    fx.run_prepare(prepared_home)
    assert (prepared_home / "metadata.csv").read_text() == first
    pd.testing.assert_frame_equal(read(prepared_home, "events"), events)
