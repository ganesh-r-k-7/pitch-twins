"""A small synthetic data set in the StatsBomb raw format.

Later tests use these fixtures:
    fixture_home   folder holding only the raw JSON (nothing built yet)
    fixture_env    environment variables that point the code at a folder
    prepared_home  session-wide folder after prepare_dataset.py has run
To read the built tables inside the test process, read files under
prepared_home directly, or run code in a subprocess with fixture_env(home):
pitchtwins.config reads PITCHTWINS_HOME only once, at import.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Fixture players play about 6 x 95 minutes, far below the real 900.
FIXTURE_MIN_MINUTES = 200

# (position, average x, average y); small y is the attacker's left
FORMATION = [
    ("Goalkeeper", 8, 40),
    ("Right Back", 45, 70),
    ("Right Center Back", 30, 52),
    ("Left Center Back", 30, 28),
    ("Left Back", 45, 10),
    ("Center Defensive Midfield", 50, 40),
    ("Right Center Midfield", 65, 52),
    ("Left Center Midfield", 65, 28),
    ("Right Wing", 85, 68),
    ("Left Wing", 85, 12),
    ("Center Forward", 98, 40),
]
SUBS = ["Left Wing", "Right Wing"]  # bench players 12 and 13
TEAMS = {101: "Alpha", 102: "Bravo", 103: "Charlie", 104: "Delta"}

END1 = (47, 30)  # Half End clock of the first half (2.5 min stoppage)
END2 = (93, 0)   # second half: 48 minutes
MATCH_MINUTES = 47.5 + 48.0

RED_CARD_PLAYER = 10103   # match 9001, sent off at 70:00
SUBBED_PLAYER = 10110     # Left Wing of Alpha, replaced at 60:00 in every match
SUB_PLAYER = 10112
MOVED_PLAYER = 10109      # match 9002, changes to Left Back at 75:00


def player_id(team_id, number):
    return (team_id - 100) * 10000 + 100 + number


def _interval(position, start, stop=None, from_period=1, to_period=None,
              start_reason="Starting XI", end_reason="Final Whistle"):
    return {"position": position, "from": start, "to": stop, "from_period": from_period,
            "to_period": to_period, "start_reason": start_reason, "end_reason": end_reason}


def _lineup(match_id, team_id):
    players = []
    positions = [f[0] for f in FORMATION] + SUBS
    for number, position in enumerate(positions, 1):
        pid = player_id(team_id, number)
        spans, cards = [], []
        if number <= 11:
            spans = [_interval(position, "00:00")]
        if number == 10:  # left winger goes off for number 12
            spans = [_interval(position, "00:00", "60:00", to_period=2,
                               end_reason="Substitution - Off (Tactical)")]
        if number == 12:
            spans = [_interval(position, "60:00", from_period=2,
                               start_reason="Substitution - On (Tactical)")]
        if match_id == 9001 and pid == RED_CARD_PLAYER:
            # as in the real data, the interval stays open after the card
            cards = [{"time": "70:00", "card_type": "Red Card", "period": 2}]
        if match_id == 9002 and pid == MOVED_PLAYER:
            spans = [_interval(position, "00:00", "75:00", to_period=2, end_reason="Tactical Shift"),
                     _interval("Left Back", "75:00", from_period=2, start_reason="Tactical Shift")]
        players.append({
            "player_id": pid,
            "player_name": f"{TEAMS[team_id]} Player {number:02d} Fullname",
            "player_nickname": f"{TEAMS[team_id][0]}{number:02d}" if number % 3 == 0 else None,
            "cards": cards,
            "positions": spans,
        })
    return {"team_id": team_id, "team_name": TEAMS[team_id], "lineup": players}


def _event(kind, period, minute, second=0, team_id=None, pid=None, location=None, **extra):
    event = {"type": {"name": kind}, "period": period, "minute": minute, "second": second, **extra}
    if team_id:
        event["team"] = {"id": team_id, "name": TEAMS[team_id]}
    if pid:
        event["player"] = {"id": pid, "name": str(pid)}
    if location:
        event["location"] = location
    return event


def _on_pitch(match_id, number, pid, minute):
    if number == 10:
        return minute < 60
    if number == 12:
        return minute >= 60
    if match_id == 9001 and pid == RED_CARD_PLAYER:
        return minute < 70
    return number <= 11


def _player_events(rng, match_id, team_id, number):
    """Random actions around the player's home spot."""
    pid = player_id(team_id, number)
    positions = [f[0] for f in FORMATION] + SUBS
    _, hx, hy = next(f for f in FORMATION if f[0] == positions[number - 1])

    def spot(x, y, spread):
        return [round(min(max(rng.gauss(x, spread), 0), 120), 1),
                round(min(max(rng.gauss(y, spread), 0), 80), 1)]

    kinds = ["Pass"] * 12 + ["Carry"] * 6 + ["Ball Receipt*"] * 6 + ["Pressure"] * 3 + [
        "Shot", "Dribble", "Ball Recovery", "Interception", "Clearance", "Block",
        "Miscontrol", "Duel"]
    events = []
    for kind in kinds:
        minute = rng.randrange(0, 90)
        if not _on_pitch(match_id, number, pid, minute):
            continue
        here = spot(hx, hy, 8)
        extra = {}
        if kind == "Pass":
            end = spot(here[0] + 8, here[1], 15)
            extra["pass"] = {"end_location": end,
                             "length": round(((end[0] - here[0]) ** 2 + (end[1] - here[1]) ** 2) ** 0.5, 2)}
            if rng.random() < 0.2:
                extra["pass"]["outcome"] = {"name": "Incomplete"}
            if rng.random() < 0.1:
                extra["pass"]["shot_assist"] = True
            if rng.random() < 0.1:
                extra["pass"]["cross"] = True
        elif kind == "Carry":
            extra["carry"] = {"end_location": spot(here[0] + 6, here[1], 6)}
        elif kind == "Shot":
            extra["shot"] = {"statsbomb_xg": round(rng.uniform(0.02, 0.4), 3),
                             "type": {"name": "Open Play"}, "outcome": {"name": "Saved"}}
        events.append(_event(kind, 1 if minute < 45 else 2, minute, rng.randrange(60),
                             team_id, pid, here, **extra))
    return events


def write_fixture(home):
    """Write matches, events, lineups and a stub licence; 12 matches, 4 teams."""
    home = Path(home)
    data_dir = home / "data"
    for folder in ("matches/11", "events", "lineups"):
        (data_dir / folder).mkdir(parents=True, exist_ok=True)
    (data_dir / "LICENSE.pdf").write_bytes(b"%PDF-1.4 fixture stub")  # no network needed
    rng = random.Random(7)
    pairs = [(a, b) for a in TEAMS for b in TEAMS if a != b]  # double round robin
    matches = []
    for n, (home_id, away_id) in enumerate(pairs):
        match_id = 9001 + n
        matches.append({
            "match_id": match_id, "match_date": f"2016-01-{n + 1:02d}",
            "home_team": {"home_team_id": home_id, "home_team_name": TEAMS[home_id]},
            "away_team": {"away_team_id": away_id, "away_team_name": TEAMS[away_id]},
        })
        events = [_event("Half Start", 1, 0, team_id=home_id)]  # no player
        for team_id in (home_id, away_id):
            events.append(_event("Half End", 1, *END1, team_id=team_id))
            events.append(_event("Half End", 2, *END2, team_id=team_id))
            events.append(_event("Substitution", 2, 60, team_id=team_id, pid=player_id(team_id, 10),
                                 substitution={"replacement": {"id": player_id(team_id, 12)}}))
            for number in range(1, 14):
                events += _player_events(rng, match_id, team_id, number)
        if match_id == 9001:
            striker = player_id(home_id, 11)
            events.append(_event("Shot", 1, 30, 0, home_id, striker, [108.0, 40.0],
                                 shot={"statsbomb_xg": 0.76, "type": {"name": "Penalty"},
                                       "outcome": {"name": "Goal"}}))
            events.append(_event("Pass", 1, 31, 0, home_id, striker, [120.5, -0.4],
                                 **{"pass": {"end_location": [121.0, 81.0], "length": 5.0}}))
        (data_dir / "events" / f"{match_id}.json").write_text(json.dumps(events))
        (data_dir / "lineups" / f"{match_id}.json").write_text(
            json.dumps([_lineup(match_id, home_id), _lineup(match_id, away_id)]))
    (data_dir / "matches" / "11" / "27.json").write_text(json.dumps(matches))
    return home


def make_env(home):
    """Environment for a subprocess working on a fixture folder."""
    return {**os.environ, "PITCHTWINS_HOME": str(home),
            "PITCHTWINS_MIN_MINUTES": str(FIXTURE_MIN_MINUTES)}


def run_prepare(home):
    """Run prepare_dataset.py on a fixture folder (12 matches, not 380)."""
    return subprocess.run(
        [sys.executable, str(ROOT / "prepare_dataset.py"), "--limit", "12"],
        env=make_env(home), cwd=ROOT, capture_output=True, text=True, check=True)


@pytest.fixture(scope="session")
def fixture_env():
    return make_env


@pytest.fixture(scope="session")
def fixture_home(tmp_path_factory):
    return write_fixture(tmp_path_factory.mktemp("pitchtwins_raw"))


@pytest.fixture(scope="session")
def prepared_home(tmp_path_factory):
    home = write_fixture(tmp_path_factory.mktemp("pitchtwins_prepared"))
    run_prepare(home)
    return home
