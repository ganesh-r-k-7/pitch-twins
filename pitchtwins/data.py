"""Download the raw JSON, parse it once, and build the small tables."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd
import requests

from . import config

SENT_OFF = ("Red Card", "Second Yellow")


# ---------------------------------------------------------------- download

def write_atomic(path, content):
    """Write via a temporary file, so an interrupted run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def is_valid(path):
    """Cheap check of an existing file (parsing 1 GB again would be slow)."""
    if not path.is_file() or path.stat().st_size < 2:
        return False
    with path.open("rb") as f:
        head = f.read(4)
        f.seek(max(0, path.stat().st_size - 16))
        tail = f.read().rstrip()
    if path.suffix == ".pdf":
        return head == b"%PDF"
    return head[:1] == b"[" and tail.endswith(b"]")


def fetch(url, path, tries=4):
    """Download one file unless a valid copy is already there."""
    if is_valid(path):
        return
    for attempt in range(tries):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            if path.suffix == ".json":
                response.json()  # never save a broken or HTML reply
            elif not response.content.startswith(b"%PDF"):
                raise ValueError(f"not a PDF: {url}")
            write_atomic(path, response.content)
            return
        except (requests.RequestException, ValueError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def raw_path(kind, match_id):
    return config.DATA_DIR / kind / f"{match_id}.json"


def download(limit=None, workers=12):
    """Fetch matches, events, lineups and the licence; return the chosen matches."""
    matches_path = config.DATA_DIR / "matches" / str(config.COMPETITION_ID) / f"{config.SEASON_ID}.json"
    fetch(config.MATCHES_URL, matches_path)
    matches = json.loads(matches_path.read_bytes())
    matches.sort(key=lambda m: (m["match_date"], m["match_id"]))
    matches = matches[:limit]
    jobs = []
    for m in matches:
        i = m["match_id"]
        jobs.append((config.EVENTS_URL.format(match_id=i), raw_path("events", i)))
        jobs.append((config.LINEUPS_URL.format(match_id=i), raw_path("lineups", i)))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: fetch(*job), jobs))
    try:
        fetch(config.LICENSE_URL, config.DATA_DIR / "LICENSE.pdf")
    except (requests.RequestException, ValueError) as error:
        print(f"Warning: could not fetch the licence: {error}")
    return matches


# ----------------------------------------------------------------- minutes

def seconds(clock):
    """'MM:SS' to seconds."""
    minutes, secs = clock.split(":")
    return int(minutes) * 60 + int(secs)


def half_ends(events):
    """Match clock (seconds) at the end of each half, from the Half End events."""
    ends = {}
    for e in events:
        if e["type"]["name"] == "Half End":
            clock = e["minute"] * 60 + e["second"]
            ends[e["period"]] = max(clock, ends.get(e["period"], 0))
    return ends[1], ends[2]


def elapsed(clock, period, end1):
    """Real seconds played since kick-off.

    The clock restarts at 45:00 for the second half, so first-half stoppage
    time has to be added back.
    """
    return clock if period == 1 else end1 + clock - 45 * 60


def event_times(events, kind, end1):
    """{player_id: [elapsed seconds]} for Substitution (off) or Player Off events."""
    times = {}
    for e in events:
        if e["type"]["name"] == kind:
            t = elapsed(e["minute"] * 60 + e["second"], e["period"], end1)
            times.setdefault(e["player"]["id"], []).append(t)
    return times


def player_intervals(positions, cards, end1, end2, replaced_at=None):
    """Turn a lineup entry into [(position, start, stop)] in elapsed seconds.

    The raw intervals can stay open after a red card, and also after a
    substitution (when the player was off the pitch just before it), so both
    are cut here. `replaced_at` comes from the Substitution event.
    """
    full_time = elapsed(end2, 2, end1)

    def at(clock, period):
        t = elapsed(seconds(clock), period, end1)
        return max(0, min(t, end1 if period == 1 else full_time))

    cap = full_time if replaced_at is None else min(full_time, replaced_at)
    for card in cards:
        if card["card_type"] in SENT_OFF:
            cap = min(cap, at(card["time"], card["period"]))
    spans = []
    for p in positions:
        start = at(p["from"], p["from_period"])
        stop = full_time if p["to"] is None else at(p["to"], p["to_period"])
        spans.append((start, stop, p["position"]))

    result, previous = [], 0
    for start, stop, position in sorted(spans, key=lambda s: (s[0], s[1])):
        start, stop = max(start, previous), min(stop, cap)
        if stop > start:
            result.append((position, start, stop))
            previous = stop
    return result


def explained_absence(intervals, cards, off_times, end1, end2, replaced_at=None):
    """Seconds a team was legitimately a player short because of this player.

    Only used to check the minutes: a sending off, or time spent off the pitch
    (injury treatment) before returning, being replaced or the final whistle.
    """
    if not intervals:
        return 0
    full_time = elapsed(end2, 2, end1)
    total = sum(after[1] - before[2] for before, after in zip(intervals, intervals[1:])
                if before[2] in off_times)
    last_stop = intervals[-1][2]
    sent_off = any(c["card_type"] in SENT_OFF
                   and elapsed(seconds(c["time"]), c["period"], end1) == last_stop for c in cards)
    if sent_off:
        total += full_time - last_stop
    elif last_stop in off_times:
        total += min(full_time, full_time if replaced_at is None else replaced_at) - last_stop
    return total


# ------------------------------------------------------------------ events

def clip(location):
    """Keep coordinates on the pitch; a few events are just outside it."""
    x, y = location[0], location[1]
    return min(max(x, 0.0), config.PITCH_LENGTH), min(max(y, 0.0), config.PITCH_WIDTH)


def event_row(e, match_id):
    """One row of the events table, or None if the event is not used."""
    kind = e["type"]["name"]
    if kind not in config.EVENT_TYPES or "player" not in e or "location" not in e:
        return None
    pas, shot = e.get("pass", {}), e.get("shot", {})
    x, y = clip(e["location"])
    end = pas.get("end_location") or e.get("carry", {}).get("end_location")
    end_x, end_y = clip(end) if end else (float("nan"), float("nan"))
    return {
        "match_id": match_id,
        "player_id": e["player"]["id"],
        "team_id": e["team"]["id"],
        "type": kind,
        "period": e["period"],
        "x": x, "y": y, "end_x": end_x, "end_y": end_y,
        "length": pas.get("length", float("nan")),
        "completed": kind == "Pass" and "outcome" not in pas,
        "cross": bool(pas.get("cross", False)),
        "key_pass": bool(pas.get("shot_assist") or pas.get("goal_assist")),
        "penalty": shot.get("type", {}).get("name") == "Penalty",
        "xg": shot.get("statsbomb_xg", float("nan")),
    }


# ------------------------------------------------------------------ tables

def parse_match(match):
    """Parse one match into event, appearance, position and check rows."""
    match_id, date = match["match_id"], match["match_date"]
    events = json.loads(raw_path("events", match_id).read_bytes())
    lineups = json.loads(raw_path("lineups", match_id).read_bytes())
    end1, end2 = half_ends(events)
    full_time = elapsed(end2, 2, end1)

    event_rows = [row for e in events if (row := event_row(e, match_id))]
    replaced = {p: min(t) for p, t in event_times(events, "Substitution", end1).items()}
    went_off = event_times(events, "Player Off", end1)
    appearances, position_rows, checks = [], [], []
    for team in lineups:
        total, explained, listed = 0, 0, 0
        for entry in team["lineup"]:
            player_id, cards = entry["player_id"], entry.get("cards", [])
            intervals = player_intervals(entry["positions"], cards, end1, end2,
                                         replaced.get(player_id))
            listed += bool(entry["positions"])
            explained += explained_absence(intervals, cards, went_off.get(player_id, ()),
                                           end1, end2, replaced.get(player_id))
            per_position = {}
            for position, start, stop in intervals:
                per_position[position] = per_position.get(position, 0) + stop - start
            played = sum(per_position.values())
            total += played
            if not played:
                continue
            appearances.append({
                "match_id": match_id, "match_date": date, "player_id": player_id,
                "player_name": entry["player_name"], "nickname": entry.get("player_nickname"),
                "team_id": team["team_id"], "team": team["team_name"], "minutes": played / 60,
            })
            for position, secs in sorted(per_position.items()):
                position_rows.append({
                    "match_id": match_id, "player_id": player_id, "position": position,
                    "group": config.position_group(position), "minutes": secs / 60,
                })
        checks.append({
            "match_id": match_id, "team": team["team_name"], "length": full_time / 60,
            "total": total / 60, "deficit": (11 * full_time - total) / 60,
            "explained": explained / 60, "listed": listed,
        })
    return pd.DataFrame(event_rows), appearances, position_rows, checks


def build_metadata(appearances, position_minutes, min_minutes):
    """One row per outfield player with enough minutes, sorted by team then name."""
    totals = appearances.groupby("player_id").agg(
        minutes=("minutes", "sum"), appearances=("match_id", "nunique"))
    by_position = position_minutes.groupby(["player_id", "position"])["minutes"].sum()
    # most minutes wins; a tie goes to the first name alphabetically
    main = by_position.reset_index().sort_values(
        ["minutes", "position"], ascending=[False, True]).drop_duplicates("player_id")
    main = main.set_index("player_id")["position"]
    team_minutes = appearances.groupby(["player_id", "team"])["minutes"].sum().reset_index()
    teams = team_minutes.sort_values(["minutes", "team"], ascending=[False, True]) \
        .groupby("player_id")["team"].agg(list)
    names = appearances.drop_duplicates("player_id").set_index("player_id")

    rows = []
    for player_id, total in totals.iterrows():
        position = main[player_id]
        group = config.position_group(position)
        # tiny tolerance so that float sums do not decide the cut-off
        if group == "GK" or total.minutes < min_minutes - 1e-6:
            continue
        full_name = names.at[player_id, "player_name"]
        nickname = names.at[player_id, "nickname"]
        rows.append({
            "item_id": f"{config.ITEM_PREFIX}-{player_id}",
            "player_id": player_id,
            "name": nickname if isinstance(nickname, str) and nickname else full_name,
            "full_name": full_name,
            "team": teams[player_id][0],
            "teams": "; ".join(teams[player_id]),
            "position": position,
            "group": group,
            "minutes": round(total.minutes, 2),
            "appearances": int(total.appearances),
        })
    columns = ["item_id", "player_id", "name", "full_name", "team", "teams",
               "position", "group", "minutes", "appearances"]
    meta = pd.DataFrame(rows, columns=columns)
    return meta.sort_values(["team", "name", "player_id"]).reset_index(drop=True)


def save_table(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if path.suffix == ".csv":
        frame.to_csv(tmp, index=False)
    else:
        frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def build_tables(matches, processes=None):
    """Parse all chosen matches in parallel and write the cached tables."""
    with ProcessPoolExecutor(processes) as pool:
        parts = list(pool.map(parse_match, matches))  # map keeps the match order
    events = pd.concat([p[0] for p in parts], ignore_index=True)
    appearances = pd.DataFrame([row for p in parts for row in p[1]])
    position_minutes = pd.DataFrame([row for p in parts for row in p[2]])
    checks = pd.DataFrame([row for p in parts for row in p[3]])
    metadata = build_metadata(appearances, position_minutes, config.MIN_MINUTES)
    save_table(events, config.EVENTS_PATH)
    save_table(appearances, config.APPEARANCES_PATH)
    save_table(position_minutes, config.POSITION_MINUTES_PATH)
    save_table(metadata, config.METADATA_PATH)
    return events, appearances, position_minutes, metadata, checks
