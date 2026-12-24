"""Download the StatsBomb La Liga 2015/16 data and build the cached tables.

    python prepare_dataset.py            # all 380 matches
    python prepare_dataset.py --limit 5  # quick test

--limit replaces the tables with ones for those matches only; set
PITCHTWINS_MIN_MINUTES low to list players. A full run restores them.
"""
import argparse
import sys

from pitchtwins import config, data

TOLERANCE = 0.05  # minutes


def summary(matches, events, appearances, position_minutes, metadata, checks, limit):
    """Print measured counts next to the figures expected from the plan."""
    full = limit is None and len(matches) == config.EXPECTED_MATCHES

    def line(label, value, expected=None):
        note = f"   (plan: {expected})" if full and expected is not None else ""
        print(f"  {label:<34}{value}{note}")

    print("Summary")
    line("matches", len(matches), config.EXPECTED_MATCHES)
    line("event rows kept", len(events))
    line("lineup appearances (with position)", int(checks.listed.sum()), 10550)
    line("appearances with minutes > 0", len(appearances))
    actions = events[events.type.isin(["Pass", "Carry", "Shot"])].groupby(["match_id", "player_id"]).size()
    line("player-matches with >= 10 actions", int((actions >= 10).sum()), 9978)
    line("mean match length (min)", round(checks.length.mean(), 2), "about 94")
    line(f"outfield players >= {config.MIN_MINUTES:g} min", len(metadata), 320)
    counts = metadata.group.value_counts()
    plan = {"FB": 69, "W": 63, "CB": 62, "DM": 52, "ST": 43, "CM": 31}
    for group in config.GROUPS:
        line(f"  {group}", int(counts.get(group, 0)), plan[group])
    line("players with more than one team", int(metadata.teams.str.contains("; ").sum()), 4)

    print("Position names found (lineups)")
    for position, rows in position_minutes.position.value_counts().sort_index().items():
        print(f"  {position:<28}{config.position_group(position):<4}{rows}")

    over = checks[checks.deficit < -TOLERANCE]
    unexplained = checks[(checks.deficit - checks.explained).abs() > TOLERANCE]
    print("Minutes check (team total against 11 x match length)")
    line("team-matches", len(checks))
    line("exactly full", int((checks.deficit.abs() <= TOLERANCE).sum()))
    line("short, explained (red card/off)", int(((checks.deficit > TOLERANCE)
         & ((checks.deficit - checks.explained).abs() <= TOLERANCE)).sum()))
    line("above 11 x length", len(over))
    line("unexplained differences", len(unexplained))
    for row in unexplained.itertuples():
        print(f"    match {row.match_id} {row.team}: short by {row.deficit:.2f} min, "
              f"explained {row.explained:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="use only the first N matches (by date)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    print(f"Downloading into {config.DATA_DIR} ...")
    matches = data.download(args.limit)
    expected = args.limit or config.EXPECTED_MATCHES
    missing = [m["match_id"] for m in matches
               if not all(data.is_valid(data.raw_path(k, m["match_id"])) for k in ("events", "lineups"))]
    print(f"Verified {len(matches) - len(missing)} matches (expected {expected})")
    if missing:
        sys.exit(f"Missing or broken files for matches: {missing[:10]}")
    if len(matches) != expected:
        print(f"Warning: the match list has {len(matches)} matches, not {expected}")

    print("Building tables ...")
    summary(matches, *data.build_tables(matches), args.limit)
    print(f"Wrote {config.METADATA_PATH} and tables in {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
