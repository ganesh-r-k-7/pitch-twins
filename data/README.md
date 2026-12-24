# Data

This folder is git-ignored. The data is not part of this repository and must not be redistributed.

**Source:** StatsBomb Open Data, La Liga 2015/16 (competition 11, season 27),
https://github.com/hudl/open-data

## Get it

From the repository root:

    python prepare_dataset.py            # all 380 matches, about 1.1 GB
    python prepare_dataset.py --limit 5  # quick test

`--limit` replaces the tables and `metadata.csv` with ones built from those matches only. Nobody
reaches 900 minutes in a few matches, so lower `PITCHTWINS_MIN_MINUTES` to list players.
A full run restores the real tables.

The script skips files that are already here, so it can be re-run after an interruption.
It saves `matches/11/27.json`, `events/<match_id>.json`, `lineups/<match_id>.json` and
`LICENSE.pdf`, then writes the tables to `outputs/` and `metadata.csv` to the root.

## Terms

Read `LICENSE.pdf` (StatsBomb Public Data User Agreement). In short: do not provide the data
to third parties, do not use it commercially, and credit StatsBomb with their logo in any
published analysis. StatsBomb asks users to register at
https://www.statsbomb.com/resource-centre
