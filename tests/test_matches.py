"""The match level on the synthetic fixture, plus the statistics on hand-made maps."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import match_level
from conftest import ROOT
from pitchtwins import config, matches

MATCHES, N_ITEMS = 12, 12 * 2 * 12  # 12 players per team and match have events


@pytest.fixture(scope="module")
def built(prepared_home, tmp_path_factory):
    """(folder, store) built from the fixture tables."""
    folder = tmp_path_factory.mktemp("match_cache")
    with pytest.MonkeyPatch.context() as patch:
        for name in ("EVENTS_PATH", "APPEARANCES_PATH", "POSITION_MINUTES_PATH"):
            patch.setattr(config, name, prepared_home / "outputs" / getattr(config, name).name)
        matches.build(folder, min_touches=1)
    return folder, matches.load_matches(folder)


def test_absent_cache_is_none(tmp_path):
    assert matches.load_matches(tmp_path) is None


def test_items_ids_and_counts(built, prepared_home):
    ms = built[1]
    assert len(ms.items) == N_ITEMS and ms.items["item_id"].is_unique
    first = ms.items.iloc[0]
    assert first["item_id"] == f"LL1516-{first['match_id']}-{first['player_id']}"
    events = pd.read_parquet(prepared_home / "outputs" / "events.parquet")
    events = events[events["type"].isin(config.TOUCH_TYPES)]
    own = events[(events["match_id"] == first["match_id"]) & (events["player_id"] == first["player_id"])]
    assert ms.counts[0].sum() == len(own) == first["touches"]
    assert ms.items["opponent"].notna().all() and (ms.items["opponent"] != ms.items["team"]).all()
    assert list(ms.items["date"]) == sorted(ms.items["date"])


def test_pages_clicks_and_filters(built):
    ms = built[1]
    image, grid, pages, total = matches.page_view(ms, "random", page=1, per_page=50, seed=3)
    assert (pages, total) == (6, N_ITEMS)
    for idx in grid.layout[grid.layout >= 0]:
        left, top, right, bottom = grid.box(idx)
        assert grid.index_at((left + right) // 2, (top + bottom) // 2) == idx
        assert right <= image.width and bottom <= image.height
    assert grid.index_at(0, 0) is None
    # out of range pages are clamped, an empty filter is not an error
    assert matches.page_view(ms, page=99, per_page=50)[1].layout.max() == N_ITEMS - 1
    assert matches.page_view(ms, team="Nobody")[2:] == (1, 0)
    keepers = matches.select(ms, team="Alpha", group="GK")
    assert len(keepers) == 6 and matches.page_view(ms, group=["GK"])[3] == 24
    pid = int(ms.items["player_id"].iat[0])
    assert matches.page_view(ms, player=pid)[3] == 6


def test_similarity_order_twins_and_detail(built):
    ms = built[1]
    _, grid, _, _ = matches.page_view(ms, "similarity", selected=40, per_page=50)
    assert grid.layout[0, 0] == 40
    with pytest.raises(ValueError):
        matches.page_view(ms, "similarity")
    twins = ms.twins(40, 5)
    assert len(twins) == 5 and 40 not in set(twins["idx"])
    assert twins["score"].is_monotonic_decreasing
    assert matches.detail_image(ms, 40).size == (1000, 800)


def test_retrieval_never_uses_the_same_match():
    features = np.eye(3, dtype=np.float32)[[0, 0, 0, 1]]  # item 1 is a perfect copy from the same match
    players, match_ids = np.array([1, 2, 1, 2]), np.array([10, 10, 11, 12])
    hit, _, chance, best = match_level.retrieve(features, players, match_ids)
    assert best[0] == 2 and hit[0] == 1 and chance[0] == pytest.approx(1 / 2)
    assert best[1] != 0


def test_side_switcher_is_less_consistent_than_a_fixed_player():
    rng = np.random.default_rng(0)

    def match(row):
        where = np.zeros((16, 24))
        where[row - 2:row + 3, 8:16] = 1
        return rng.multinomial(120, where.ravel() / where.sum()).reshape(16, 24)

    counts = np.array([match(3) for _ in range(12)] + [match(3 if i % 2 else 12) for i in range(12)])
    table, pairs = match_level.consistency(counts, np.repeat([1, 2], 12), n_touches=50, draws=3)
    assert abs(table.at[1, "excess"]) < 0.05 and table.at[2, "excess"] < -0.2
    low, high = match_level.match_interval(pairs[2], rng)
    assert low < table.at[2, "observed"] < high
    assert match_level.mean_pairwise(np.eye(3)) == 0


def test_command_line_writes_under_the_fixture_home(prepared_home, fixture_env, tmp_path):
    # a copy, because other tests share prepared_home
    home = shutil.copytree(prepared_home, tmp_path / "home")
    subprocess.run([sys.executable, str(ROOT / "match_level.py"), "--n-touches", "10", "--min-matches", "3"],
                   env=fixture_env(home), cwd=ROOT, capture_output=True, text=True, check=True)
    results = json.loads((home / "assets" / "results_matches.json").read_text())
    assert results["players_ranked"] > 0
    for caption in results["captions"]:
        assert (home / "assets" / "figures" / caption["figure"]).is_file()
    assert matches.load_matches(home / "outputs" / "matches") is not None
