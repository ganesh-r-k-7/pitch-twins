"""Arrangements, clicking on the grid image and the command line."""
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from grid_generator import build_grid, short_name
from pitchtwins import arrange, config
from pitchtwins.store import Store

N = 47  # does not fill its last row
KINDS = list(config.ARRANGEMENTS)


def fake_store(n=N):
    rng = np.random.default_rng(0)
    features = rng.random((n, 5))
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    sim = features @ features.T
    meta = pd.DataFrame({"item_id": [f"X-{i}" for i in range(n)], "name": [f"Iñigo Player {i}" for i in range(n)],
                         "group": [config.GROUPS[i % 6] for i in range(n)]})
    counts = rng.integers(0, 5, (n, 3, config.GRID_NY, config.GRID_NX))
    sims = {m: sim for m in ("image", "touches", "stats", "hog")}
    return Store(meta, counts, None, None, None, sims, rng.random((n, 2)) * (1, 5))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("subset", [None, [3, 9, 11, 20, 41], [7], []])
def test_every_item_appears_exactly_once(kind, subset):
    grid = arrange.layout(fake_store(), kind, selected=9, subset=subset)
    assert grid.ndim == 2
    assert sorted(grid[grid >= 0]) == (list(range(N)) if subset is None else subset)


def test_random_order_is_reproducible():
    store = fake_store()
    a, b, c = (arrange.layout(store, "random", seed=s) for s in (1, 1, 2))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_similarity_zigzag_starts_at_the_selected_player():
    store = fake_store()
    grid = arrange.layout(store, "similarity", selected=5)
    walk = np.concatenate([row[::-1] if r % 2 else row for r, row in enumerate(grid)])
    walk = walk[walk >= 0]
    assert grid[0, 0] == 5
    assert np.all(np.diff(store.sim("image")[5][walk]) <= 0)


def test_adjacency_score_ignores_empty_cells():
    sim = np.arange(16.0).reshape(4, 4)
    # neighbours: 0-1, 0-2 and 1 above an empty cell
    assert arrange.adjacency_score([[0, 1], [2, -1]], sim) == pytest.approx((sim[0, 1] + sim[0, 2]) / 2)


def test_map_layout_beats_random_when_neighbours_are_close():
    store = fake_store()
    store.sims["image"] = -np.linalg.norm(store.map_xy[:, None] - store.map_xy[None], axis=2)
    score = {k: arrange.adjacency_score(arrange.layout(store, k), store.sim("image")) for k in ("map", "random")}
    assert score["map"] > score["random"]


def test_click_maps_back_to_every_tile(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)  # no thumbnails: drawn from counts
    store = fake_store()
    image, grid = build_grid(store, arrange.layout(store, "map"), selected=0, highlights=[1, 2])
    assert image.size == grid.size
    for idx in range(N):
        left, top, right, bottom = grid.box(idx)
        for x, y in ((left, top), (right - 1, bottom - 1)):
            assert grid.index_at(x, y) == idx
        cx, cy = (left + right) / 2, (top + bottom) / 2
        for scale in (0.4, 2.5):
            assert grid.index_at(cx * scale, cy * scale, shown_width=image.width * scale) == idx
        assert grid.index_at(cx * 0.5, cy * 0.3, image.width * 0.5, image.height * 0.3) == idx
        assert grid.index_at(right, cy) is None  # the gap
    assert grid.index_at(0, 0) is None
    assert grid.index_at(image.width + 50, image.height + 50) is None
    empty = np.argwhere(grid.layout < 0)
    assert len(empty)  # the last row is not full
    row, col = empty[0]
    assert grid.index_at(14 + col * (grid.tile_width + 6), 40 + row * (grid.tile_height + 6)) is None


def test_empty_filter_still_draws():
    store = fake_store()
    image, grid = build_grid(store, arrange.layout(store, subset=[]))
    assert image.size == grid.size
    assert grid.index_at(20, 50) is None


def test_long_names_are_shortened():
    assert short_name("Neymar", 100) == "Neymar"
    assert short_name("Miguel Ángel Guerrero", 100) == "M. Guerrero"
    assert short_name("Abcdefghijklmnopqrstuvwxyz", 60).endswith("…")


@pytest.fixture(scope="module")
def cli(prepared_home, fixture_env, tmp_path_factory):
    """Run main.py on a private copy of the fixture, with features extracted."""
    home = tmp_path_factory.mktemp("cli") / "home"
    shutil.copytree(prepared_home, home)

    def run(script, *args):
        return subprocess.run([sys.executable, str(ROOT / script), *args], env=fixture_env(home),
                              cwd=home, capture_output=True, text=True, encoding="utf-8")

    built = run("extract_features.py")
    assert built.returncode == 0, built.stderr
    run.home = home
    return run


def test_command_line(cli):
    listed = cli("main.py", "list")
    assert listed.returncode == 0, listed.stderr
    player = pd.read_csv(cli.home / "metadata.csv")["item_id"].iat[0]
    commands = [["evaluate"], ["similar", "--player", player, "--k", "3", "--save", "twins.png"],
                ["similar", "--player", player, "--method", "hybrid", "--k", "200", "--save", "hybrid.png"]]
    commands += [["grid", "--arrangement", kind, "--player", player, "--save", f"{kind}.png"] for kind in KINDS]
    for command in commands:
        done = cli("main.py", *command)
        assert done.returncode == 0, (command, done.stderr)
    assert all((cli.home / f"{name}.png").is_file() for name in ["twins", *KINDS])
    done = cli("grid_generator.py")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("args, message", [
    (["similar", "--player", "Nobody At All"], "No player matches"),
    (["similar", "--player", "Player"], "ambiguous"),
    (["grid", "--arrangement", "similarity"], "needs --player"),
    (["similar", "--player", "Player", "--k", "0"], "at least 1"),
])
def test_errors_are_friendly(cli, args, message):
    done = cli("main.py", *args)
    assert done.returncode != 0
    assert message in done.stderr and "Traceback" not in done.stderr
