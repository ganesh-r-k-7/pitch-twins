"""Orientation, shared colour scale and that every picture renders."""
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from pitchtwins import config, render


def _brightest_quadrant(image):
    """(row, column) of the lit quadrant, 0 = top / left."""
    light = np.asarray(image.convert("L"), dtype=float)
    h, w = light.shape[0] // 2, light.shape[1] // 2
    means = {(r, c): light[r * h:(r + 1) * h, c * w:(c + 1) * w].mean() for r in (0, 1) for c in (0, 1)}
    return max(means, key=means.get)


def _one_cell(row, column, count=50):
    grid = np.zeros((config.GRID_NY, config.GRID_NX))
    grid[row, column] = count
    return grid


def test_small_y_is_top_and_attack_goes_right():
    grid = _one_cell(1, config.GRID_NX - 2)
    assert _brightest_quadrant(Image.fromarray(render.heat_rgb(grid, (96, 64)))) == (0, 1)
    assert _brightest_quadrant(render.thumbnail(grid)) == (0, 1)


def test_colours_depend_on_shares_not_counts():
    grid = np.random.default_rng(0).integers(0, 9, (config.GRID_NY, config.GRID_NX))
    assert np.array_equal(render.heat_rgb(grid, (96, 64)), render.heat_rgb(grid * 10, (96, 64)))


def test_empty_grid_is_the_zero_colour():
    rgb = render.heat_rgb(np.zeros((config.GRID_NY, config.GRID_NX)), (96, 64))
    assert rgb.shape == (64, 96, 3)
    assert rgb.max() < 10


def test_thumbnails_are_saved_by_item_id(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    counts = np.ones((2, 3, config.GRID_NY, config.GRID_NX))
    render.save_thumbnails(pd.DataFrame({"item_id": ["LL1516-1", "LL1516-2"]}), counts)
    assert Image.open(tmp_path / "thumbs" / "LL1516-2.png").size == (96, 64)


def test_large_view_and_radar_render():
    counts = np.stack([_one_cell(3, 4), _one_cell(3, 4), np.zeros((config.GRID_NY, config.GRID_NX))])
    assert render.heatmap_figure(counts, "Iñigo Lekue", "no shots").size == (1000, 1180)
    row = pd.Series(50.0, index=list(render.RADAR_LABELS))
    row["np_xg"] = np.nan
    assert render.radar_card(row, "Beñat Etxebarria", "#009E73").size == (700, 700)


def test_theme_is_valid():
    with matplotlib.rc_context():  # keeps the global settings from leaking to other tests
        render.apply_theme()
        fig = Figure()
        fig.subplots().plot([0, 1], [1, 0])
        fig.canvas.draw()
        assert fig.get_facecolor()[:3] == matplotlib.colors.to_rgb(config.THEME["background"])
