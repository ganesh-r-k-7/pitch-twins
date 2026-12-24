"""Turn the event tables into pitch images and per-90 statistics.

`ids` is the list of player_ids in item order; every output follows that order.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, zoom
from skimage.feature import hog

from . import config

CHANNELS = ("touches", "passes", "shots")


def count_grids(events, ids, nx=config.GRID_NX, ny=config.GRID_NY, penalties=False):
    """Raw counts (n, 3, ny, nx): touches, pass origins, shot origins.

    Row 0 is small y (the attacker's left); nothing is flipped.
    Penalties are left out of the shot channel by default: they all come from
    one spot and say who takes penalties, not where a player shoots from.
    """
    ids = pd.Index(ids)
    item = ids.get_indexer(events["player_id"])
    kind = events["type"]
    shots = kind == "Shot"
    if not penalties:
        shots &= ~events["penalty"]
    # x = 120 and y = 80 belong to the last cell
    col = np.minimum((events["x"].to_numpy() * nx / config.PITCH_LENGTH).astype(int), nx - 1)
    row = np.minimum((events["y"].to_numpy() * ny / config.PITCH_WIDTH).astype(int), ny - 1)
    cell = item * (ny * nx) + row * nx + col

    size = len(ids) * ny * nx
    grids = []
    for mask in (kind.isin(config.TOUCH_TYPES), kind == "Pass", shots):
        keep = mask.to_numpy() & (item >= 0)
        grids.append(np.bincount(cell[keep], minlength=size).reshape(len(ids), ny, nx))
    return np.stack(grids, axis=1)


def l2_normalise(x):
    """Unit rows; a zero row stays zero instead of becoming NaN."""
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norm > 0, norm, 1)


def image_features(counts, sigma=config.SIGMA, channels=(0, 1, 2)):
    """Blur, divide by the sum, square root and L2 normalise each channel; concatenate."""
    grids = counts[:, list(channels)].astype(float)  # an int input would truncate the blur
    if sigma > 0:
        grids = gaussian_filter(grids, sigma=(0, 0, sigma, sigma), mode="reflect")
    total = grids.sum(axis=(2, 3), keepdims=True)
    grids = np.sqrt(grids / np.where(total > 0, total, 1))
    parts = [l2_normalise(grids[:, c].reshape(len(grids), -1)) for c in range(grids.shape[1])]
    return l2_normalise(np.hstack(parts))


def stats_table(events, appearances, ids):
    """Per-90 statistics plus pass completion, one row per id.

    Minutes come from `appearances`, so passing half a season gives half minutes.
    """
    kind = events["type"]
    is_pass, is_carry = kind == "Pass", kind == "Carry"
    shot = (kind == "Shot") & ~events["penalty"]
    completed = is_pass & events["completed"]
    forward = events["end_x"] - events["x"] >= 10
    totals = pd.DataFrame({
        "touches": kind.isin(config.TOUCH_TYPES),
        "passes": is_pass,
        "progressive_passes": completed & forward,
        "key_passes": events["key_pass"],
        "crosses": events["cross"],
        "long_passes": is_pass & (events["length"] > 30),
        "carries": is_carry,
        "progressive_carries": is_carry & forward,
        "np_shots": shot,
        "np_xg": events["xg"].where(shot, 0).fillna(0),
        "dribbles": kind == "Dribble",
        "pressures": kind == "Pressure",
        "interceptions": kind == "Interception",
        "clearances": kind == "Clearance",
        "recoveries": kind == "Ball Recovery",
        "duels": kind == "Duel",
        "blocks": kind == "Block",
        "completed": completed,
    }).astype(float).groupby(events["player_id"]).sum().reindex(ids, fill_value=0)

    minutes = appearances.groupby("player_id")["minutes"].sum().reindex(ids, fill_value=0)
    done = totals.pop("completed")
    completion = done / totals["passes"].where(totals["passes"] > 0)
    table = totals.div(minutes.where(minutes > 0) / 90, axis=0)
    table["pass_completion"] = completion
    return table.fillna(0)


def zscore(values, mean=None, std=None):
    """Standardise columns; pass mean and std to reuse another set's scale."""
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0) if mean is None else mean
    std = values.std(axis=0) if std is None else std
    return (values - mean) / np.where(std > 0, std, 1)


def percentiles(table):
    """Percentile (0-100] of each value within its column, for the radar card."""
    return table.rank(pct=True) * 100


def hog_features(counts):
    """HOG of each player's touches heatmap, L2 normalised.

    The map is resized to 64x96 first, so that every grid resolution works.
    """
    heat = gaussian_filter(counts[:, 0].astype(float), sigma=(0, 1, 1))
    peak = heat.max(axis=(1, 2), keepdims=True)
    heat = np.sqrt(heat / np.where(peak > 0, peak, 1))
    ny, nx = heat.shape[1:]
    out = [hog(zoom(h, (64 / ny, 96 / nx), order=1), orientations=9,
               pixels_per_cell=(8, 8), cells_per_block=(2, 2)) for h in heat]
    return l2_normalise(np.array(out))
