"""The match level: one item is one player in one match.

The apps use only load_matches(), page_view(), MatchStore.twins() and
detail_image(). build() writes the cache they read (see match_level.py).
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import grid_generator as gg

from . import config, render, similarity
from .features import count_grids, image_features
from .store import fold

# 10 touches gives just over 10,000 items; goalkeepers are needed to get there.
MIN_TOUCHES = 10
# Sigma 1 to 3 changed same-player retrieval by under 0.2 points, so the season value stays.
SIGMA_MATCH = config.SIGMA
# A single match is far more peaked than a season: about the 95th percentile of
# the per-map maximum of sqrt(cell share) over all items (0.249).
MATCH_VMAX = 0.25

THUMB_W, THUMB_H = 96, 64
SHEET_SIDE = 20  # 20 x 20 thumbnails per sprite sheet
COLUMNS = 10
NAME_H = 32
COLOURS = {**config.GROUP_COLOURS, "GK": "#b8c2cc"}
ARRANGEMENTS = {
    "original": "Original order (date, team, name)",
    "random": "Random order",
    "similarity": "Similarity to the selected item",
}


def cache_dir():
    return config.OUTPUT_DIR / "matches"


def item_table(events, appearances, position_minutes, min_touches=MIN_TOUCHES):
    """One row per appearance that passes the touch filter, in the original order."""
    keys = ["match_id", "player_id"]
    touches = events[events["type"].isin(config.TOUCH_TYPES)].groupby(keys).size().rename("touches")
    group = (position_minutes.sort_values("minutes", kind="stable")
             .drop_duplicates(keys, keep="last")[keys + ["group", "position"]])
    teams = appearances[["match_id", "team"]].drop_duplicates()
    opponent = teams.merge(teams, on="match_id", suffixes=("", "_opp"))
    opponent = opponent[opponent["team"] != opponent["team_opp"]].rename(columns={"team_opp": "opponent"})

    items = appearances.join(touches, on=keys).merge(group, on=keys, how="left")
    items = items.merge(opponent, on=["match_id", "team"], how="left")
    items["touches"] = items["touches"].fillna(0).astype(int)
    items = items[items["touches"] >= min_touches]
    items["name"] = items["nickname"].fillna(items["player_name"])
    items["date"] = items["match_date"].astype(str).str[:10]
    items["item_id"] = [f"{config.ITEM_PREFIX}-{m}-{p}" for m, p in zip(items["match_id"], items["player_id"])]
    columns = ["item_id", "match_id", "player_id", "name", "team", "opponent", "date",
               "minutes", "group", "position", "touches"]
    return items.sort_values(["date", "team", "name", "item_id"])[columns].reset_index(drop=True)


def item_counts(events, items):
    """Touch counts (n, 16, 24), one grid per row of `items`."""
    key = events["match_id"].astype("int64") * 10**8 + events["player_id"].astype("int64")
    ids = items["match_id"].astype("int64") * 10**8 + items["player_id"].astype("int64")
    return count_grids(events.assign(player_id=key), ids)[:, 0].astype(np.uint16)


def features_of(counts, sigma=SIGMA_MATCH):
    return image_features(counts[:, None], sigma=sigma, channels=(0,)).astype(np.float32)


def _line_mask():
    """Faint pitch lines, drawn once and laid over every thumbnail."""
    big = (THUMB_W * 4, THUMB_H * 4)
    mask = Image.new("L", big, 0)
    pen = ImageDraw.Draw(mask)
    sx, sy = (big[0] - 4) / config.PITCH_LENGTH, (big[1] - 4) / config.PITCH_WIDTH
    for line in render._pitch_lines(detail=False):
        pen.line([(2 + x * sx, 2 + y * sy) for x, y in line], fill=105, width=4)
    return mask.resize((THUMB_W, THUMB_H), Image.Resampling.LANCZOS)


def _save_sheets(counts, folder):
    mask, white = _line_mask(), Image.new("RGB", (THUMB_W, THUMB_H), "white")
    per_sheet = SHEET_SIDE**2
    for start in range(0, len(counts), per_sheet):
        sheet = Image.new("RGB", (SHEET_SIDE * THUMB_W, SHEET_SIDE * THUMB_H))
        for n, grid in enumerate(counts[start:start + per_sheet]):
            heat = Image.fromarray(render.heat_rgb(grid, (THUMB_W, THUMB_H), MATCH_VMAX))
            row, col = divmod(n, SHEET_SIDE)
            sheet.paste(Image.composite(white, heat, mask), (col * THUMB_W, row * THUMB_H))
        sheet.save(folder / f"sheet_{start // per_sheet:03d}.png", compress_level=3)


def build(folder=None, min_touches=MIN_TOUCHES):
    """Write the cache (items.csv, data.npz, sprite sheets); return the item table."""
    folder = folder or cache_dir()
    folder.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(config.EVENTS_PATH)
    events = events[events["type"].isin(config.TOUCH_TYPES)]
    items = item_table(events, pd.read_parquet(config.APPEARANCES_PATH),
                       pd.read_parquet(config.POSITION_MINUTES_PATH), min_touches)
    counts = item_counts(events, items)
    for old in folder.glob("sheet_*.png"):
        old.unlink()
    _save_sheets(counts, folder)
    np.savez(folder / "data.npz", item_ids=items["item_id"].to_numpy(str), counts=counts,
             features=features_of(counts))
    items.to_csv(folder / "items.csv", index=False)
    return items


@dataclass
class MatchStore:
    items: pd.DataFrame   # one row per item, row number = item index
    counts: np.ndarray    # (n, 16, 24) raw touch counts
    features: np.ndarray  # (n, 384) float32 unit vectors
    sheets: list          # decoded sprite sheets

    def thumb(self, idx):
        sheet, n = divmod(int(idx), SHEET_SIDE**2)
        row, col = divmod(n, SHEET_SIDE)
        left, top = col * THUMB_W, row * THUMB_H
        return self.sheets[sheet].crop((left, top, left + THUMB_W, top + THUMB_H))

    def similarity_to(self, idx):
        """Cosine of every item with item idx (one row, never the full matrix)."""
        return self.features @ self.features[idx]

    def twins(self, item_idx, k=8):
        """The k most similar player-matches, the item itself left out."""
        row = self.similarity_to(item_idx)
        best = similarity.top_k(row, k, exclude=item_idx)
        columns = ["name", "team", "opponent", "date", "group", "minutes", "touches"]
        out = self.items.iloc[best][columns].reset_index(drop=True)
        out.insert(0, "idx", best)
        out["score"] = row[best].astype(float)
        return out


def load_matches(folder=None):
    """The cached match level, or None if it has not been built."""
    folder = folder or cache_dir()
    if not all((folder / f).is_file() for f in ("items.csv", "data.npz")):
        return None
    items = pd.read_csv(folder / "items.csv")
    data = np.load(folder / "data.npz")
    n_sheets = math.ceil(len(items) / SHEET_SIDE**2)
    paths = [folder / f"sheet_{n:03d}.png" for n in range(n_sheets)]
    if list(data["item_ids"]) != list(items["item_id"]) or not all(p.is_file() for p in paths):
        return None  # half-written or stale cache
    # decoded up front so that a random page is as fast as the first one
    sheets = [Image.open(p).convert("RGB") for p in paths]
    return MatchStore(items, data["counts"], data["features"], sheets)


def _as_set(value):
    return {value} if isinstance(value, str) else set(value or ())


def select(ms, player=None, team=None, group=None):
    """Item indices passing the filters. `player` is a player_id or (part of) a name."""
    keep = np.ones(len(ms.items), bool)
    if isinstance(player, str) and player.strip():
        names, query = ms.items["name"].map(fold), fold(player)
        exact = (names == query).to_numpy()
        keep &= exact if exact.any() else names.str.contains(query, regex=False).to_numpy()
    elif isinstance(player, (int, np.integer)):
        keep &= (ms.items["player_id"] == player).to_numpy()
    if _as_set(team):
        keep &= ms.items["team"].isin(_as_set(team)).to_numpy()
    if _as_set(group):
        keep &= ms.items["group"].isin(_as_set(group)).to_numpy()
    return np.flatnonzero(keep)


def _match_line(item, width):
    """Date and opponent, cut with an ellipsis (short_name would abbreviate the date)."""
    text = f"{item['date'][8:10]}/{item['date'][5:7]} v {item['opponent']}"
    if gg.font(10).getlength(text) <= width:
        return text
    while gg.font(10).getlength(text + "…") > width:
        text = text[:-1]
    return text + "…"


def _draw_page(ms, layout, selected):
    """Same geometry as grid_generator.build_grid, so GridMap handles the clicks."""
    border, gap, margin, legend = gg.BORDER, gg.GAP, gg.MARGIN, gg.LEGEND
    rows, cols = layout.shape
    tile_w, tile_h = THUMB_W + 2 * border, THUMB_H + 2 * border + NAME_H
    width = max(2 * margin + cols * (tile_w + gap) - gap, 960)
    height = legend + max(rows * (tile_h + gap) - gap, 0) + margin
    image = Image.new("RGB", (width, height), config.THEME["background"])
    pen = ImageDraw.Draw(image)
    x = margin
    for group, colour in COLOURS.items():
        label = f"{group}  {gg.GROUP_NAMES.get(group, 'Goalkeeper')}"
        pen.rectangle((x, 12, x + 14, 26), fill=colour)
        pen.text((x + 20, 19), label, fill=config.THEME["text"], font=gg.font(14), anchor="lm")
        x += 20 + gg.font(14).getlength(label) + 24
    grid = gg.GridMap(layout, tile_w, tile_h, image.size)
    for row, col in np.argwhere(layout >= 0):
        idx = int(layout[row, col])
        item = ms.items.iloc[idx]
        left, top = margin + int(col) * (tile_w + gap), legend + int(row) * (tile_h + gap)
        pen.rectangle((left, top, left + tile_w - 1, top + tile_h - 1), fill=config.THEME["panel"])
        pen.rectangle((left, top, left + tile_w - 1, top + THUMB_H + 2 * border - 1), fill=COLOURS[item["group"]])
        image.paste(ms.thumb(idx), (left + border, top + border))
        centre, text_top = left + tile_w / 2, top + THUMB_H + 2 * border
        pen.text((centre, text_top + 9), gg.short_name(item["name"], tile_w - 2),
                 fill=config.THEME["text"], font=gg.font(12), anchor="mm")
        pen.text((centre, text_top + 23), _match_line(item, tile_w - 2),
                 fill=config.THEME["muted"], font=gg.font(10), anchor="mm")
        if idx == selected:
            pen.rectangle((left - 4, top - 4, left + tile_w + 3, top + tile_h + 3),
                          outline=config.THEME["accent"], width=4)
    return image, grid


def page_view(ms, arrangement="original", page=0, per_page=200, player=None, team=None,
              group=None, selected=None, seed=0):
    """(image, GridMap, page_count, total) for one page; `page` counts from 0.

    GridMap.index_at returns an item index of ms. "similarity" ranks by likeness
    to `selected` and runs in a zigzag, like the season grid.
    """
    items = select(ms, player, team, group)
    if arrangement == "random":
        items = np.random.default_rng(seed).permutation(items)
    elif arrangement == "similarity":
        if selected is None:
            raise ValueError("The similarity arrangement needs a selected item.")
        score = ms.similarity_to(selected)[items]
        score[items == selected] = np.inf  # first, even if another map is identical
        items = items[np.argsort(-score, kind="stable")]
    elif arrangement != "original":
        raise ValueError(f"Unknown arrangement: {arrangement!r}")

    total = len(items)
    page_count = max(1, math.ceil(total / per_page))
    page = min(max(int(page), 0), page_count - 1)
    shown = items[page * per_page:(page + 1) * per_page]
    cols = min(COLUMNS, per_page)
    flat = np.full(math.ceil(len(shown) / cols) * cols, -1)
    flat[:len(shown)] = shown
    layout = flat.reshape(-1, cols)
    if arrangement == "similarity":
        layout[1::2] = layout[1::2, ::-1].copy()
    image, grid = _draw_page(ms, layout, selected)
    return image, grid, page_count, total


def detail_image(ms, idx):
    """Large view of one player-match."""
    item = ms.items.iloc[idx]
    fig = render._figure(1000, 800)
    fig.text(0.02, 1 - 38 / 800, item["name"], color=config.THEME["text"], fontsize=22,
             fontweight="bold", va="center")
    subtitle = (f"{item['team']} v {item['opponent']}, {item['date']}  |  {item['position']}  |  "
                f"{item['minutes']:.0f} minutes")
    fig.text(0.02, 1 - 74 / 800, subtitle, color=config.THEME["muted"], fontsize=13, va="center")
    render._draw_pitch(fig, (20, 130, 960, 640), ms.counts[idx], MATCH_VMAX,
                       f"Touches in this match  ({int(item['touches'])}), attacking left to right", "No touches")
    return render._to_image(fig)
