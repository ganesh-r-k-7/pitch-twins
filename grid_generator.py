"""Draw a layout as one image, and map a click on it back to a player.

    python grid_generator.py        writes the four arrangements to outputs/grids/
"""
import sys
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from pitchtwins import arrange, config, render
from pitchtwins.store import load_store

BORDER, GAP, MARGIN, LEGEND = 3, 6, 12, 38
CREDIT = "Data: StatsBomb Open Data, La Liga 2015/16"
GROUP_NAMES = {"CB": "Centre back", "FB": "Full back", "DM": "Defensive mid",
               "CM": "Centre mid", "W": "Winger", "ST": "Striker"}
_PARTICLES = {"da", "de", "del", "di", "la", "san", "van", "von"}
# second half of a two-part first name, as in "Miguel Ángel Guerrero"
_SECOND_NAMES = {"Ángel", "Antonio", "José", "Luis", "Manuel"}


@lru_cache
def font(size, bold=False):
    """DejaVu ships with matplotlib and has the accented letters PIL's default lacks."""
    face = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(face), size)


def short_name(name, width, size=12):
    """The longest readable form of a name that fits in `width` pixels."""
    words = name.split()
    forms = [name]
    if len(words) > 1:
        surname = words[1:3] if words[1].lower() in _PARTICLES else words[1:2]
        if words[1] in _SECOND_NAMES:
            surname = words[-1:]
        forms += [f"{words[0][0]}. {' '.join(words[1:])}", f"{words[0][0]}. {' '.join(surname)}",
                  " ".join(surname)]
    for form in forms:
        if font(size).getlength(form) <= width:
            return form
    text = forms[-1]
    while text and font(size).getlength(text + "…") > width:
        text = text[:-1]
    return text + "…"


@dataclass(frozen=True)
class GridMap:
    """Geometry of a grid image."""
    layout: np.ndarray
    tile_width: int     # one tile including border and name
    tile_height: int
    size: tuple         # (width, height) of the whole image

    def box(self, idx):
        """(left, top, right, bottom) of a player's tile, right and bottom exclusive."""
        row, col = np.argwhere(self.layout == idx)[0]
        left = MARGIN + int(col) * (self.tile_width + GAP)
        top = LEGEND + int(row) * (self.tile_height + GAP)
        return left, top, left + self.tile_width, top + self.tile_height

    def index_at(self, px, py, shown_width=None, shown_height=None):
        """Item index under a click, or None.

        Pass shown_width / shown_height if (px, py) are in the coordinates of a
        resized display; with only one of them the aspect ratio is assumed kept.
        """
        if shown_width or shown_height:
            sx = self.size[0] / shown_width if shown_width else None
            sy = self.size[1] / shown_height if shown_height else sx
            px, py = px * (sx or sy), py * sy
        col, in_x = divmod(px - MARGIN, self.tile_width + GAP)
        row, in_y = divmod(py - LEGEND, self.tile_height + GAP)
        rows, cols = self.layout.shape
        if not (0 <= row < rows and 0 <= col < cols) or in_x >= self.tile_width or in_y >= self.tile_height:
            return None
        idx = int(self.layout[int(row), int(col)])
        return idx if idx >= 0 else None


@lru_cache(maxsize=4096)
def _cached_thumb(path, width, height):
    image = Image.open(path).convert("RGB")
    return image if image.size == (width, height) else image.resize((width, height), Image.Resampling.LANCZOS)


def _thumb(store, idx, width, height):
    path = config.OUTPUT_DIR / "thumbs" / f"{store.meta['item_id'].iat[idx]}.png"
    if path.is_file():
        return _cached_thumb(path, width, height)
    return render.thumbnail(store.counts[idx], (width, height))


def _legend(pen):
    x = MARGIN
    for group, colour in config.GROUP_COLOURS.items():
        pen.rectangle((x, 12, x + 14, 26), fill=colour)
        label = f"{group}  {GROUP_NAMES[group]}"
        pen.text((x + 20, 19), label, fill=config.THEME["text"], font=font(14), anchor="lm")
        x += 20 + font(14).getlength(label) + 24


def build_grid(store, layout, selected=None, highlights=(), thumb_width=96, show_names=True):
    """Draw the layout; return (image, GridMap).

    selected    item index, gets a thick white frame
    highlights  item indices in rank order (the twins): numbered 1, 2, ...;
                when there are any, all other tiles are dimmed
    """
    layout = np.asarray(layout)
    rows, cols = layout.shape
    thumb_h = round(thumb_width * 2 / 3)
    name_h = 18 if show_names else 0
    tile_w, tile_h = thumb_width + 2 * BORDER, thumb_h + 2 * BORDER + name_h
    # never narrower than the legend, so a filtered grid still explains its colours
    width = max(2 * MARGIN + cols * (tile_w + GAP) - GAP, 860)
    height = LEGEND + max(rows * (tile_h + GAP) - GAP, 0) + MARGIN
    image = Image.new("RGB", (width, height), config.THEME["background"])
    pen = ImageDraw.Draw(image)
    _legend(pen)
    grid = GridMap(layout.copy(), tile_w, tile_h, image.size)

    ranks = {int(i): n for n, i in enumerate(highlights, 1)}
    for idx in layout[layout >= 0].tolist():
        left, top, right, bottom = grid.box(idx)
        lit = not ranks or idx in ranks or idx == selected
        pen.rectangle((left, top, right - 1, bottom - 1), fill=config.THEME["panel"])
        pen.rectangle((left, top, right - 1, top + thumb_h + 2 * BORDER - 1),
                      fill=config.GROUP_COLOURS[store.meta["group"].iat[idx]])
        image.paste(_thumb(store, idx, thumb_width, thumb_h), (left + BORDER, top + BORDER))
        if show_names:
            pen.text(((left + right) / 2, bottom - name_h / 2),
                     short_name(store.meta["name"].iat[idx], tile_w - 2),
                     fill=config.THEME["text"], font=font(12), anchor="mm")
        if not lit:
            tile = image.crop((left, top, right, bottom))
            image.paste(Image.blend(Image.new("RGB", tile.size, config.THEME["background"]), tile, 0.6),
                        (left, top))
        if idx == selected:
            pen.rectangle((left - 4, top - 4, right + 3, bottom + 3), outline=config.THEME["accent"], width=4)
        elif idx in ranks:
            pen.rectangle((left - 2, top - 2, right + 1, bottom + 1), outline=config.THEME["accent"], width=2)
            pen.ellipse((left, top, left + 23, top + 23), fill=config.THEME["accent"])
            pen.text((left + 12, top + 12), str(ranks[idx]), fill=config.THEME["background"],
                     font=font(13, bold=True), anchor="mm")
    return image, grid


def add_footer(image, note=""):
    """A copy of the image with the StatsBomb logo and credit underneath, for saved files."""
    out = Image.new("RGB", (image.width, image.height + 56), config.THEME["background"])
    out.paste(image, (0, 0))
    logo = Image.open(config.ROOT / "assets" / "logo.png").convert("RGBA")
    logo = logo.resize((round(logo.width * 36 / logo.height), 36), Image.Resampling.LANCZOS)
    out.paste(logo, (out.width - logo.width - MARGIN, image.height + 10), logo)
    pen = ImageDraw.Draw(out)
    for line, y in ((CREDIT, 18 if note else 28), (note, 40)):
        pen.text((MARGIN, image.height + y), line, fill=config.THEME["muted"], font=font(14), anchor="lm")
    return out


def main():
    try:
        store = load_store()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
    folder = config.OUTPUT_DIR / "grids"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        query = store.find("Lionel Messi")
    except ValueError:  # a partial data set
        query = 0
    for kind, label in config.ARRANGEMENTS.items():
        layout = arrange.layout(store, kind, selected=query)
        image, _ = build_grid(store, layout, selected=query if kind == "similarity" else None)
        note = label
        if kind == "similarity":
            note += f" to {store.meta['name'].iat[query]} (heatmap image)"
        add_footer(image, note).save(folder / f"{kind}.png")
        print(f"{folder / (kind + '.png')}  adjacent similarity "
              f"{arrange.adjacency_score(layout, store.sim('image')):.3f}")


if __name__ == "__main__":
    main()
