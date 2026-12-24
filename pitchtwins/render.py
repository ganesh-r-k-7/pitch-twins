"""Pictures of players: heatmaps, pitch lines, radar cards and the plot theme.

Matplotlib is used through Figure + Agg only (no pyplot state), because Gradio
calls these functions from several threads.
Pitch coordinates are StatsBomb's: 120 x 80, attack left to right, y = 0 is the
attacker's left and is drawn at the TOP.
"""
import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from . import config

# One fixed colour-scale maximum per channel (touches, passes, shots), in units
# of sqrt(share of the player's actions in one cell after blurring). Each is
# roughly the 95th percentile of the per-player maximum over the 320 players
# (0.150, 0.160, 0.336), so only the most concentrated 5% saturate. Never scaled
# per player. shortcut: valid for the 24x16 grid only, re-derive for other grids.
VMAX = (0.15, 0.16, 0.33)

_CMAP = matplotlib.colormaps[config.HEATMAP_CMAP]

# Radar spokes in clockwise order: attacking, then progression, then defending.
RADAR_LABELS = {
    "np_shots": "Shots\n(no pens)",
    "np_xg": "Expected goals\n(no pens)",
    "key_passes": "Key passes",
    "crosses": "Crosses",
    "dribbles": "Dribbles",
    "progressive_carries": "Progressive\ncarries",
    "progressive_passes": "Progressive\npasses",
    "passes": "Passes",
    "pass_completion": "Pass\ncompletion",
    "pressures": "Pressures",
    "interceptions": "Interceptions",
    "clearances": "Clearances",
}


def _pitch_lines(detail=True):
    """The pitch markings as polylines, shared by the PIL and matplotlib drawings."""
    def box(x0, x1, y0, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]

    angle = np.linspace(0, 2 * np.pi, 73)
    lines = [box(0, 120, 0, 80), [(60, 0), (60, 80)],
             list(zip(60 + 10 * np.cos(angle), 40 + 10 * np.sin(angle))),
             box(0, 18, 18, 62), box(102, 120, 18, 62)]
    if detail:
        arc = np.linspace(-0.927, 0.927, 25)  # the part of the "D" outside the box
        lines += [box(0, 6, 30, 50), box(114, 120, 30, 50),
                  list(zip(12 + 10 * np.cos(arc), 40 + 10 * np.sin(arc))),
                  list(zip(108 - 10 * np.cos(arc), 40 + 10 * np.sin(arc)))]
    return lines


def heat_rgb(count_grid_2d, size, vmax=VMAX[0]):
    """Colour one count grid as an RGB array of `size` = (width, height).

    Every picture in the project goes through here, so colours are comparable:
    blur, turn into a share, square root, divide by a fixed maximum. The single
    values are upsampled before colouring, so no colours outside the map appear.
    """
    grid = gaussian_filter(np.asarray(count_grid_2d, dtype=float), config.SIGMA)
    total = grid.sum()
    value = np.sqrt(grid / total) / vmax if total > 0 else np.zeros_like(grid)
    smooth = Image.fromarray(value.astype(np.float32)).resize(size, Image.Resampling.BICUBIC)
    return _CMAP(np.clip(np.asarray(smooth), 0, 1), bytes=True)[..., :3]


def thumbnail(count_grid, size=(96, 64)):
    """Small tile: the heatmap with faint pitch lines. Takes (ny, nx) or (3, ny, nx)."""
    grid = np.asarray(count_grid)
    if grid.ndim == 3:
        grid = grid[0]
    # draw large and shrink, which anti-aliases the thin lines
    big = (size[0] * 4, size[1] * 4)
    lines = Image.new("L", big, 0)
    pen = ImageDraw.Draw(lines)
    sx, sy = (big[0] - 4) / config.PITCH_LENGTH, (big[1] - 4) / config.PITCH_WIDTH
    for line in _pitch_lines(detail=False):
        pen.line([(2 + x * sx, 2 + y * sy) for x, y in line], fill=105, width=4)
    heat = Image.fromarray(heat_rgb(grid, size))
    white = Image.new("RGB", size, "white")
    return Image.composite(white, heat, lines.resize(size, Image.Resampling.LANCZOS))


def save_thumbnails(meta, counts):
    """Write one touches thumbnail per player; row i of counts is row i of meta."""
    folder = config.OUTPUT_DIR / "thumbs"
    folder.mkdir(parents=True, exist_ok=True)
    for item_id, grid in zip(meta["item_id"], counts, strict=True):
        thumbnail(grid[0]).save(folder / f"{item_id}.png")


def _figure(width, height):
    """A dark figure measured in pixels, with its own Agg canvas."""
    fig = Figure(figsize=(width / 100, height / 100), dpi=100,
                 facecolor=config.THEME["background"])
    FigureCanvasAgg(fig)
    return fig


def _to_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def _draw_pitch(fig, box, grid, vmax, label, empty_text):
    """One heatmap with lines; box = (left, top, width, height) in pixels."""
    left, top, width, height = box
    fig_w, fig_h = fig.get_size_inches() * fig.dpi
    ax = fig.add_axes((left / fig_w, 1 - (top + height) / fig_h, width / fig_w, height / fig_h))
    ax.imshow(heat_rgb(grid, (width, height), vmax), extent=(0, 120, 80, 0),
              origin="upper", aspect="auto", interpolation="antialiased")
    for line in _pitch_lines():
        ax.plot(*zip(*line), color="white", alpha=0.4, linewidth=1.2)
    ax.set_xlim(-0.4, 120.4)
    ax.set_ylim(80.4, -0.4)
    ax.axis("off")
    ax.set_title(label, color=config.THEME["text"], fontsize=13, loc="left", pad=6)
    if np.sum(grid) == 0:
        ax.text(60, 40, empty_text, color=config.THEME["text"], fontsize=13,
                ha="center", va="center", bbox={"facecolor": config.THEME["panel"], "linewidth": 0})


def heatmap_figure(counts_3ch, title, subtitle=""):
    """Large view: all touches, then pass origins and shot origins underneath."""
    text, muted = config.THEME["text"], config.THEME["muted"]
    fig = _figure(1000, 1180)
    fig.text(0.02, 1 - 38 / 1180, title, color=text, fontsize=22, fontweight="bold", va="center")
    fig.text(0.02, 1 - 74 / 1180, subtitle, color=muted, fontsize=13, va="center")
    touches, passes, shots = counts_3ch
    _draw_pitch(fig, (20, 130, 960, 640), touches, VMAX[0],
                f"Touches  ({int(np.sum(touches)):,})", "No touches")

    # attack direction, between the big pitch and the small maps
    fig.text(0.5, 1 - 800 / 1180, "Direction of attack", color=muted, fontsize=12,
             ha="right", va="center")
    fig.add_artist(matplotlib.patches.FancyArrowPatch(
        (0.515, 1 - 800 / 1180), (0.66, 1 - 800 / 1180), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=18, color=muted, linewidth=1.8))

    _draw_pitch(fig, (20, 850, 470, 313), passes, VMAX[1],
                f"Pass origins  ({int(np.sum(passes)):,})", "No passes")
    _draw_pitch(fig, (510, 850, 470, 313), shots, VMAX[2],
                f"Shot origins, no penalties  ({int(np.sum(shots)):,})", "No shots")
    return _to_image(fig)


def radar_card(percentiles_row, name, colour):
    """Radar of percentiles (0-100, within the main player set) for one player."""
    text, muted = config.THEME["text"], config.THEME["muted"]
    keys = list(RADAR_LABELS)
    values = np.nan_to_num(percentiles_row[keys].to_numpy(dtype=float)).clip(0, 100)
    angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)

    fig = _figure(700, 700)
    ax = fig.add_axes((0.2, 0.14, 0.6, 0.6), projection="polar")
    ax.set_facecolor(config.THEME["panel"])
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100], labels=[])
    ax.set_xticks(angles, labels=[f"{RADAR_LABELS[k]}\n{v:.0f}" for k, v in zip(keys, values)])
    ax.tick_params(axis="x", colors=text, labelsize=11.5, pad=24)
    ax.grid(color=config.THEME["line"], linewidth=0.9)
    ax.spines["polar"].set_color(config.THEME["line"])

    closed = np.append(angles, angles[0]), np.append(values, values[0])
    ax.fill(*closed, color=colour, alpha=0.35)
    ax.plot(*closed, color=colour, linewidth=2.5)
    ax.scatter(angles, values, color=colour, s=30, zorder=3)
    for ring in (25, 50, 75):
        ax.text(np.pi / len(keys), ring, str(ring), color=muted, fontsize=9,
                ha="center", va="center")

    fig.text(0.5, 0.955, name, color=text, fontsize=20, fontweight="bold", ha="center")
    fig.text(0.5, 0.92, f"Percentile among outfield players with {config.MIN_MINUTES:.0f}+ minutes", color=muted,
             fontsize=11, ha="center")
    return _to_image(fig)


def apply_theme():
    """Dark theme for the experiment figures (changes global matplotlib settings).

    Call once at the start of a script. The render functions above do not use it.
    """
    theme = config.THEME
    matplotlib.rcParams.update({
        "figure.facecolor": theme["background"],
        "savefig.facecolor": theme["background"],
        "axes.facecolor": theme["panel"],
        "axes.edgecolor": theme["line"],
        "axes.labelcolor": theme["text"],
        "axes.titlecolor": theme["text"],
        "text.color": theme["text"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "grid.color": theme["line"],
        "grid.alpha": 0.4,
        "legend.facecolor": theme["panel"],
        "legend.edgecolor": theme["line"],
        "image.cmap": config.HEATMAP_CMAP,
        "axes.prop_cycle": matplotlib.cycler(color=list(config.GROUP_COLOURS.values())),
        "font.size": 11,
        "savefig.dpi": 150,
    })
