"""Paths, constants and theme shared by the whole project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Read once at import; tests point this at a synthetic fixture.
HOME = Path(os.environ.get("PITCHTWINS_HOME") or ROOT).resolve()
DATA_DIR = HOME / "data"
OUTPUT_DIR = HOME / "outputs"
METADATA_PATH = HOME / "metadata.csv"
EVENTS_PATH = OUTPUT_DIR / "events.parquet"
APPEARANCES_PATH = OUTPUT_DIR / "appearances.parquet"
POSITION_MINUTES_PATH = OUTPUT_DIR / "position_minutes.parquet"

# La Liga 2015/16
COMPETITION_ID = 11
SEASON_ID = 27
EXPECTED_MATCHES = 380
ITEM_PREFIX = "LL1516"
BASE_URL = "https://raw.githubusercontent.com/hudl/open-data/master"
MATCHES_URL = f"{BASE_URL}/data/matches/{COMPETITION_ID}/{SEASON_ID}.json"
EVENTS_URL = BASE_URL + "/data/events/{match_id}.json"
LINEUPS_URL = BASE_URL + "/data/lineups/{match_id}.json"
LICENSE_URL = f"{BASE_URL}/LICENSE.pdf"

# The environment variable lets the small test fixture use a lower threshold.
MIN_MINUTES = float(os.environ.get("PITCHTWINS_MIN_MINUTES") or 900)

PITCH_LENGTH, PITCH_WIDTH = 120.0, 80.0
GRID_NX, GRID_NY = 24, 16
SIGMA = 1.0

TOUCH_TYPES = (
    "Pass", "Carry", "Shot", "Dribble", "Ball Receipt*", "Ball Recovery",
    "Interception", "Clearance", "Block", "Miscontrol", "Duel",
)
EVENT_TYPES = TOUCH_TYPES + ("Pressure",)

GROUPS = ("CB", "FB", "DM", "CM", "W", "ST")  # outfield only


def position_group(position):
    """Map a StatsBomb position name to a group.

    The order matters: "Wing Back" must be caught before "Wing", and
    "Defensive Midfield" before the other midfield names.
    Unknown names raise, so that nothing is grouped silently.
    """
    if position == "Goalkeeper":
        return "GK"
    if "Center Back" in position:
        return "CB"
    if position.endswith("Back"):  # includes wing backs
        return "FB"
    if "Defensive Midfield" in position:
        return "DM"
    if "Midfield" in position and ("Center Midfield" in position or position.startswith("Center")):
        return "CM"
    if "Wing" in position or "Midfield" in position:  # wide and left/right attacking midfield
        return "W"
    if "Forward" in position or "Striker" in position:
        return "ST"
    raise ValueError(f"Unknown position: {position!r}")


# Dark pitch theme
THEME = {
    "background": "#0e1217",
    "panel": "#171e26",
    "text": "#eef2f6",
    "muted": "#9aa7b4",
    "line": "#5c6b7a",
    "accent": "#ffffff",
}
# Okabe-Ito colours, light enough to read on the dark background
GROUP_COLOURS = {
    "CB": "#56B4E9",
    "FB": "#009E73",
    "DM": "#F0E442",
    "CM": "#E69F00",
    "W": "#CC79A7",
    "ST": "#D55E00",
}
HEATMAP_CMAP = "magma"  # perceptually uniform

METHODS = {
    "image": "Heatmap image (3 channels)",
    "touches": "Heatmap image (touches only)",
    "stats": "Per-90 statistics",
    "hybrid": "Hybrid (image + statistics)",
    "hog": "HOG of the heatmap",
}
ARRANGEMENTS = {
    "original": "Original order (team, name)",
    "random": "Random order",
    "similarity": "Similarity ranking",
    "map": "Similarity map (from heatmap image features)",
}
