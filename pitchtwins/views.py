"""What both apps show, computed once here so that Gradio and Streamlit cannot disagree."""
import json

import grid_generator

from . import arrange, config

KEY_STATS = {
    "touches": "Touches (on-ball events)", "passes": "Passes", "pass_completion": "Pass completion",
    "progressive_passes": "Progressive passes", "progressive_carries": "Progressive carries",
    "key_passes": "Key passes", "np_shots": "Shots (no penalties)", "np_xg": "xG (no penalties)",
    "dribbles": "Dribbles", "pressures": "Pressures", "interceptions": "Interceptions",
    "clearances": "Clearances",
}


def filter_items(store, teams=(), groups=()):
    """Item indices of the chosen teams and position groups; empty means all."""
    keep = store.meta["group"].notna()
    if teams:  # `teams` lists every club of a player who moved
        keep &= store.meta["teams"].apply(lambda t: bool(set(t.split("; ")) & set(teams)))
    if groups:
        keep &= store.meta["group"].isin(groups)
    return list(store.meta.index[keep])


def grid_view(store, kind, method, selected, k=8, w=0.5, seed=0, teams=(), groups=(), highlight=True):
    """(image, GridMap, twins table). Twins outside the filter stay in the table but not in the grid."""
    subset = filter_items(store, teams, groups)
    twins = store.twins(selected, method, k, w)
    cells = arrange.layout(store, kind, method, selected, seed, w, subset)
    shown = set(subset)
    # pass every twin, so that the badges keep the ranks of the table under a filter
    marks = list(twins["idx"]) if highlight and shown & set(twins["idx"]) else []
    image, grid_map = grid_generator.build_grid(
        store, cells, selected if selected in shown else None, marks)
    return image, grid_map, twins


def key_stats(store, idx):
    """Rows of (statistic, value per 90, percentile within the main set)."""
    rows = []
    for column, label in KEY_STATS.items():
        value = store.stats[column].iat[idx]
        text = f"{value:.0%}" if column == "pass_completion" else f"{value:.2f}"
        rows.append((label, text, round(float(store.stats_pct[column].iat[idx]))))
    return rows


def compare(store, idx, k=8):
    """Image twins, statistic twins, and the set of item indices found by both."""
    image, stats = store.twins(idx, "image", k), store.twins(idx, "stats", k)
    return image, stats, set(image["idx"]) & set(stats["idx"])


def findings():
    """(figure path, title, caption) for every experiment figure that exists."""
    assets = config.ROOT / "assets"
    items = []
    if (assets / "figures" / "captions.json").is_file():
        items += json.loads((assets / "figures" / "captions.json").read_text(encoding="utf-8"))
    if (assets / "results_matches.json").is_file():
        items += json.loads((assets / "results_matches.json").read_text(encoding="utf-8"))["captions"]
    paths = [assets / "figures" / i["figure"] for i in items]
    return [(str(p), i["title"], i["caption"]) for p, i in zip(paths, items) if p.is_file()]
