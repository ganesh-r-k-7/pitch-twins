"""Pitch Twins on the command line.

    python main.py list --team Barcelona
    python main.py similar --player "Lionel Messi" --method image --k 8 --save twins.png
    python main.py grid --arrangement map --save map.png
    python main.py evaluate
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

import grid_generator as gg
from pitchtwins import arrange, config, render
from pitchtwins.store import RUN_FIRST, fold, load_store

SCORE_NAMES = {"image": "cosine", "touches": "cosine", "hog": "cosine",
               "stats": "distance", "hybrid": "z score"}


def save(image, path):
    path = Path(path)
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise ValueError(f"--save needs a .png or .jpg file name, not {str(path)!r}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    print(f"Saved {path}")


def describe(store, idx):
    row = store.meta.iloc[idx]
    return f"{row['team']} · {row['position']} · {row['minutes']:,.0f} minutes"


def similar_panel(store, idx, twins, method, w=0.5):
    """The query's large heatmap on the left, the twins as labelled tiles on the right."""
    query = render.heatmap_figure(store.counts[idx], store.meta["name"].iat[idx], describe(store, idx))
    cols = 2 if len(twins) <= 8 else 4
    rows = -(-len(twins) // cols)
    cell_w, cell_h = 264, 218
    height = max(708, 56 + rows * cell_h)  # make the query as tall as the twins, if it can
    height = min(height, 944)
    query = query.resize((round(height * query.width / query.height), height), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", (query.width + cols * cell_w + 16, max(query.height, 56 + rows * cell_h)),
                      config.THEME["background"])
    panel.paste(query, (0, 0))
    pen = ImageDraw.Draw(panel)
    pen.text((query.width + 12, 26), f"Twins by {config.METHODS[method].lower()}",
             fill=config.THEME["text"], font=gg.font(18, bold=True), anchor="lm")
    for rank, twin in enumerate(twins.itertuples(), 1):
        x = query.width + 12 + (rank - 1) % cols * cell_w
        y = 56 + (rank - 1) // cols * cell_h
        pen.rectangle((x, y, x + 247, y + 167), fill=config.GROUP_COLOURS[twin.group])
        panel.paste(render.thumbnail(store.counts[twin.idx], (240, 160)), (x + 4, y + 4))
        pen.text((x, y + 182), f"{rank}. {gg.short_name(twin.name, 220, 14)}",
                 fill=config.THEME["text"], font=gg.font(14, bold=True), anchor="lm")
        detail = f"{twin.group} · {gg.short_name(twin.team, 110)} · {SCORE_NAMES[method]} {twin.score:.2f}"
        pen.text((x, y + 201), detail, fill=config.THEME["muted"], font=gg.font(12), anchor="lm")
    note = f"Hybrid: image weight {w:g}, statistics {1 - w:g}" if method == "hybrid" else ""
    return gg.add_footer(panel, note)


def cmd_similar(args):
    store = load_store()
    idx = store.find(args.player)
    twins = store.twins(idx, args.method, args.k, args.weight)
    if args.method == "stats":
        twins["score"] = -twins["score"]
    print(f"{store.meta['name'].iat[idx]}: {describe(store, idx)}")
    print(f"Method: {config.METHODS[args.method]}"
          + (f", image weight {args.weight:g}" if args.method == "hybrid" else ""))
    print(f"\n{'#':>3}  {'player':30} {'team':24} {'pos':4} {SCORE_NAMES[args.method]:>9}")
    for rank, t in enumerate(twins.itertuples(), 1):
        print(f"{rank:>3}  {t.name:30} {t.team:24} {t.group:4} {t.score:9.3f}")
    if args.save:
        save(similar_panel(store, idx, twins, args.method, args.weight), args.save)


def cmd_grid(args):
    store = load_store()
    idx = None if args.player is None else store.find(args.player)
    if args.arrangement == "similarity" and idx is None:
        raise ValueError("The similarity arrangement needs --player.")
    layout = arrange.layout(store, args.arrangement, args.method, idx, args.seed, args.weight)
    twins = [] if idx is None else list(store.twins(idx, args.method, args.k, args.weight)["idx"])
    image, _ = gg.build_grid(store, layout, selected=idx, highlights=twins)
    note = config.ARRANGEMENTS[args.arrangement]
    if idx is not None:
        note += f". Twins of {store.meta['name'].iat[idx]} by {config.METHODS[args.method].lower()}"
    score = arrange.adjacency_score(layout, store.sim(args.method, args.weight))
    print(f"Mean similarity of adjacent tiles ({args.method}): {score:.3f}")
    save(gg.add_footer(image, note), args.save or config.OUTPUT_DIR / "grids" / f"{args.arrangement}.png")


def cmd_evaluate(args):
    path = config.OUTPUT_DIR / "results" / "evaluation.json"
    if not path.is_file():
        raise FileNotFoundError(f"No evaluation at {path}\n{RUN_FIRST}")
    result = json.loads(path.read_text())
    print(f"{result['players']} players\n\n{'method':14}{'pos@10':>8}{'top1':>8}{'top10':>8}")
    for name, row in {**result["methods"], "chance": result["chance"]}.items():
        print(f"{name:14}" + "".join(f"{100 * row[c]:7.1f}%" for c in
                                     ("position_agreement", "top1", "top10")))
    overlap = result["overlap_at_10_image_vs_stats"]
    print(f"\nNeighbour overlap@10, image vs statistics: {100 * overlap['mean']:.1f}% "
          f"({overlap['players_with_none']} players share none)")


def cmd_list(args):
    meta = load_store().meta
    keep = meta["name"].notna()  # start with everybody
    if args.team:
        keep &= meta["teams"].map(fold).str.contains(fold(args.team), regex=False)
    if args.position:
        keep &= meta["group"] == args.position
    if not keep.any():
        teams = sorted(set(meta["team"]))
        raise ValueError(f"No players match. Teams: {', '.join(teams)}")
    for row in meta[keep].itertuples():
        print(f"{row.name:30} {row.team:24} {row.group:4} {row.minutes:6.0f} min  {row.item_id}")
    print(f"{keep.sum()} players")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def weight(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Find footballers with similar heatmaps or statistics.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add_search_options(sub):
        sub.add_argument("--method", choices=list(config.METHODS), default="image")
        sub.add_argument("--k", type=positive, default=8, help="number of twins")
        sub.add_argument("--weight", type=weight, default=0.5, help="image weight of the hybrid, 0 to 1")
        sub.add_argument("--save", help="image file to write")

    sub = commands.add_parser("similar", help="the most similar players")
    sub.add_argument("--player", required=True, help="name, part of a name or item id")
    add_search_options(sub)
    sub.set_defaults(run=cmd_similar)

    sub = commands.add_parser("grid", help="draw all players as a grid")
    sub.add_argument("--arrangement", choices=list(config.ARRANGEMENTS), default="map")
    sub.add_argument("--player", help="highlight this player and the twins")
    sub.add_argument("--seed", type=int, default=0, help="for the random arrangement")
    add_search_options(sub)
    sub.set_defaults(run=cmd_grid)

    commands.add_parser("evaluate", help="print the evaluation table").set_defaults(run=cmd_evaluate)

    sub = commands.add_parser("list", help="list players")
    sub.add_argument("--team", help="part of a team name")
    sub.add_argument("--position", type=str.upper, choices=config.GROUPS)
    sub.set_defaults(run=cmd_list)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, ValueError, OSError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
