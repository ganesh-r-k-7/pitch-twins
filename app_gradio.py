"""Pitch Twins in Gradio.

    python app_gradio.py [--port 7860]

All numbers and pictures come from pitchtwins and grid_generator; this file only
lays them out.
"""
import argparse
import base64
import inspect
import io
from functools import lru_cache
from html import escape

import gradio as gr

from grid_generator import GROUP_NAMES
from pitchtwins import config, matches, render, views
from pitchtwins.store import fold, load_store

T = config.THEME
ASSETS = config.ROOT / "assets"
QUESTION = "Which players use the pitch in the same way?"
ABOUT = """### The question
Can a picture of where a player touches the ball find their closest "twin", and does it agree with
the usual per-90 statistics?

### The method
Every outfield player of La Liga 2015/16 with enough minutes gets three heatmaps (touches, pass
origins, shot origins) on a 24 by 16 grid, always attacking left to right. Players are compared by
cosine similarity of those images, by the distance between their per-90 statistics, or by a mix of both.

For research and educational use only. Data: StatsBomb Open Data."""

# Dark only: every colour is set for both the light and the dark mode of Gradio.
_COLOURS = {
    "body_background_fill": T["background"], "background_fill_primary": T["background"],
    "background_fill_secondary": T["panel"], "block_background_fill": T["panel"],
    "panel_background_fill": T["panel"], "body_text_color": T["text"],
    "body_text_color_subdued": T["muted"], "block_label_text_color": T["muted"],
    "block_title_text_color": T["text"], "block_info_text_color": T["muted"],
    "block_label_background_fill": T["panel"], "block_border_color": "#27313c",
    "border_color_primary": "#27313c", "input_background_fill": T["background"],
    "input_border_color": T["line"], "input_border_color_focus": T["accent"],
    "color_accent": T["accent"], "color_accent_soft": "#2b3744", "slider_color": T["muted"],
    "checkbox_background_color": T["background"], "checkbox_border_color": T["line"],
    "checkbox_background_color_selected": "#3d7fc4", "checkbox_border_color_selected": "#8ec5f5",
    "checkbox_label_background_fill": T["background"], "checkbox_label_text_color": T["text"],
    "checkbox_label_background_fill_hover": "#2b3744",
    "checkbox_label_background_fill_selected": "#2b3744",
    "button_secondary_background_fill": T["panel"], "button_secondary_text_color": T["text"],
    "table_even_background_fill": T["panel"], "table_odd_background_fill": T["panel"],
    "link_text_color": "#8ec5f5",
}

CSS = f"""
.gradio-container {{ padding: 16px 24px !important; }}
#head h1 {{ margin: 0; font-size: 30px; letter-spacing: -0.02em; }}
#head p {{ margin: 0; color: {T['muted']}; }}
.who .notice {{ color: {T['text']}; border-left: 4px solid #E69F00; padding-left: 10px; margin: 0; }}
.who:not(:has(p)) {{ display: none !important; }}
.pager {{ align-items: center; }}
#match-grid img {{ cursor: pointer; margin: 0 auto; }}
#who h2 {{ margin: 0; font-size: 22px; }}
#who p {{ margin: 2px 0 0; color: {T['muted']}; }}
#who .notice {{ color: {T['text']}; border-left: 4px solid #E69F00; padding-left: 10px; margin-top: 8px; }}
#grid img {{ width: 100%; cursor: pointer; }}
.pt table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
.pt table, .pt tr {{ border: 0 !important; }}
.pt th, .pt td {{ border: 0 !important; border-bottom: 1px solid #27313c !important; padding: 5px 8px; text-align: left; }}
.pt .nowrap {{ white-space: nowrap; }}
.pt th {{ color: {T['muted']}; font-weight: 500; }}
.pt td.n, .pt th.n {{ text-align: right; }}
.pt img {{ width: 72px; height: 48px; display: block; max-width: none; }}
.pt .bar {{ width: 110px; height: 8px; background: {T['background']}; }}
.pt .bar i {{ display: block; height: 8px; background: {T['muted']}; }}
.pt .dot {{ display: inline-block; width: 10px; height: 10px; margin-right: 5px; }}
.pt tr.both td {{ background: #2b3744; }}
.pt tr.both td:first-child {{ box-shadow: inset 4px 0 {T['accent']}; }}
.pt .tag {{ border: 1px solid {T['text']}; padding: 0 5px; font-size: 12px; white-space: nowrap; }}
.pt h3, .findings h3 {{ margin: 0 0 6px; }}
.prose-width {{ max-width: 75ch; }}
.findings {{ max-width: 960px; margin-bottom: 24px; }}
#credit {{ display: flex; gap: 16px; align-items: center; color: {T['muted']}; margin-top: 16px; }}
#credit img {{ height: 34px; }}
:focus-visible {{ outline: 2px solid {T['accent']} !important; outline-offset: 2px; }}
[role="tab"]:focus-visible {{ outline-offset: -3px !important; }}
footer {{ display: none !important; }}
"""

# Run once when the page loads. It forces the dark theme, stops Enter in a player box from silently
# taking the first of several matches (leaving the box sends the typed text, so the app can list them),
# and makes the dropdowns ignore accents. Why the last part: Gradio narrows a dropdown's choices by
# comparing toLowerCase() of the typed text and of each name, and offers no setting for it, so "Suarez"
# would miss "Suárez". We replace toLowerCase so that it also strips accents, but only while a dropdown
# (role "combobox") has focus; at any other time it returns exactly what it did before.
# This leans on Gradio's internals; test_app_gradio cannot see it, so re-check after an upgrade.
ON_LOAD = r"""() => {
  document.body.classList.add('dark');
  let typed = false;  // typed since the last arrow key or focus change
  for (const type of ['input', 'focusin', 'keydown']) document.addEventListener(type, (e) => {
    if (type !== 'keydown') typed = type === 'input';
    else if (e.key.startsWith('Arrow')) typed = false;
    else if (e.key === 'Enter' && typed && e.target.closest('.player-box')
             && document.querySelectorAll('[role="option"]').length > 1) {
      e.preventDefault();
      e.stopImmediatePropagation();
      e.target.blur();
    }
  }, true);
  const lower = String.prototype.toLowerCase;
  String.prototype.toLowerCase = function () {
    const text = lower.call(this);
    return document.activeElement?.getAttribute('role') === 'combobox'
      ? text.normalize('NFD').replace(/[\u0300-\u036f]/g, '') : text;
  };
}"""


def theme():
    values = dict(_COLOURS)
    known = inspect.signature(gr.themes.Base.set).parameters  # a few have no dark variant
    values.update({f"{n}_dark": v for n, v in _COLOURS.items() if f"{n}_dark" in known})
    font = [gr.themes.Font(f) for f in ("Avenir Next", "Segoe UI", "Helvetica Neue", "sans-serif")]
    return gr.themes.Base(font=font, font_mono=[gr.themes.Font(f) for f in ("Menlo", "Consolas", "monospace")]).set(**values)


def data_uri(image):
    buffer = io.BytesIO()
    image.save(buffer, "png")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@lru_cache(maxsize=1)
def logo_html():
    logo = base64.b64encode((ASSETS / "logo.png").read_bytes()).decode()
    return (f'<div id="credit"><img alt="StatsBomb logo" src="data:image/png;base64,{logo}">'
            "<span>Data: StatsBomb Open Data, La Liga 2015/16. Research and educational use only.</span></div>")


def search(query, names, labels):
    """Positions matching a typed name, accents and case ignored: exact, then whole words, then parts."""
    query = fold(query)
    names, labels = [fold(n) for n in names], [fold(t) for t in labels]
    if not query:
        return []
    for found in (lambda n, t: query in (n, t), lambda n, t: f" {query} " in f" {n} ",
                  lambda n, t: query in t):
        hits = [i for i, (n, t) in enumerate(zip(names, labels)) if found(n, t)]
        if hits:
            return hits
    return []


def search_note(query, found):
    """What to tell the user when a typed name does not give exactly one player."""
    if not found:
        text = f"No player matches \u201c{escape(query)}\u201d."
    else:
        more = ", and more" if len(found) > 6 else ""
        text = (f"{len(found)} players match \u201c{escape(query)}\u201d: {escape(', '.join(found[:6]))}{more}. "
                "Open the box to pick one.")
    return f'<p class="notice">{text}</p>'


def clicked_player(grid_map, point, current):
    """The player under a click on the grid image; `current` on a gap or an empty cell.

    Gradio reports the click in the pixels of the original image, so no rescaling.
    """
    idx = grid_map.index_at(*point) if grid_map is not None else None
    return current if idx is None else idx


def twin_table(store, twins, title, both=None, distance=False):
    """Ranked twins with a small heatmap each; `both` marks the ones found by two methods.

    A statistic score is a negated distance, so `distance` shows it as the positive distance.
    """
    rows = []
    for rank, row in enumerate(twins.itertuples(), 1):
        shared = both is not None and row.idx in both
        tag = ' <span class="tag">in both lists</span>' if shared else ""
        thumb = data_uri(render.thumbnail(store.counts[row.idx], (144, 96)))
        rows.append(
            f'<tr class="{"both" if shared else ""}"><td class="n">{rank}</td>'
            f'<td><img alt="Touch heatmap of {escape(row.name)}" src="{thumb}"></td>'
            f"<td><b>{escape(row.name)}</b>{tag}<br>{escape(row.team)}</td>"
            f'<td><span class="dot" style="background:{config.GROUP_COLOURS[row.group]}"></span>{row.group}</td>'
            f'<td class="n">{f"{-row.score:.2f}" if distance else f"{row.score:.3f}"}</td></tr>')
    return (f'<div class="pt"><h3>{title}</h3><table><tr><th class="n">#</th><th>Touches</th><th>Player</th>'
            f'<th>Role</th><th class="n">{"Distance" if distance else "Score"}</th></tr>{"".join(rows)}</table></div>')


def stats_table(store, idx):
    rows = "".join(
        f'<tr><td>{label}</td><td class="n">{value}</td>'
        f'<td><div class="bar"><i style="width:{pct}%"></i></div></td><td class="n">{pct}</td></tr>'
        for label, value, pct in views.key_stats(store, idx))
    return ('<div class="pt"><h3>Key statistics</h3><table><tr><th>Per 90 minutes</th><th class="n">Value</th>'
            f'<th>Percentile</th><th></th></tr>{rows}</table></div>')


def grid_part(store, idx, method, w, k, kind, seed, teams, groups, highlight):
    """Header, grid image, its pixel map and the twin list."""
    seed = max(int(seed or 0), 0)
    image, grid_map, twins = views.grid_view(
        store, kind, method, idx, int(k), w, seed, teams, groups, highlight)
    player = store.meta.iloc[idx]
    shown = set(grid_map.layout[grid_map.layout >= 0].tolist())
    header = (f"<h2>{escape(player['name'])}</h2><p>{escape(player['teams'])}. "
              f"{escape(player['position'])}. {player['minutes']:,.0f} minutes in "
              f"{player['appearances']:.0f} appearances.</p>")
    hidden = sum(int(i) not in shown for i in twins["idx"])
    if not shown:
        header += '<p class="notice">No player matches this filter. Remove a team or a position.</p>'
    elif idx not in shown:
        header += (f'<p class="notice">{escape(player["name"])} is hidden by the filter. '
                   "Details and twins are still shown below.</p>")
    if shown and hidden:
        header += f'<p class="notice">{hidden} of {len(twins)} twins are hidden by the filter.</p>'
    title = f"Top {len(twins)} twins by {config.METHODS[method].lower()}"
    return (header, gr.update(value=image, visible=bool(shown)), grid_map,
            twin_table(store, twins, title, distance=method == "stats"))


def player_part(store, idx):
    """Large heatmap, radar card and key statistics."""
    player = store.meta.iloc[idx]
    subtitle = f"{player['team']}, {player['position']}, {player['minutes']:,.0f} minutes"
    return (render.heatmap_figure(store.counts[idx], player["name"], subtitle),
            render.radar_card(store.stats_pct.iloc[idx], player["name"],
                              config.GROUP_COLOURS[player["group"]]),
            stats_table(store, idx))


def compare_part(store, idx, k):
    image, stats, both = views.compare(store, idx, int(k))
    name = escape(store.meta["name"].iat[idx])
    summary = (f"<h2>{name}: two ways to find a twin</h2><p>{len(both)} of {len(image)} players are in "
               "both lists. Change the player above and the number of twins on the Explore tab.</p>")
    return (summary,
            twin_table(store, image, "Heatmap image twins (cosine similarity)", both),
            twin_table(store, stats, "Statistic twins (per-90 distance, lower is closer)", both, distance=True))


def default_player(store):
    try:
        return store.find("Lionel Messi")
    except ValueError:  # a partial data set
        return 0


MATCH_PAGE = 100  # 10 x 10 tiles, shown at their real size so that names stay readable
MATCH_INTRO = ("How consistent is a player's pattern from match to match? Each tile is one player in one "
               "match. Click one to see the player-matches that look most like it.")


@lru_cache(maxsize=1)
def match_store():
    """About 190 MB, so loaded on the first visit to the tab and shared by all sessions."""
    return matches.load_matches()


def match_players(ms):
    """[(label, player_id)] for every player with a match, by name; the latest team in brackets."""
    last = ms.items.drop_duplicates("player_id", keep="last").sort_values("name")
    return [(f"{row.name} ({row.team})", int(row.player_id)) for row in last.itertuples()]


def match_twin_table(ms, idx, k):
    rows = []
    for rank, row in enumerate(ms.twins(idx, k).itertuples(), 1):
        rows.append(
            f'<tr><td class="n">{rank}</td>'
            f'<td><img alt="Touch heatmap" src="{data_uri(ms.thumb(row.idx))}"></td>'
            f"<td><b>{escape(row.name)}</b><br>{escape(row.team)} v {escape(row.opponent)}, "
            f'<span class="nowrap">{row.date}</span></td>'
            f'<td class="nowrap"><span class="dot" style="background:{matches.COLOURS[row.group]}"></span>{row.group}</td>'
            f'<td class="n">{row.minutes:.0f}</td><td class="n">{row.score:.3f}</td></tr>')
    return ('<div class="pt"><h3>Most similar player-matches</h3><table><tr><th class="n">#</th><th>Touches</th>'
            '<th>Player and match</th><th>Role</th><th class="n">Minutes</th><th class="n">Score</th></tr>'
            f'{"".join(rows)}</table></div>')


def match_part(ms, state, kind, seed, player, team, groups, k):
    """(state, summary, grid, page number, previous, next, detail image, twins) of the Matches tab.

    `state` holds this session's page (from 0), selected item and the map of the grid on screen.
    The result also remembers `player`: the box itself can be empty while a search is open.
    """
    selected = state["selected"]
    notes = []
    if kind == "similarity" and selected is None:
        kind = "original"
        notes.append("Click a tile first: the similarity order needs a selected player-match. "
                     "Showing the original order.")
    image, grid_map, pages, total = matches.page_view(
        ms, kind, state["page"], MATCH_PAGE, player or None, team or None, groups or None,
        selected, max(int(seed or 0), 0))
    page = min(max(state["page"], 0), pages - 1)
    if not total:
        notes.append("No player-match fits this filter. Remove the player, the team or a position.")
    summary = (f"<p><b>{total:,}</b> of {len(ms.items):,} player-matches (the full set includes goalkeepers). "
               f"Page {page + 1} of {pages}.</p>"
               + "".join(f'<p class="notice">{n}</p>' for n in notes))
    chosen = selected is not None
    return ({"page": page, "selected": selected, "map": grid_map, "player": player}, summary,
            gr.update(value=image, visible=total > 0), page + 1,
            gr.update(interactive=page > 0), gr.update(interactive=page + 1 < pages),
            gr.update(value=matches.detail_image(ms, selected) if chosen else None, visible=chosen),
            match_twin_table(ms, selected, int(k)) if chosen else "")


def matches_tab(tab):
    """Build the Matches tab. Nothing is read from disk until it is opened."""
    state = gr.State({"page": 0, "selected": None, "map": None, "player": 0})
    players = gr.State([])  # the full player list, kept to restore the box after a search
    gr.HTML(f'<p class="prose-width">{MATCH_INTRO}</p>')
    missing = gr.Code("python match_level.py --build", label="The match cache is not built yet. Run",
                      interactive=False, visible=False)
    with gr.Column(visible=False) as body:
        with gr.Row():
            player = gr.Dropdown([("All players", 0)], value=0, allow_custom_value=True, filterable=True,
                                 label="Player (type a name and press Enter; accents optional)",
                                 min_width=300, elem_classes="player-box")
            team = gr.Dropdown([("All teams", "")], value="", label="Team", min_width=220)
            kind = gr.Dropdown([(v, k) for k, v in matches.ARRANGEMENTS.items()], value="original",
                               label="Arrange tiles by", min_width=280)
            seed = gr.Number(0, label="Random seed", precision=0, visible=False, min_width=120)
        note = gr.HTML(elem_classes="who")
        with gr.Row(equal_height=True):
            groups = gr.CheckboxGroup(
                [(GROUP_NAMES.get(g, "Goalkeeper"), g) for g in matches.COLOURS], value=[],
                label="Positions (none ticked means all)", scale=3, min_width=420)
            k = gr.Slider(1, 20, value=8, step=1, label="Number of similar matches", min_width=220)
        with gr.Row(equal_height=False, elem_classes="pager"):
            back = gr.Button("Previous page", min_width=140)
            page = gr.Number(1, label="Page (press Enter)", precision=0, min_width=140)
            forward = gr.Button("Next page", min_width=140)
        summary = gr.HTML(elem_classes="who")
        grid = gr.Image(type="pil", format="png", interactive=False, show_label=False,
                        buttons=["fullscreen", "download"], elem_id="match-grid",
                        alt_text="Grid of one-match touch heatmaps")
        with gr.Row():
            detail = gr.Image(show_label=False, interactive=False, format="png", visible=False,
                              buttons=["fullscreen", "download"], min_width=420,
                              alt_text="Touches of the selected player-match")
            twins = gr.HTML(min_width=420)

    controls = [state, kind, seed, team, groups, k]
    outputs = [state, summary, grid, page, back, forward, detail, twins]

    def draw(state, kind, seed, team, groups, k):
        ms = match_store()
        if ms is None:
            return [gr.skip()] * len(outputs)
        return match_part(ms, state, kind, seed, state["player"], team, groups, k)

    def turn(step):
        return lambda state, *rest: draw({**state, "page": state["page"] + step}, *rest)

    def first_page(state, *rest):
        return draw({**state, "page": 0}, *rest)

    def jump(number, state, *rest):
        return draw({**state, "page": int(number or 1) - 1}, *rest)

    def click(state, kind, seed, team, groups, k, evt: gr.SelectData):
        idx = clicked_player(state["map"], evt.index, state["selected"])
        if idx == state["selected"]:
            return [gr.skip()] * len(outputs)
        # the similarity order is around the selection, so it starts again at page 1
        page = 0 if kind == "similarity" else state["page"]
        return draw({**state, "selected": idx, "page": page}, kind, seed, team, groups, k)

    def choose(value, everyone, state, kind, seed, team, groups, k):
        if isinstance(value, str) and value.strip():
            found = search(value, [label.rsplit(" (", 1)[0] for label, _ in everyone],
                           [label for label, _ in everyone])
            if len(found) != 1:
                choices = [everyone[i] for i in found]
                box = gr.update(choices=choices, value=None) if found else gr.update(choices=everyone, value=state["player"])
                return [box, search_note(value, [label for label, _ in choices]), *[gr.skip()] * len(outputs)]
            value = everyone[found[0]][1]
        value = value if isinstance(value, int) else 0
        drawn = draw({**state, "page": 0, "player": value}, kind, seed, team, groups, k)
        return [gr.update(choices=everyone, value=value), "", *drawn]

    def opened(everyone, *current):
        ms = match_store()
        if ms is None:
            return [gr.update(visible=True), gr.update(visible=False), everyone,
                    gr.skip(), gr.skip(), *[gr.skip()] * len(outputs)]
        if everyone:  # already filled in this session: keep the user's place
            return [gr.skip()] * (5 + len(outputs))
        everyone = [("All players", 0), *match_players(ms)]
        teams = [("All teams", ""), *sorted(ms.items["team"].unique())]
        return [gr.update(visible=False), gr.update(visible=True), everyone,
                gr.update(choices=everyone, value=0), gr.update(choices=teams, value=""),
                *draw(*current)]

    options = {"trigger_mode": "always_last", "show_progress": "minimal"}
    tab.select(opened, [players, *controls], [missing, body, players, player, team, *outputs],
               show_progress="minimal")
    player.input(choose, [player, players, *controls], [player, note, *outputs], **options)
    for control in (kind, seed, team, groups):
        control.input(first_page, controls, outputs, **options)
    k.input(draw, controls, outputs, **options)
    back.click(turn(-1), controls, outputs, **options)
    forward.click(turn(1), controls, outputs, **options)
    page.submit(jump, [page, *controls], outputs, **options)
    grid.select(click, controls, outputs, **options)
    kind.change(lambda a: gr.update(visible=a == "random"), kind, seed, show_progress="hidden")


def findings_tab():
    items = views.findings()
    if not items:
        gr.Markdown("No figures yet. Run `python visual_analysis.py`, then restart the app.")
    for path, title, caption in items:
        with gr.Column(elem_classes="findings"):
            gr.HTML(f'<h3>{escape(title)}</h3><p class="prose-width">{escape(caption)}</p>')
            gr.Image(path, show_label=False, interactive=False, format="png",
                     buttons=["fullscreen", "download"], alt_text=title, container=False)


def build():
    """The whole page. The store is loaded once here and only read afterwards."""
    head = f'<div id="head"><h1>Pitch Twins</h1><p>{QUESTION}</p></div>'
    try:
        store = load_store()
    except (FileNotFoundError, ValueError) as error:
        with gr.Blocks(title="Pitch Twins") as demo:
            gr.HTML(head)
            gr.Markdown("## The data cache is not ready")
            gr.Code(str(error), label="What to do", interactive=False)
        return demo

    start = default_player(store)
    teams_all = sorted({t for value in store.meta["teams"] for t in value.split("; ")})

    with gr.Blocks(title="Pitch Twins", fill_width=True) as demo:
        gr.HTML(head)
        grid_map = gr.State()  # per session: the map that belongs to the grid on screen
        labels = store.labels()
        names, full_names = list(store.meta["name"]), list(store.meta["full_name"])
        everyone = [(label, i) for i, label in enumerate(labels)]
        current = gr.State(start)  # the selected player; the box can be empty while a search is open
        player = gr.Dropdown(choices=everyone, value=start, allow_custom_value=True, filterable=True,
                             label="Player (type a name and press Enter; accents optional, or click a tile)",
                             elem_classes="player-box")
        note = gr.HTML(elem_classes="who")
        with gr.Tabs():
            with gr.Tab("Explore") as explore_tab:
                with gr.Row():
                    method = gr.Dropdown([(v, k) for k, v in config.METHODS.items()], value="image",
                                         label="Find twins by", min_width=270)
                    kind = gr.Dropdown([(v, k) for k, v in config.ARRANGEMENTS.items()], value="map",
                                       label="Arrange tiles by", scale=2, min_width=300)
                    k = gr.Slider(1, 20, value=8, step=1, label="Number of twins", min_width=180)
                    w = gr.Slider(0, 1, value=0.5, step=0.05, label="Image weight in hybrid",
                                  visible=False, min_width=180)
                    seed = gr.Number(0, label="Random seed", precision=0,
                                     visible=False, min_width=120)
                with gr.Row(equal_height=True):
                    teams = gr.Dropdown(teams_all, value=[], multiselect=True, label="Teams (empty means all)",
                                        scale=2, min_width=260)
                    groups = gr.CheckboxGroup(
                        [(GROUP_NAMES[g], g) for g in config.GROUPS], value=[],
                        label="Positions (none ticked means all)", scale=3, min_width=420)
                    highlight = gr.Checkbox(True, label="Highlight twins in the grid", scale=1, min_width=200)
                who = gr.HTML(elem_id="who")
                grid = gr.Image(type="pil", format="png", interactive=False, show_label=False,
                                buttons=["fullscreen", "download"], elem_id="grid",
                                alt_text="Grid of touch heatmaps, one tile per player. "
                                         "The player box above is the keyboard alternative to clicking.")
                with gr.Row():
                    heatmap = gr.Image(show_label=False, alt_text="Touch, pass and shot heatmaps", interactive=False, format="png",
                                       buttons=["fullscreen", "download"], min_width=420)
                    radar = gr.Image(show_label=False, alt_text="Radar card of percentiles", interactive=False, format="png",
                                     buttons=["fullscreen", "download"], min_width=420)
                with gr.Row():
                    twins = gr.HTML()
                    stats = gr.HTML()
            with gr.Tab("Compare") as compare_tab:
                summary = gr.HTML(elem_classes="pt")
                with gr.Row():
                    by_image = gr.HTML(min_width=420)
                    by_stats = gr.HTML(min_width=420)
            with gr.Tab("Matches") as match_tab:
                matches_tab(match_tab)
            with gr.Tab("Findings") as findings_page:
                findings_tab()
            with gr.Tab("About") as about_tab:
                gr.Markdown(ABOUT, elem_classes="prose-width")
        gr.HTML(logo_html())

        controls = [current, method, w, k, kind, seed, teams, groups, highlight]
        grid_out = [who, grid, grid_map, twins]
        player_out = [heatmap, radar, stats]
        compare_out = [summary, by_image, by_stats]
        everything = grid_out + player_out + compare_out

        def show_all(idx, method, w, k, *rest):
            return (*grid_part(store, idx, method, w, k, *rest),
                    *player_part(store, idx), *compare_part(store, idx, k))

        def click(idx_now, shown_map, evt: gr.SelectData, *rest):
            idx = clicked_player(shown_map, evt.index, idx_now)
            if idx == idx_now:
                return [gr.skip()] * (3 + len(everything))
            return (idx, gr.update(choices=everyone, value=idx), "", *show_all(idx, *rest))

        def choose(value, idx_now, *rest):
            """A pick from the list, or a typed name (the browser's own filter does not ignore accents)."""
            if isinstance(value, str) and value.strip():
                try:
                    value = store.find(value)
                except ValueError:
                    found = search(value, names, labels) or search(value, full_names, labels)
                    if len(found) != 1:
                        box = (gr.update(choices=[everyone[i] for i in found], value=None) if found
                               else gr.update(choices=everyone, value=idx_now))
                        return [gr.skip(), box, search_note(value, [labels[i] for i in found]),
                                *[gr.skip()] * len(everything)]
                    value = found[0]
            idx = value if isinstance(value, int) else idx_now
            return (idx, gr.update(choices=everyone, value=idx), "", *show_all(idx, *rest))

        # .input, not .change: a click sets the player box and must not run everything twice
        options = {"trigger_mode": "always_last", "show_progress": "minimal"}
        demo.load(show_all, controls, everything, show_progress="minimal")
        player.input(choose, [player, *controls], [current, player, note, *everything], **options)
        grid.select(click, [current, grid_map, *controls[1:]], [current, player, note, *everything], **options)
        for control in (method, w, kind, seed, teams, groups, highlight):
            control.input(lambda *a: grid_part(store, *a), controls, grid_out, **options)
        k.input(lambda idx, *a: (*grid_part(store, idx, *a), *compare_part(store, idx, a[2])),
                controls, grid_out + compare_out, **options)
        method.change(lambda m: gr.update(visible=m == "hybrid"), method, w, show_progress="hidden")
        kind.change(lambda a: gr.update(visible=a == "random"), kind, seed, show_progress="hidden")
        # the Matches tab has its own player filter, so the season player box steps aside there
        for tab, show in ((explore_tab, True), (compare_tab, True), (findings_page, True),
                          (about_tab, True), (match_tab, False)):
            tab.select(lambda show=show: [gr.update(visible=show)] * 2, None, [player, note],
                       show_progress="hidden")
    return demo


def launch_options():
    return {"server_name": "127.0.0.1", "share": False, "theme": theme(), "css": CSS,
            "js": ON_LOAD, "allowed_paths": [str(ASSETS)], "footer_links": []}


def main():
    parser = argparse.ArgumentParser(description="Pitch Twins web app (Gradio).")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build().launch(server_port=args.port, **launch_options())


if __name__ == "__main__":
    main()
