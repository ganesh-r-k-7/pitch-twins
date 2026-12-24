"""Pitch Twins in Streamlit:  streamlit run app_streamlit.py"""
import base64
import html
import math
from io import BytesIO

import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from grid_generator import GROUP_NAMES
from pitchtwins import config, matches, render, views
from pitchtwins.store import RUN_FIRST, fold, load_store

PER_PAGE = 200
MATCH_GROUPS = {**GROUP_NAMES, "GK": "Goalkeeper"}
# The Matches widgets are only drawn while their tab is open; Streamlit forgets
# the state of undrawn widgets unless it is written back on every run.
MATCH_DEFAULTS = {"m_arrangement": "original", "m_seed": 0, "m_player": None, "m_team": [],
                  "m_group": [], "m_page": 1}

STYLE = """<style>
.block-container {padding-top: 2.2rem; max-width: 1600px;}
h1 {padding: 0; font-size: 2.1rem !important;}
.who {border-left: 8px solid; padding: .2rem 0 .2rem .9rem; margin: .2rem 0;}
.who b {font-size: 1.7rem; line-height: 1.3;}
.who span {color: #9aa7b4; margin-left: .8rem;}
.twin {display: flex; align-items: center; gap: .8rem; padding: .35rem .6rem;
       border: 2px solid transparent; border-bottom-color: #2a343f;}
.twin.both {border-color: #eef2f6; border-radius: 6px; background: #171e26; margin: 2px 0;}
.twin img {width: 96px; border: 3px solid; flex: none;}
.twin .rank {width: 1.6rem; text-align: right; color: #9aa7b4; flex: none;}
.twin .name {flex: 1; line-height: 1.35; min-width: 0;}
.twin small {display: block; color: #9aa7b4;}
.twin .score {text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums;}
.tag {display: inline-block; border: 1px solid #eef2f6; border-radius: 4px; padding: 0 .35rem;
      margin-left: .4rem; font-size: .75rem; white-space: nowrap;}
</style>"""


@st.cache_resource
def get_store():
    return load_store()  # shared between sessions, never changed


@st.cache_data(max_entries=64)
def heatmap(_store, idx):
    meta = _store.meta.iloc[idx]
    subtitle = f"{meta['teams']}  |  {GROUP_NAMES[meta['group']]}  |  {meta['minutes']:,.0f} minutes"
    return render.heatmap_figure(_store.counts[idx], meta["name"], subtitle)


@st.cache_data(max_entries=64)
def radar(_store, idx):
    meta = _store.meta.iloc[idx]
    return render.radar_card(_store.stats_pct.iloc[idx], meta["name"],
                             config.GROUP_COLOURS[meta["group"]])


def data_uri(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@st.cache_data(max_entries=400)
def thumb_uri(_store, idx):
    return data_uri(render.thumbnail(_store.counts[idx]))


@st.cache_resource(show_spinner="Loading the player-matches...")
def get_matches():
    return matches.load_matches()  # about 190 MB, so only when the tab is first opened


def apply_click(state, prefix="", target="player"):
    """Select the clicked tile, once per click.

    The component returns its last click again on every rerun, so a click is
    recognised by its time stamp; an old one never overrides a later choice.
    `prefix` keeps the season grid and the match grid apart.
    """
    click = state.get(prefix + "grid_click")
    if not click or click["unix_time"] == state.get(prefix + "last_click"):
        return False
    state[prefix + "last_click"] = click["unix_time"]
    # the map belongs to the image that was on screen when the click was made
    idx = state[prefix + "grid_map"].index_at(click["x"], click["y"], click["width"], click["height"])
    state[prefix + "gap"] = idx is None
    if idx is not None:
        state[target] = idx
    return idx is not None


def on_grid_click():
    if apply_click(st.session_state):
        st.session_state["typed"] = None  # the click answers any open name search


def on_match_click():
    state = st.session_state
    # a new item reorders the similarity view, so start again from its first page
    if apply_click(state, "m_", "m_selected") and state["m_arrangement"] == "similarity":
        state["m_page"] = 1


def resolve_typed(state, store):
    """The player box also takes free text, because its own search does not ignore accents."""
    typed = state["player"]
    state["gap"], state["typed"] = False, None
    if isinstance(typed, int):
        return
    state["player"] = state["chosen"]  # keep the current player unless the text names one
    if typed:
        try:
            state["player"] = store.find(typed)
        except ValueError:
            state["typed"] = typed


def on_player(store):
    resolve_typed(st.session_state, store)


def choose(idx):
    st.session_state.update(player=idx, typed=None)


def name_choices(store, typed):
    query = fold(typed)
    # like store.find: many full names hold a second surname, so they only count as a last resort
    hits = ([i for i, name in enumerate(store.meta["name"]) if query in fold(name)]
            or [i for i, name in enumerate(store.meta["full_name"]) if query in fold(name)])
    if not hits:
        st.warning(f'No player in the set matches "{typed}". The selection has not changed.')
        return
    st.info(f'{len(hits)} players match "{typed}". Choose one:')
    labels = store.labels()
    cols = st.columns(4)
    for n, idx in enumerate(hits[:20]):
        cols[n % 4].button(labels[idx], key=f"choice_{idx}", on_click=choose, args=(idx,), width="stretch")
    if len(hits) > 20:
        st.caption(f"{len(hits) - 20} more; type more of the name.")


def clear_gap():
    st.session_state["gap"] = False


def clear_filters():
    st.session_state["teams"] = []
    st.session_state["groups"] = []


def score_text(method, score):
    if method == "stats":
        return f"distance {-score:.2f}"
    return f"{'score' if method == 'hybrid' else 'similarity'} {score:.3f}"


def twin_row(rank, uri, name, detail, group, score, tags=(), both=False):
    tags = "".join(f'<span class="tag">{tag}</span>' for tag in tags)
    colour = matches.COLOURS[group]
    return (f'<div class="twin{" both" if both else ""}"><span class="rank">{rank}</span>'
            f'<img src="{uri}" alt="Touch heatmap of {html.escape(name)}" style="border-color:{colour}">'
            f'<span class="name">{html.escape(name)}{tags}<small>{html.escape(detail)}</small></span>'
            f'<span class="score">{score}</span></div>')


def twin_list(store, twins, method, both=(), hidden=()):
    """Twins as rows with a small heatmap; `both` are found by image and statistics."""
    rows = []
    for rank, twin in enumerate(twins.itertuples(), 1):
        tags = ["In both lists"] * (twin.idx in both) + ["Hidden by filter"] * (twin.idx in hidden)
        rows.append(twin_row(rank, thumb_uri(store, twin.idx), twin.name,
                             f"{twin.team}, {GROUP_NAMES[twin.group].lower()}", twin.group,
                             score_text(method, twin.score), tags, twin.idx in both))
    st.html(STYLE + "".join(rows))


def who(store, idx):
    meta = store.meta.iloc[idx]
    facts = (f"{meta['teams']}, {GROUP_NAMES[meta['group']].lower()} ({meta['position']}), "
             f"{meta['minutes']:,.0f} minutes in {meta['appearances']} appearances")
    st.html(STYLE + f'<div class="who" style="border-color:{config.GROUP_COLOURS[meta["group"]]}">'
            f'<b>{html.escape(meta["name"])}</b><span>{html.escape(facts)}</span></div>')


def keep_shape(key, image):
    """The component sets its height only when the image loads, so it goes wrong after a
    window resize or a redraw in a hidden tab; let CSS keep the image's shape instead.
    max-width stops a small filtered grid from being blown up."""
    st.html(f"<style>.st-key-{key} iframe {{height: auto !important; "
            f"aspect-ratio: {image.width} / {image.height}; max-width: {image.width}px;}}</style>")


def explore(store, selected, method, k, w):
    cols = st.columns([1.8, 0.8, 1.2, 1.2, 1], vertical_alignment="bottom")
    kind = cols[0].selectbox("Arrangement", list(config.ARRANGEMENTS), key="arrangement",
                             format_func={**config.ARRANGEMENTS, "map": "Similarity map"}.get, on_change=clear_gap)
    seed = cols[1].number_input("Random seed", min_value=0, step=1, key="seed",
                                disabled=kind != "random", on_change=clear_gap,
                                help="Used by random order only.")
    teams = sorted({t for all_teams in store.meta["teams"] for t in all_teams.split("; ")})
    teams = cols[2].multiselect("Teams", teams, key="teams", placeholder="All teams",
                                on_change=clear_gap)
    groups = cols[3].multiselect("Positions", list(config.GROUPS), key="groups",
                                 format_func=GROUP_NAMES.get, placeholder="All positions",
                                 on_change=clear_gap)
    highlight = cols[4].toggle("Highlight twins", key="highlight", on_change=clear_gap)

    image, grid_map, twins = views.grid_view(
        store, kind, method, selected, k, w, int(seed), teams, groups, highlight)
    st.session_state["grid_map"] = grid_map
    visible = set(views.filter_items(store, teams, groups))
    hidden = set(twins["idx"]) - visible

    name = store.meta["name"].iat[selected]
    if not visible:
        st.warning("No player matches these teams and positions, so the grid is empty.")
        st.button("Clear filters", on_click=clear_filters)
    else:
        if selected not in visible:
            st.info(f"{name} is not in the filtered grid. Their details and twins are still shown below.")
        if st.session_state.get("gap"):
            st.info("That click was between two tiles, so the selection has not changed.")
        note = f"{len(visible)} player{'s' * (len(visible) != 1)}. Click a tile to select a player."
        if kind == "map":
            note += " The map is built from the heatmap images, so it stays put when the method changes."
        if highlight and hidden:
            note += f" {len(hidden)} of {len(twins)} twins are hidden by the filter."
        st.caption(note)
        keep_shape("grid_click", image)
        streamlit_image_coordinates(image, key="grid_click", on_click=on_grid_click, width="stretch",
                                    cursor="pointer", png_compression_level=3)

    left, right = st.columns([5, 4])
    left.image(heatmap(store, selected), width="stretch")
    right.image(radar(store, selected), width="stretch")

    left, right = st.columns([5, 4])
    with left:
        st.subheader(f"Top {len(twins)} twins")
        st.caption(config.METHODS[method])
        twin_list(store, twins, method, hidden=hidden)
    with right:
        st.subheader("Key statistics")
        st.caption("Per 90 minutes. Percentile among all players in the set.")
        rows = [{"Statistic": label, "Per 90": value, "Percentile": pct}
                for label, value, pct in views.key_stats(store, selected)]
        st.dataframe(rows, hide_index=True, width="stretch", height="content", column_config={
            "Percentile": st.column_config.ProgressColumn(format="%d", min_value=0, max_value=100)})


def compare(store, selected, k):
    image, stats, both = views.compare(store, selected, k)
    name = store.meta["name"].iat[selected]
    st.subheader(f"{len(both)} of {len(image)} twins of {name} appear in both lists")
    st.caption("Both lists ignore the method chosen above. A shared player has a white frame "
               "and the label \"In both lists\".")
    left, right = st.columns(2)
    with left:
        st.markdown("**Image twins** (heatmap similarity, higher is closer)")
        twin_list(store, image, "image", both=both)
    with right:
        st.markdown("**Statistic twins** (per-90 distance, lower is closer)")
        twin_list(store, stats, "stats", both=both)


def reset_page():
    st.session_state.update(m_page=1, m_gap=False)


def turn_page(step):
    st.session_state["m_page"] += step
    st.session_state["m_gap"] = False


def clear_match_filters():
    st.session_state.update(m_player=None, m_team=[], m_group=[], m_page=1)


@st.fragment  # its controls redraw only this tab, not the season grid
def match_tab(k):
    st.caption("One tile is one player in one match: how consistent is a player's pattern "
               "from match to match? The player and method above do not apply here; "
               "the number of twins does.")
    ms = get_matches()
    if ms is None:
        get_matches.clear()  # look again on the next run
        st.info("The match-level cache has not been built yet. Make it with:")
        st.code("python match_level.py --build", language="bash")
        return
    state = st.session_state
    latest = ms.items.drop_duplicates("player_id", keep="last").sort_values("name")
    players = {int(i): f"{n} ({t})" for i, n, t in zip(latest["player_id"], latest["name"], latest["team"])}

    cols = st.columns([1.4, 0.8, 1.6, 1.2, 1.2], vertical_alignment="bottom")
    kind = cols[0].selectbox("Arrangement", list(matches.ARRANGEMENTS), key="m_arrangement",
                             format_func=matches.ARRANGEMENTS.get, on_change=reset_page)
    seed = cols[1].number_input("Random seed", min_value=0, step=1, key="m_seed",
                                disabled=kind != "random", on_change=reset_page)
    player = cols[2].selectbox("Player (accents optional)", list(players), index=None, key="m_player",
                               format_func=lambda v: players.get(v, str(v)), accept_new_options=True,
                               placeholder="All players", on_change=reset_page)
    teams = cols[3].multiselect("Teams", sorted(ms.items["team"].unique()), key="m_team",
                                placeholder="All teams", on_change=reset_page)
    groups = cols[4].multiselect("Positions", list(MATCH_GROUPS), key="m_group",
                                 format_func=MATCH_GROUPS.get, placeholder="All positions",
                                 on_change=reset_page)

    selected = state["m_selected"]
    if kind == "similarity" and selected is None:
        st.info("Similarity order needs a selected item: click a tile first. Showing the original order.")
        kind = "original"
    total = len(matches.select(ms, player, teams, groups))
    everything = f"{len(ms.items):,} player-matches, goalkeepers included"
    if not total:
        st.warning(f"No player-match passes these filters (out of {everything}).")
        st.button("Clear filters", key="m_clear", on_click=clear_match_filters)
    else:
        pages = math.ceil(total / PER_PAGE)
        state["m_page"] = min(max(state["m_page"], 1), pages)
        cols = st.columns([0.8, 1, 0.8, 5], vertical_alignment="bottom")
        cols[0].button("Previous", key="m_prev", on_click=turn_page, args=(-1,),
                       disabled=state["m_page"] == 1, width="stretch")
        page = cols[1].number_input(f"Page (of {pages})", 1, pages, key="m_page", on_change=clear_match_gap)
        cols[2].button("Next", key="m_next", on_click=turn_page, args=(1,),
                       disabled=page == pages, width="stretch")
        image, grid_map, _, _ = matches.page_view(
            ms, kind, page - 1, PER_PAGE, player, teams, groups, selected, int(seed))
        state["m_grid_map"] = grid_map
        cols[3].caption(f"Showing {total:,} of {everything}. Click a tile to see that match.")
        if isinstance(player, str):
            st.caption(f'Every player whose name contains "{player}".')
        if state.get("m_gap"):
            st.info("That click was between two tiles, so the selection has not changed.")
        keep_shape("m_grid_click", image)
        streamlit_image_coordinates(image, key="m_grid_click", on_click=on_match_click, width="stretch",
                                    cursor="pointer", png_compression_level=3)

    if selected is None:
        return
    item = ms.items.iloc[selected]
    left, right = st.columns([5, 4])
    with left:
        st.image(matches.detail_image(ms, selected), width="stretch")
        st.markdown(f"**{item['name']}**, {item['team']} v {item['opponent']} on {item['date']}. "
                    f"{MATCH_GROUPS[item['group']]} ({item['position']}), {item['minutes']:.0f} minutes, "
                    f"{item['touches']} touches.")
    with right:
        twins = ms.twins(selected, k)
        own = int((ms.items["player_id"].iloc[twins["idx"]] == item["player_id"]).sum())
        st.subheader(f"Top {len(twins)} similar player-matches")
        st.caption(f"{own} of them are the same player in another match.")
        st.html(STYLE + "".join(
            twin_row(rank, data_uri(ms.thumb(t.idx)), t.name, f"{t.team} v {t.opponent}, {t.date}",
                     t.group, f"similarity {t.score:.3f}")
            for rank, t in enumerate(twins.itertuples(), 1)))


def clear_match_gap():
    st.session_state["m_gap"] = False


def findings():
    items = views.findings()
    if not items:
        st.info("No experiment figures yet. Make them with:")
        st.code("python visual_analysis.py", language="bash")
    for path, title, caption in items:
        _, middle, _ = st.columns([1, 3, 1])
        with middle:
            st.subheader(title)
            st.write(caption)
            st.image(path, width="stretch")


def about(store):
    st.markdown(f"""
If we turn each footballer's season into a picture of where they played, do we find the same
"twins" as we do with ordinary statistics? Where the two disagree, why?

The set holds {len(store.meta)} outfield players of La Liga 2015/16 with at least
{config.MIN_MINUTES:.0f} minutes. Each season becomes a {config.GRID_NX} by {config.GRID_NY} pitch
heatmap of touches, pass origins and shot origins, with attack from left to right. Image twins are
the most similar heatmaps; statistic twins are the closest per-90 profiles.
""")


def main():
    st.set_page_config(page_title="Pitch Twins", page_icon=":soccer:", layout="wide")
    st.html(STYLE)
    st.title("Pitch Twins")
    st.caption("Who played like whom in La Liga 2015/16, judged by where on the pitch they played.")
    try:
        store = get_store()
    except (FileNotFoundError, ValueError) as error:
        st.error("The cached data is missing or out of date, so there is nothing to show yet.")
        st.code(RUN_FIRST, language="bash")
        st.caption(str(error).split("\n")[0])
        return

    state = st.session_state
    if "player" not in state:
        try:
            state["player"] = store.find("Lionel Messi")
        except ValueError:  # a partial data set
            state["player"] = 0
        state.update(method="image", k=8, w=0.5, arrangement="map", seed=0,
                     teams=[], groups=[], highlight=True, m_selected=None)
    for key, default in MATCH_DEFAULTS.items():
        state[key] = state.get(key, default)

    labels = store.labels()
    cols = st.columns([2, 1.6, 1, 1], vertical_alignment="bottom")
    selected = cols[0].selectbox(
        "Player (type to search, accents optional)", range(len(labels)), key="player",
        format_func=lambda v: labels[v] if isinstance(v, int) else str(v),
        accept_new_options=True, on_change=on_player, args=(store,))
    state["chosen"] = selected
    method = cols[1].selectbox("Twin method", list(config.METHODS), key="method",
                               format_func=config.METHODS.get, on_change=clear_gap)
    k = cols[2].slider("Number of twins", 1, 20, key="k", on_change=clear_gap)
    w = cols[3].slider("Image share in hybrid", 0.0, 1.0, key="w", step=0.05,
                       disabled=method != "hybrid", on_change=clear_gap, help="Used by the hybrid method only.")
    if state.get("typed"):
        name_choices(store, state["typed"])
    who(store, selected)

    tabs = st.tabs(["Explore", "Compare", "Matches", "Findings", "About"], key="tab", on_change="rerun")
    with tabs[0]:
        explore(store, selected, method, k, w)
    with tabs[1]:
        compare(store, selected, k)
    with tabs[2]:
        if tabs[2].open:  # loading the match level is slow, so wait until it is wanted
            match_tab(k)
    with tabs[3]:
        findings()
    with tabs[4]:
        about(store)

    st.divider()
    logo, credit = st.columns([1, 4], vertical_alignment="center")
    logo.image(str(config.ROOT / "assets" / "logo.png"), width=200)
    credit.caption("Data: StatsBomb Open Data, La Liga 2015/16. For research and educational use only.")


if __name__ == "__main__":
    main()
