"""The Streamlit app: it runs, it serves, and an old click never overrides a later choice."""
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app_streamlit
from app_streamlit import apply_click, resolve_typed
from conftest import ROOT
from grid_generator import GridMap
from pitchtwins import config, matches, views
from pitchtwins.store import load_store

APP = str(ROOT / "app_streamlit.py")


@pytest.fixture(scope="module")
def home(prepared_home, fixture_env, tmp_path_factory):
    """A private copy of the fixture, with features extracted."""
    folder = tmp_path_factory.mktemp("streamlit") / "home"
    shutil.copytree(prepared_home, folder)
    subprocess.run([sys.executable, str(ROOT / "extract_features.py")], env=fixture_env(folder),
                   cwd=folder, check=True, capture_output=True)
    subprocess.run([sys.executable, str(ROOT / "match_level.py"), "--build"], env=fixture_env(folder),
                   cwd=folder, check=True, capture_output=True)
    return folder


@pytest.fixture
def app(home, monkeypatch):
    # config reads PITCHTWINS_HOME only at import, so point its paths at the fixture instead
    monkeypatch.setattr(config, "OUTPUT_DIR", home / "outputs")
    monkeypatch.setattr(config, "METADATA_PATH", home / "metadata.csv")
    st.cache_resource.clear()
    st.cache_data.clear()
    yield AppTest.from_file(APP, default_timeout=60)
    st.cache_resource.clear()
    st.cache_data.clear()


def ok(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def test_a_stale_click_never_overrides_the_select_box():
    grid = GridMap(np.array([[0, 1]]), 100, 80, (230, 130))
    left, top, *_ = grid.box(1)
    click = {"x": (left + 5) / 2, "y": (top + 5) / 2, "width": 115, "height": 65, "unix_time": 1}
    state = {"grid_click": click, "grid_map": grid, "player": 0}
    apply_click(state)
    assert state["player"] == 1
    state["player"] = 0  # chosen in the select box; the component still reports the old click
    apply_click(state)
    assert state["player"] == 0
    state["grid_click"] = {**click, "unix_time": 2}
    apply_click(state)
    assert state["player"] == 1


def test_a_click_on_a_gap_keeps_the_player():
    grid = GridMap(np.array([[0, 1]]), 100, 80, (230, 130))
    state = {"grid_click": {"x": 0, "y": 0, "width": 230, "height": 130, "unix_time": 1},
             "grid_map": grid, "player": 1}
    apply_click(state)
    assert state["player"] == 1 and state["gap"]


def test_every_method_and_arrangement(app):
    ok(app.run())
    player = len(app.selectbox(key="player").options) - 1
    ok(app.selectbox(key="player").set_value(player).run())
    for method in config.METHODS:
        ok(app.selectbox(key="method").set_value(method).run())
        assert app.slider(key="w").disabled == (method != "hybrid")
    for kind in config.ARRANGEMENTS:
        ok(app.selectbox(key="arrangement").set_value(kind).run())
        assert app.number_input(key="seed").disabled == (kind != "random")
    ok(app.slider(key="k").set_value(3).run())
    ok(app.toggle(key="highlight").set_value(False).run())
    assert app.session_state["player"] == player


def test_filters_hide_the_selected_player(app):
    ok(app.run())
    ok(app.multiselect(key="groups").set_value(["CB"]).run())
    store = load_store()
    shown = views.filter_items(store, groups=["CB"])
    hidden = next(i for i in range(len(store.meta)) if i not in shown)
    ok(app.selectbox(key="player").set_value(hidden).run())
    assert any("not in the filtered grid" in message.value for message in app.info)


def test_empty_filter_and_no_figures(app, monkeypatch):
    monkeypatch.setattr(views, "filter_items", lambda *args, **kwargs: [])
    monkeypatch.setattr(views, "findings", list)
    ok(app.run())
    assert "grid is empty" in app.warning[0].value
    assert any("No experiment figures" in message.value for message in app.info)
    ok(app.button[0].click().run())


def test_missing_cache_shows_the_commands(app, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "METADATA_PATH", tmp_path / "metadata.csv")
    app.run()
    assert not app.exception and app.error
    assert "extract_features.py" in app.code[0].value


def test_typed_text_finds_accented_names_or_keeps_the_player():
    class Names:
        def find(self, text):
            if text == "Suarez":
                return 2
            raise ValueError("ambiguous")

    state = {"player": "Suarez", "chosen": 0}
    resolve_typed(state, Names())
    assert state["player"] == 2 and state["typed"] is None
    state = {"player": "Alvaro", "chosen": 1}
    resolve_typed(state, Names())
    assert state["player"] == 1 and state["typed"] == "Alvaro"


def test_the_match_grid_has_its_own_click_state():
    grid = GridMap(np.array([[0, 1]]), 100, 80, (230, 130))
    left, top, *_ = grid.box(1)
    state = {"m_grid_click": {"x": left, "y": top, "width": 230, "height": 130, "unix_time": 1},
             "m_grid_map": grid, "m_selected": None, "player": 0}
    assert apply_click(state, "m_", "m_selected")
    assert state["m_selected"] == 1 and state["player"] == 0
    state["m_selected"] = 0
    assert not apply_click(state, "m_", "m_selected") and state["m_selected"] == 0


def test_a_click_closes_the_name_search(monkeypatch):
    grid = GridMap(np.array([[0, 1]]), 100, 80, (230, 130))
    left, top, *_ = grid.box(1)
    state = {"grid_click": {"x": left, "y": top, "width": 230, "height": 130, "unix_time": 1},
             "grid_map": grid, "player": 0, "typed": "Suarez"}
    monkeypatch.setattr(app_streamlit.st, "session_state", state)
    app_streamlit.on_grid_click()
    assert state["player"] == 1 and state["typed"] is None


def open_matches(app):
    app.run()
    app.session_state["tab"] = "Matches"
    return ok(app.run())


def test_match_level_is_loaded_only_when_its_tab_is_open(app, monkeypatch):
    def fail():
        raise AssertionError("loaded at start")

    monkeypatch.setattr(matches, "load_matches", fail)
    ok(app.run())


def test_matches_tab_arrangements_and_filters(app):
    open_matches(app)
    for kind in matches.ARRANGEMENTS:  # "similarity" has no selected item yet
        ok(app.selectbox(key="m_arrangement").set_value(kind).run())
    assert any("click a tile first" in message.value for message in app.info)
    app.session_state["m_selected"] = 3
    ok(app.run())
    assert any("similar player-matches" in heading.value for heading in app.subheader)
    ok(app.button(key="m_next").click().run())
    assert app.session_state["m_page"] == 2
    ok(app.multiselect(key="m_group").set_value(["GK"]).run())
    assert app.session_state["m_page"] == 1
    assert any("goalkeepers included" in caption.value for caption in app.caption)


def test_empty_match_filter(app, monkeypatch):
    monkeypatch.setattr(matches, "select", lambda *args: [])
    open_matches(app)
    assert any("passes these filters" in message.value for message in app.warning)
    ok(app.button(key="m_clear").click().run())


def test_missing_match_cache_shows_the_command(app, monkeypatch):
    monkeypatch.setattr(matches, "load_matches", lambda: None)
    open_matches(app)
    assert any("match_level.py --build" in code.value for code in app.code)


def test_server_answers(home, fixture_env, tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with open(tmp_path / "server.log", "w") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", APP, "--server.headless", "true",
             "--server.address", "127.0.0.1", "--server.port", str(port)],
            env=fixture_env(home), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    try:
        status = None
        for _ in range(100):
            try:
                status = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).status
                break
            except OSError:
                assert server.poll() is None, (tmp_path / "server.log").read_text()
                time.sleep(0.2)
        assert status == 200
    finally:
        server.terminate()
        server.wait(timeout=10)
