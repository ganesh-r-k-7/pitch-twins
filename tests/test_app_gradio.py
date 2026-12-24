"""The Gradio app: it builds, it starts, and a click finds the right player."""
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

import gradio as gr
import pandas as pd
import pytest

import app_gradio
from conftest import ROOT
from grid_generator import build_grid
from test_arrange import fake_store
from pitchtwins import arrange, config


def test_click_maps_a_pixel_to_the_right_player(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)  # no thumbnails: drawn from counts
    store = fake_store()
    _, grid_map = build_grid(store, arrange.layout(store, "random", seed=3))
    for idx in (0, 13, 46):
        left, top, right, bottom = grid_map.box(idx)
        point = [(left + right) // 2, (top + bottom) // 2]  # natural pixels, as Gradio sends them
        assert app_gradio.clicked_player(grid_map, point, current=5) == idx
    assert app_gradio.clicked_player(grid_map, [0, 0], current=5) == 5  # margin
    assert app_gradio.clicked_player(None, [50, 50], current=5) == 5


def test_missing_cache_still_builds(monkeypatch):
    def missing():
        raise FileNotFoundError("Cache is missing: run python prepare_dataset.py")

    monkeypatch.setattr(app_gradio, "load_store", missing)
    demo = app_gradio.build()
    codes = [block.value for block in demo.blocks.values() if isinstance(block, gr.Code)]
    assert "prepare_dataset.py" in str(codes)


def test_app_starts_and_answers(prepared_home, fixture_env, tmp_path):
    """A subprocess, because config reads PITCHTWINS_HOME only at import."""
    home = tmp_path / "home"
    shutil.copytree(prepared_home, home)
    env = fixture_env(home)
    subprocess.run([sys.executable, str(ROOT / "extract_features.py")], env=env, cwd=home,
                   check=True, capture_output=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = tmp_path / "server.log"
    with log.open("w") as out:
        server = subprocess.Popen([sys.executable, str(ROOT / "app_gradio.py"), "--port", str(port)],
                                  env=env, cwd=home, stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            assert server.poll() is None, log.read_text()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as reply:
                    assert reply.status == 200
                break
            except OSError:
                time.sleep(0.5)
        else:
            pytest.fail("no answer: " + log.read_text())
    finally:
        server.terminate()
        server.wait(timeout=20)
    assert "Traceback" not in log.read_text()


def test_findings_tab_copes_without_figures(monkeypatch):
    monkeypatch.setattr(app_gradio.views, "findings", list)
    with gr.Blocks() as demo:
        app_gradio.findings_tab()
    texts = [str(block.value) for block in demo.blocks.values() if isinstance(block, gr.Markdown)]
    assert "No figures yet" in "".join(texts)


def test_typed_names_ignore_accents():
    names = ["Luis Suárez", "Denis Suárez", "Álvaro González", "Lionel Messi"]
    labels = [f"{n} (Team)" for n in names]
    assert app_gradio.search("suarez", names, labels) == [0, 1]
    assert app_gradio.search("ALVARO", names, labels) == [2]
    assert app_gradio.search("Lionel Messi (Team)", names, labels) == [3]
    assert app_gradio.search("nobody", names, labels) == []
    assert app_gradio.search("  ", names, labels) == []


def test_matches_page_click_filter_and_twins(prepared_home, fixture_env, tmp_path):
    """Runs in a subprocess on the fixture: build the match cache, then drive match_part."""
    home = tmp_path / "home"
    shutil.copytree(prepared_home, home)
    code = """
import app_gradio as a
from pitchtwins import matches
matches.build()
ms = a.match_store()
start = {"page": 0, "selected": None, "map": None}
state, summary, grid, page, *_ = a.match_part(ms, start, "similarity", 0, 0, "", [], 3)
assert "Click a tile first" in summary and "includes goalkeepers" in summary and page == 1
box = state["map"].box(5)
idx = a.clicked_player(state["map"], [box[0] + 5, box[1] + 5], None)
assert idx == 5
state, *_, table = a.match_part(ms, {**state, "selected": idx}, "similarity", 0, 0, "", [], 3)
assert table.count("<tr>") == 4 and state["map"].layout[0, 0] == 5
state, summary, grid, page, *_ = a.match_part(ms, {**state, "page": 999}, "random", 1, 0, "", ["GK"], 3)
assert set(ms.items.group.iloc[state["map"].layout[state["map"].layout >= 0]]) == {"GK"}
assert state["player"] == 0
state, summary, grid, *_ = a.match_part(ms, state, "original", 0, -1, "", [], 3)
assert "No player-match" in summary and grid["visible"] is False
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=home, capture_output=True, text=True,
                          env={**fixture_env(home), "PYTHONPATH": str(ROOT)})
    assert done.returncode == 0, done.stderr


def test_enter_does_not_take_the_first_of_several_matches():
    """ON_LOAD alone, on a stand-in page: two matches leave the box, one is picked as usual."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except sync_api.Error:
            pytest.skip("Chrome is not installed")
        page = browser.new_page()
        for options, reaches_gradio in ((2, False), (1, True)):
            page.set_content('<div class="player-box"><input role="combobox"></div>'
                             + '<div role="option">x</div>' * options)
            page.evaluate(f"({app_gradio.ON_LOAD})()")
            page.evaluate("""document.querySelector('input').addEventListener(
                'keydown', (e) => { if (e.key === 'Enter') window.picked = true })""")
            page.locator("input").press_sequentially("suarez")
            page.keyboard.press("Enter")
            assert bool(page.evaluate("window.picked")) == reaches_gradio
            assert page.evaluate("document.activeElement.tagName === 'INPUT'") == reaches_gradio
            page.evaluate("window.picked = false")
        browser.close()


def test_statistic_twins_show_a_positive_distance(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    store = fake_store()
    twins = pd.DataFrame([{"idx": 1, "name": "A", "team": "B", "group": "CB", "score": -3.239}])
    table = app_gradio.twin_table(store, twins, "t", distance=True)
    assert "Distance" in table and ">3.24<" in table and "-3.2" not in table
    assert ">-3.239<" in app_gradio.twin_table(store, twins, "t")
