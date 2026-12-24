"""Numbers the report needs that are not in assets/*.json. Run from the project root:
.venv/bin/python report/facts.py   (needs the local cache in outputs/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pitchtwins import arrange, config  # noqa: E402
from pitchtwins.store import load_store  # noqa: E402

SEEDS = 100
store = load_store()
sim = store.sim("image")
messi = store.find("Lionel Messi")


def score(kind, **kw):
    return arrange.adjacency_score(arrange.layout(store, kind, selected=messi, **kw), sim)


appearances = pd.read_parquet(config.APPEARANCES_PATH)
evaluation = json.loads((config.OUTPUT_DIR / "results" / "evaluation.json").read_text())
facts = {
    "players": len(store.meta),
    "matches": int(appearances["match_id"].nunique()),
    "appearances": len(appearances),
    "events": len(pd.read_parquet(config.EVENTS_PATH, columns=["match_id"])),
    "min_minutes": config.MIN_MINUTES,
    "grid": [config.GRID_NX, config.GRID_NY],
    "sigma": config.SIGMA,
    "adjacency": {"original": score("original"),
                  "random": float(np.mean([score("random", seed=s) for s in range(SEEDS)])),
                  "similarity": score("similarity"), "map": score("map")},
    "random_seeds": SEEDS,
    "map": evaluation["map"],
}
assert facts["players"] == 320 and facts["matches"] == 380
(ROOT / "report" / "facts.json").write_text(json.dumps(facts, indent=2))
print(json.dumps(facts))
