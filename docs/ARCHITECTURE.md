# Architecture

Raw JSON is parsed **once** into small tables. Everything else (season features, split halves,
ablations, match-level items) is derived from those tables. Apps only read cached files.

```
prepare_dataset.py   -> data/ (raw JSON)  -> outputs/events.parquet, appearances.parquet,
                                             position_minutes.parquet, metadata.csv
extract_features.py  -> outputs/features.npz, embeddings.npy, stats.csv, split_half.npz, map_xy.npy, thumbs/
visual_analysis.py   -> outputs/results/*.json|csv, assets/figures/*.png, assets/results_summary.json
match_level.py       -> outputs/matches/, assets/results_matches.json, assets/figures/fig8*.png
grid_generator.py    -> composite grid image + pixel->player map
main.py / app_gradio.py / app_streamlit.py  -> read the cache through pitchtwins.store
```

`PITCHTWINS_HOME` (environment variable) moves `data/`, `outputs/` and `metadata.csv` to another folder.
Tests use it to run on a synthetic fixture. Default: the repository root.

## Cached tables

- `events.parquet`: one row per event with a player and a location, for touch types + Pressure.
  `match_id, player_id, team_id, type, period, x, y` (clipped to 0..120, 0..80), `end_x, end_y`
  (passes and carries, else NaN), `length` (passes), `completed, cross, key_pass, penalty` (bool), `xg`.
- `appearances.parquet`: one row per player per match with minutes > 0.
  `match_id, match_date, player_id, player_name, nickname, team_id, team, minutes`.
- `position_minutes.parquet`: `match_id, player_id, position, group, minutes`.
- `metadata.csv`: one row per main-set player (outfield, >= 900 min), sorted by team then name. The row number is
  the item index used everywhere. `item_id` (`LL1516-<player_id>`), `player_id, name` (nickname or full name),
  `full_name, team` (most minutes), `teams` (all, "; " separated), `position, group, minutes, appearances`.

## Package `pitchtwins/`

| Module | Contents |
|---|---|
| `config.py` | paths, constants (grid 24x16, sigma 1, touch types, position groups and colours, theme) |
| `data.py` | download, parse, minutes, tables, metadata |
| `features.py` | `count_grids(events, ids, nx=24, ny=16)` -> `(n, 3, ny, nx)` raw counts, channels touches/passes/shots; `image_features(counts, sigma=1, channels=(0,1,2))` -> `(n, d)`; `stats_table(events, appearances, ids)` -> per-90 DataFrame; `zscore`; `percentiles`; `hog_features(counts)` |
| `similarity.py` | `cosine_sim(A, B)`, `neg_euclidean(A, B)`, `hybrid(sim_img, sim_stats, w)` (row-wise standardise, exclude self), `top_k(row, k, exclude)`; every similarity is "higher = more alike" |
| `evaluate.py` | `position_agreement(sim, groups, k=10)`, `split_half(sim_ab)` -> top1, top10, `overlap_at_k(sim1, sim2, k=10)` per player, chance levels |
| `store.py` | `load_store()` -> `Store(meta, counts, stats, stats_z, stats_pct, sims, map_xy)`; `store.sim(method, w=0.5)` -> `(n, n)`; `store.twins(idx, method, k=8, w=0.5)` -> DataFrame `idx, name, team, group, score`; `store.find(name)` -> index, accent-insensitive |
| `arrange.py` | `layout(store, kind, method, selected, seed, w, subset)` -> 2D int array of item indices, `-1` = empty; `adjacency_score(layout, sim)` |
| `render.py` | heatmap thumbnails and large view, radar card, theme helpers |
| `views.py` | what both apps show: filters, grid with twins, key statistics, comparison, findings |
| `experiments.py` | the calculations behind `visual_analysis.py` |
| `matches.py` | the match level: one item per player per match, pages, search |

Methods: `image` (3 channels), `touches` (1 channel), `stats` (z-scored, Euclidean), `hybrid`, `hog`.
Arrangements: `original`, `random`, `similarity` (zigzag from the selected player), `map` (2D projection assigned to cells).

Rendering rule: attack left to right, small `y` (the attacker's left) at the **top**, same colour scale rule for all tiles.
