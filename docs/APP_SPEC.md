# What both apps offer

Same capabilities in Gradio and Streamlit; the layout may differ. All logic comes from
`pitchtwins.views`, `pitchtwins.store`, `pitchtwins.render` and `grid_generator`; nothing is recomputed from events.

- **Explore tab**: the grid (`views.grid_view`). Controls: player search/select (`store.labels()`), method, hybrid
  weight (used by hybrid only), number of twins k, arrangement, random seed (used by random only), team filter,
  position filter, highlight on/off. Clicking a tile selects that player; the select box is the fallback.
  Beside or below: large heatmap (`render.heatmap_figure`), radar card (`render.radar_card`), name, team(s),
  position, minutes, appearances, key statistics (`views.key_stats`), top-k twins with scores.
- **Compare tab**: image twins and statistic twins side by side (`views.compare`), overlap clearly marked, not by colour alone.
- **Matches tab**: 10,324 player-matches from `pitchtwins.matches`, 100 or more per page, with filters; click one for its heatmap and
  the most similar player-matches.
- **Findings tab**: `views.findings()`: each experiment figure with title and one-line caption.
- **About / footer**: one-paragraph question and method, StatsBomb logo (`assets/logo.png`) and credit, research and educational use only.

States to handle: cache missing (show the commands to run), empty filter result, selected player hidden by the filter,
click on a gap between tiles.
