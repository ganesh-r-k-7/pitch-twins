# Pitch Twins

**If we turn each footballer's season into a picture of where they played, do we find the same "twins" as we do with ordinary statistics? Where the two disagree, why?**

A visual explorer of La Liga 2015/16. Each player-season becomes a pitch heatmap of touches, passes and shots. You can arrange the heatmaps in a grid, click one, find the most similar players, and compare that answer with per-90 statistics. It runs as a command line tool, a Gradio app and a Streamlit app, all sharing one Python package (`pitchtwins/`).

<p><img src="assets/logo.png" alt="StatsBomb logo" width="240"><br>
Data: StatsBomb Open Data. Research and educational use only.</p>

## Student details

| | |
|---|---|
| Name | TO FILL |
| Student ID | TO FILL |
| Course | Visual AI, Visual Intelligence Studio mini project |
| Project video (YouTube, about 3 minutes) | https://youtu.be/LWb71BwS6RM |

**Report:** [report/report.pdf](report/report.pdf) (source: [report/report.typ](report/report.typ))

## Screenshots

![Walkthrough of the app](assets/screenshots/demo.gif)

| Gradio | Streamlit |
|---|---|
| ![Gradio similarity map](assets/screenshots/gradio_map.png) | ![Streamlit similarity map](assets/screenshots/streamlit_map.png) |
| ![Gradio similarity ranking](assets/screenshots/gradio_similarity.png) | ![Streamlit similarity ranking](assets/screenshots/streamlit_similarity.png) |
| ![Gradio compare tab](assets/screenshots/gradio_compare.png) | ![Streamlit compare tab](assets/screenshots/streamlit_compare.png) |
| ![Gradio matches tab](assets/screenshots/gradio_matches.png) | ![Streamlit matches tab](assets/screenshots/streamlit_matches.png) |
| ![Gradio findings tab](assets/screenshots/gradio_findings.png) | ![Streamlit findings tab](assets/screenshots/streamlit_findings.png) |

## Main findings

Main set: 320 outfield players with at least 900 minutes. "Top 1" and "top 10" come from a split-half test: each player's matches are split into two halves, and one half has to find the same player's other half.

- **Where a player touches the ball identifies them well.** Touch maps alone rank the right player first 52.2% of the time and in the top 10 86.2% of the time (chance 0.3% and 3.1%). Statistics score 38.8% and 80.9%. ([results_summary.json](assets/results_summary.json), `exp1`)
- **Adding shot maps hurts.** Top 10 falls from 86.2% (touches) to 67.2% (touches, passes and shots). Shot maps are sparse: cutting each player's touches to their number of shots also retrieves poorly (22.3%, against 30.3% for shot origins). ([results_summary.json](assets/results_summary.json), `exp2`)
- **Pictures and statistics see different things.** Their 10 nearest neighbours overlap by 18.2% on average, and 42 of 320 players share none. Image twins play on the same side 85.4% of the time, statistic twins 49.0%. ([results_summary.json](assets/results_summary.json), `exp6`)
- **Statistics pick more team mates.** Among neighbours of the same position group, team mates make up 6.3% with statistics and 3.9% with touch maps (chance 3.7%). ([results_summary.json](assets/results_summary.json), `exp1.team_effect`)
- **One match is a noisy picture.** With each outfield map cut to 50 touches, the nearest map from another match belongs to the same player only 4.8% of the time (chance 0.3%). ([results_matches.json](assets/results_matches.json), `retrieval`)

![Why shot maps are weak](assets/figures/fig2b_shot_test.png)

## Dataset

| | |
|---|---|
| Name | StatsBomb Open Data |
| Source | https://github.com/hudl/open-data |
| Subset | La Liga (competition 11), season 2015/16 (season 27): 380 matches |
| Version | The `master` branch, downloaded on 22 December 2026 (not pinned to a commit) |
| Files used | `data/matches/11/27.json`, `data/events/<match_id>.json`, `data/lineups/<match_id>.json` |
| Field documentation | https://github.com/hudl/open-data/tree/master/doc |
| Items | 320 player-seasons; 10,324 player-matches including goalkeepers (9,554 outfield) with at least 10 touches |

### Preprocessing

`prepare_dataset.py` parses the raw JSON once into small tables; everything else is derived from them.

- Minutes come from the lineup intervals, cut at red cards and substitutions where the lineup leaves them open.
- A player's position is the one with the most minutes, mapped to a group (GK, CB, FB, DM, CM, W, ST).
- The main set keeps outfield players with at least 900 minutes.
- Locations are clipped to the 120 x 80 pitch; every team attacks left to right.
- Each item has a stable ID, `LL1516-<player_id>`.

### Licence and attribution

Data provided by **StatsBomb**, under the [StatsBomb Public Data User Agreement](https://github.com/hudl/open-data/blob/master/LICENSE.pdf). The logo above is StatsBomb's.

**The data is not included in this repository.** The agreement does not allow passing it on, so `data/`, `outputs/` and `metadata.csv` are git-ignored and you build them locally. StatsBomb asks users to register at https://www.statsbomb.com/resource-centre. Use it for research and education only, not commercially.

## Setup

You need **Python 3.12** (tested with 3.12.16), an internet connection for the first download, and about 2.5 GB of free disk (data about 1.1 GB, the virtual environment about 1 GB). Package versions are pinned in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/ganesh-r-k-7/pitch-twins.git pitch-twins
cd pitch-twins
```

macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If your Linux does not offer Python 3.12 (newer Ubuntu releases), install [uv](https://docs.astral.sh/uv/) and use it instead:

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Windows (PowerShell). Set `PYTHONUTF8` in every new window, or `visual_analysis.py` can fail with a `UnicodeEncodeError` on player names:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
$env:PYTHONUTF8=1
pip install -r requirements.txt
```

## Build the data and features

Run these four commands in order, from the project folder, with the virtual environment active.

```bash
python prepare_dataset.py    # download (about 1.1 GB) and build tables and metadata.csv
python extract_features.py   # heatmaps, statistics, similarity, thumbnails, evaluation table
python visual_analysis.py    # experiments and figures
python match_level.py        # player-match items and the consistency experiment
```

| Step | Time on the development Mac |
|---|---|
| Download | Depends on your connection; about 30 s was measured on a fast one with 12 parallel requests |
| `prepare_dataset.py`, files already downloaded | about 5 s |
| `extract_features.py` | about 30 s |
| `visual_analysis.py` | about 5 s |
| `match_level.py` | about 35 s |

The download retries failures and skips files already present, so you can re-run it after an interruption. `python prepare_dataset.py --limit 5` is a quick download test, but it replaces the tables with ones for those 5 matches; run the full command again afterwards. More in [data/README.md](data/README.md).

## Run: native Python

```bash
python main.py list --team Barcelona
python main.py similar --player "Lionel Messi" --method image --k 8 --save twins.png
python main.py similar --player Busquets --method stats --k 5
python main.py grid --arrangement map --save map.png
python main.py evaluate
python grid_generator.py     # all four arrangements into outputs/grids/
```

Methods: `image`, `touches`, `stats`, `hybrid`, `hog`. Arrangements: `original`, `random`, `similarity` (needs `--player`), `map`. Run `python main.py similar --help` for all options.

Real output:

```text
$ python main.py similar --player "Lionel Messi" --method image --k 8 --save twins.png
Lionel Messi: Barcelona · Right Wing · 2,830 minutes
Method: Heatmap image (3 channels)

  #  player                         team                     pos     cosine
  1  Iago Aspas                     Celta Vigo               ST       0.957
  2  Roberto Soldado                Villarreal               ST       0.949
  3  Gareth Bale                    Real Madrid              W        0.947
  4  Fabián Orellana                Celta Vigo               W        0.944
  5  Miguel Ángel Guerrero          Sporting Gijón           ST       0.943
  6  Juanpi                         Málaga                   W        0.942
  7  Lucas Pérez                    RC Deportivo La Coruña   ST       0.941
  8  Antoine Griezmann              Atlético Madrid          ST       0.941
Saved twins.png
```

```text
$ python main.py similar --player Busquets --method stats --k 5
Sergio Busquets: Barcelona · Center Defensive Midfield · 3,005 minutes
Method: Per-90 statistics

  #  player                         team                     pos   distance
  1  Tiago                          Atlético Madrid          DM       2.657
  2  Vicente Gómez                  Las Palmas               DM       2.732
  3  Marcelo Díaz                   Celta Vigo               DM       2.830
  4  Gabi                           Atlético Madrid          DM       3.152
  5  Ivan Rakitić                   Barcelona                CM       3.212
```

```text
$ python main.py evaluate
320 players

method          pos@10    top1   top10
image            78.2%   30.9%   67.2%
touches          82.7%   52.2%   86.2%
hog              80.5%   27.5%   75.9%
stats            76.8%   38.8%   80.9%
stats_cosine     75.9%   39.4%   76.9%
hybrid           79.8%   51.9%   87.5%
chance           17.4%    0.3%    3.1%

Neighbour overlap@10, image vs statistics: 18.2% (42 players share none)
```

## Run: Gradio

```bash
python app_gradio.py
```

Open http://127.0.0.1:7860. Use `--port` to change the port.

## Run: Streamlit

```bash
streamlit run app_streamlit.py
```

Open http://127.0.0.1:8501. `.streamlit/config.toml` keeps the app on your own computer and off the network.

## What the apps do

Both apps offer the same things and only read cached files, so build the data first.

| Tab | Contents |
|---|---|
| Explore | Grid of touch heatmaps with position-colour borders. Click a tile or search by name. Large heatmaps, radar card, key statistics and top twins. Choose the method, number of twins and arrangement; filter by team and position; highlight twins |
| Compare | Image twins and statistic twins side by side, with shared players marked |
| Matches | Every player-match as a tile, with pages and filters. Click one to find similar player-matches |
| Findings | The experiment figures with captions |
| About | The question and method |

## How it works

### Feature extraction

- **Pitch image.** Events are counted on a 24 x 16 grid in three channels: touches, pass origins and shot origins (penalties left out of shots). Each channel is blurred (Gaussian, sigma 1 cell), divided by its sum, square-rooted and scaled to unit length. Attack is always left to right.
- **Statistics.** 17 per-90 counts (such as progressive passes, carries, non-penalty xG, pressures) and pass completion.
- **Extra feature.** HOG (histogram of oriented gradients) of the touches heatmap.

### Similarity

| Method | Measure |
|---|---|
| `image` (3 channels), `touches`, `hog` | cosine similarity |
| `stats` | Euclidean distance on z-scored statistics |
| `hybrid` | standardised image and statistics similarities, added with a weight (default 0.5) |

Every method is judged by position agreement@10 (partly circular for heatmaps, since position is mostly location) and by split-half retrieval.

### Grid arrangements

| Arrangement | Order | Adjacent similarity |
|---|---|---|
| Original | team, then name | 0.738 |
| Random | seeded shuffle (score for seed 0) | 0.743 |
| Similarity ranking | selected player first, then a zigzag by similarity (score from Messi) | 0.818 |
| Similarity map | t-SNE of the image features, one grid cell per player | 0.937 |

"Adjacent similarity" is the mean image similarity of touching tiles, printed by `python grid_generator.py`. The map is built from the same features, so its high score is partly by construction.

## Repository structure

```text
pitch-twins/
├── pitchtwins/          core package: data, features, similarity, evaluation, arrangements, rendering
├── prepare_dataset.py   download and tables
├── extract_features.py  features and evaluation
├── visual_analysis.py   experiments and figures
├── match_level.py       player-match items and consistency
├── grid_generator.py    grid images and click mapping
├── main.py              command line
├── app_gradio.py
├── app_streamlit.py
├── tests/
├── assets/              logo, figures, screenshots, result JSON files
├── data/                git-ignored; see data/README.md
├── outputs/             git-ignored caches (created by the scripts)
├── metadata.csv         git-ignored; created by prepare_dataset.py
├── report/              report source and PDF, video script
├── docs/                architecture and app notes
├── requirements.txt
└── DECISIONS.md         choices made and why
```

The assignment's example layout includes `embeddings.npy` and `metadata.csv`. Both are derived from StatsBomb data, so they are built locally (`outputs/embeddings.npy`, `metadata.csv`) and not committed.

## Tests

```bash
python -m pytest -q
```

The tests use a small synthetic fixture.

## Limitations

- One league, one season. The results may not hold elsewhere.
- Event data records on-ball actions only; off-ball movement is missing.
- Team style and possession affect both methods.
- The position test is partly circular for heatmaps.
- The 900-minute cut-off removes players with short seasons.
- A player gets one position group: the one with the most minutes.
- One known error: one player in one match is about 1.9 minutes too high (see [DECISIONS.md](DECISIONS.md)).
- All findings are descriptive, not causal.

## AI disclosure

| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (claude.ai chat) | Helped write the project plan and prototype reference numbers, tested the project, helped with setup errors, and drafted the video script, submission notes and README updates | TO FILL |
| Claude Code: an Opus 5.6 orchestrator with Sonnet 5.6 subagents | Wrote the code, ran the experiments, made the figures, and drafted this README, the report and the video script | TO FILL |

Checks run by the AI itself, not by the student: automated tests on a synthetic fixture, a second calculation of playing minutes, and comparison with the prototype numbers.

## Collaboration disclosure

- **Collaborators:** TO FILL (names and disciplines)
- **Nature of collaboration:** TO FILL
- **My individual contribution:** TO FILL
