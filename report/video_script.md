# Pitch Twins: video script (about 3 minutes)

**DRAFT. Put this into your own words before recording.** Say only what you understand and have checked.

<img src="../assets/logo.png" alt="StatsBomb logo" width="240">

Numbers come from `assets/results_summary.json` and `assets/results_matches.json`; twin names come from `python main.py similar`. Spoken words fit about 140 words per minute.

## Script

### 1. The question (0:00 to 0:20)

**Show:** Gradio, `Explore` tab, the title, the one-line subtitle and the StatsBomb logo at the bottom of the page. Scroll down to the logo, then back up.

**Say:**

> If we turn each footballer's season into a picture of where they played, do we find the same twins as ordinary statistics do? And where the two disagree, why? This is Pitch Twins.

### 2. Data to image (0:20 to 0:50)

**Show:** Lionel Messi is selected when the app opens. Scroll to the large heatmaps below the grid, point at touches, passes and shots, then at the radar card.

**Say:**

> The data is StatsBomb's La Liga 2015/16: three hundred and eighty matches. I keep three hundred and twenty outfield players with at least nine hundred minutes. Every touch, pass and shot has a pitch position, so each season becomes three small heatmaps, always attacking left to right. The radar card shows the ordinary statistics.

### 3. Grid arrangements (0:50 to 1:30)

**Show:** In `Arrange tiles by`, choose in turn `Original order (team, name)`, `Random order`, `Similarity ranking`, `Similarity map (from heatmap image features)`. Then open the `Matches` tab for a few seconds. Return to `Explore`.

**Say:**

> Each tile is one player, and the border colour is the position. Ordered by team and name, or at random, the grid tells us very little. Similarity ranking puts Messi first, then the closest players. The similarity map places alike heatmaps together, and position groups appear, although position was never an input. The Matches tab does the same for single games: over ten thousand player-match items.

### 4. Click and retrieve in both apps (1:30 to 2:10)

**Show:**
1. Gradio: on the similarity map, click the highlighted tile of Iago Aspas (Messi's first image twin).
2. Choose `Lionel Messi` again in `Player (type a name and press Enter; accents optional, or click a tile)`, then open the `Compare` tab.
3. Streamlit: in `Player (type to search, accents optional)` choose Sergio Busquets. Set `Twin method` to `Per-90 statistics` and point at the twin list.

**Say:**

> Messi's image twins include Iago Aspas, Roberto Soldado and Gareth Bale. Clicking a tile, here Aspas, selects that player and lights up their twins. The Compare tab puts image twins beside statistic twins and marks the shared ones. The Streamlit app does the same. Here, Busquets' closest match on statistics is Tiago of Atlético Madrid.

### 5. Two findings (2:10 to 2:50)

**Show:** Gradio, `Findings` tab. Scroll to `Why shot maps are weak`, then to `Where image and statistics disagree`.

**Say:**

> First finding: more detail made it worse. Splitting each season in half, touch maps find the same player in the top ten eighty-six percent of the time. Adding passes and shots drops that to sixty-seven. Shot maps are very sparse. Second: pictures and statistics disagree. Forty-two players share none of their ten nearest neighbours. Image twins play in the same places; statistic twins do similar things.

### 6. Limits and credit (2:50 to 3:00)

**Show:** The StatsBomb logo full screen (`assets/logo.png`).

**Say:**

> One league, one season, and only on-ball actions. Data from StatsBomb Open Data. Thank you.

## Recording checklist

- [ ] Data and features built (the four commands in the README).
- [ ] Both apps running: `python app_gradio.py` and `streamlit run app_streamlit.py`.
- [ ] Open the `Matches` tab in Gradio once before recording, so it is already loaded.
- [ ] Reload both apps so Messi is selected and the arrangement is the similarity map.
- [ ] Rehearse the clicks, check that the labels above still match, and time it.
- [ ] Window zoomed so tile names and captions are readable; notifications off; no private tabs visible.
- [ ] StatsBomb logo visible on screen.
- [ ] Upload to YouTube (public or unlisted), test the link signed out, and add it to the README and the report.
