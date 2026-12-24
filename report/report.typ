// Compile from the project root:
//   typst compile --root . report/report.typ report/report.pdf
// Result numbers are read from assets/*.json and report/facts.json
// (regenerate the latter with: .venv/bin/python report/facts.py).

#let R = json("../assets/results_summary.json")
#let M = json("../assets/results_matches.json")
#let F = json("facts.json")

// Constants that no JSON file holds. Source: DECISIONS.md.
#let minutes-error = (extra: 1.9, agree: 10549, total: 10550)
#let prototype-gap = 2.2 // largest gap to the planning prototype, percentage points

// ---------- number helpers ----------
#let dec(x, d: 1) = {
  let k = calc.pow(10, d)
  // an exact half goes to the even digit, as in Python, so 86.25 is 86.2 here and in the apps
  let raw = calc.abs(x) * k
  let n = calc.floor(raw)
  let rest = raw - n
  if rest > 0.5 + 1e-9 or (calc.abs(rest - 0.5) <= 1e-9 and calc.odd(n)) { n += 1 }
  let whole = str(int(calc.quo(n, k)))
  let frac = str(int(calc.rem(n, k)))
  let sign = if x < 0 and n != 0 { "−" } else { "" }
  if d == 0 { sign + whole } else { sign + whole + "." + "0" * (d - frac.len()) + frac }
}
#let pc(x, d: 1) = dec(100 * x, d: d) + "%"
#let pts(x) = dec(100 * x) // difference in percentage points
#let ci(e) = [#pts(e.diff) points (95% interval #pts(e.low) to #pts(e.high))]
#let num(n) = {
  let s = str(int(n))
  if s.len() > 3 { num(int(s.slice(0, s.len() - 3))) + "," + s.slice(s.len() - 3) } else { s }
}

#let X = R.exp1
#let m = X.methods
#let B = X.bootstrap
#let S = R.exp2.shot_test
#let mir = R.exp4.results.touches
#let six = R.exp6
#let why = six.why_they_differ
#let outfield10 = M.filter_counts.find(r => r.min_touches == M.min_touches).outfield
#let grid-wins = R.exp3.filter(a => a.features == "touches only").filter(a => {
  let b = R.exp3.find(b => b.features == "3 channels" and b.grid == a.grid and b.sigma_cells == a.sigma_cells)
  a.top10 > b.top10
}).len()

// ---------- style ----------
#let ink = rgb("#0e1217")
#let accent = rgb("#0b6394")
#let soft = rgb("#eef3f7")

#set document(title: "Pitch Twins: Visual Data Exploration Report")
#set page(paper: "a4", margin: (x: 1.8cm, top: 1.6cm, bottom: 1.7cm),
  footer: context [#set text(8pt, fill: luma(100))
    Pitch Twins · Data: StatsBomb Open Data #h(1fr) #counter(page).display()])
#set text(font: ("Avenir Next", "Libertinus Serif"), size: 10pt, lang: "en", fill: ink)
#set par(justify: false, leading: 0.6em, spacing: 0.85em)
#set list(indent: 0.3em, spacing: 0.6em)
#show heading: set block(sticky: true)
#show heading.where(level: 1): it => block(above: 1.3em, below: 0.75em, width: 100%,
  stroke: (bottom: 0.8pt + accent), inset: (bottom: 4pt), text(13pt, fill: accent, it.body))
#show heading.where(level: 2): it => block(above: 1em, below: 0.6em, text(11pt, it.body))
#set figure(gap: 0.6em)
#show figure.caption: it => block(width: 92%, text(8.5pt, fill: luma(70), it))
#set table(stroke: none, inset: (x: 5pt, y: 3.2pt))

#let fill-in = box(fill: rgb("#ffe08a"), stroke: 0.8pt + rgb("#b45309"), inset: (x: 3pt),
  outset: (y: 2pt), radius: 2pt, text(8.5pt, weight: "bold", fill: rgb("#7c2d12"))[TO FILL])
#let draft = block(fill: rgb("#fff1d6"), stroke: (left: 3pt + rgb("#b45309")), inset: (x: 8pt, y: 5pt),
  width: 100%, below: 0.7em, sticky: true,
  text(9pt, weight: "bold", fill: rgb("#7c2d12"))[DRAFT: to be rewritten in my own words])

// Show the region (x, y, w, h), in source pixels, of an image that is iw pixels wide.
#let crop(path, iw, ih, x, y, w, h, width) = {
  layout(size => {
    let full = if type(width) == ratio { width * size.width } else { width }
    let s = full / w
    box(clip: true, width: full, height: h * s, radius: 3pt,
      place(top + left, dx: -x * s, dy: -y * s, image(path, width: iw * s, height: ih * s)))
  })
}

// ---------- title ----------
#block(fill: ink, inset: 14pt, radius: 5pt, width: 100%)[
  #set text(fill: white)
  #grid(columns: (1fr, auto), align: (left + horizon, right + horizon), column-gutter: 12pt,
    [#text(22pt, weight: "bold")[Pitch Twins] \
     #text(10.5pt)[Which footballers use the pitch in the same way? \ La Liga 2015/16 · Visual Data Exploration Report]],
    box(fill: white, inset: 6pt, radius: 3pt, image("../assets/logo_statsbomb_original.png", width: 3.6cm)))
]
#text(9pt)[Student: #fill-in #h(1em) ID: #fill-in #h(1em) Video (YouTube): #fill-in #h(1em) Code (GitHub): #fill-in]

= Introduction and motivation
A table of season statistics says how often a player did something. It says little about where.
This project turns each player-season into a picture of the pitch and asks one question:
*if we compare these pictures, do we find the same "twins" as with ordinary statistics, and where the two
disagree, why?* Football is a good test case. Position on the pitch has a clear meaning, the results can be
checked against known roles, and the data are not images to begin with, so the visual representation has to be built.

= Dataset and preprocessing
*Source and licence.* StatsBomb Open Data @statsbomb, La Liga 2015/16: #num(F.matches) matches,
#num(F.events) on-ball events and pressures with a player and a location. The data are free for research under the
StatsBomb Public Data User Agreement. It requires the StatsBomb logo on published analysis and forbids
passing the data on. So the repository holds download code, not data.

*Items.* One item is one player-season. The main set is #num(F.players) outfield players with at least
#num(F.min_minutes) minutes. Each has a stable ID (`LL1516-<player_id>`), name, team, position, position group
(centre back, full back, defensive midfield, centre midfield, winger, striker), minutes and appearances.

*Preparation.* Raw JSON is parsed once into small tables; everything else is derived from them.
- Minutes come from the lineup intervals. Some stay open after a red card or substitution, so they are cut
  at that event.
- One known error remains: one player in one match is about #dec(minutes-error.extra) minutes too high.
  A separate recomputation from events agrees on #num(minutes-error.agree) of #num(minutes-error.total) appearances.
- A player's position is the one with the most minutes. Goalkeepers are left out of the main set.
- Coordinates are on a 120 × 80 pitch, always attacking left to right. Penalties are left out of shot features.

= Visualisation and methods
*Pitch image.* Events are counted on a #F.grid.at(0) × #F.grid.at(1) grid in three channels: touches, pass origins
and shot origins. Each channel is blurred (Gaussian, sigma #dec(F.sigma, d: 0) cell), divided by its sum,
square-rooted and scaled to unit length. Players are compared by cosine similarity. The *touches* method uses
the first channel only. Thumbnails share one colour scale.

*Statistics.* Seventeen per-90 counts (passes, carries, shots, xG, dribbles, pressures, duels and so on) plus pass
completion, z-scored and compared by Euclidean distance @sklearn.
*Hybrid.* Image and statistics similarities are each standardised for the query player and added, with equal
weight by default. *HOG* @dalal @skimage is the extra feature: gradient histograms of the touches heatmap, which
describe the shape of the blobs.

*Implementation.* The command-line, Gradio and Streamlit versions share one Python package and read cached
features. The grid is drawn as one composite image with a pixel-to-player map, so a click selects a tile.

*Arrangements.* The apps offer original order (team, name), random order, a similarity ranking laid out in a
zigzag from the chosen player, and a 2D similarity map. For the map, t-SNE @tsne was kept over UMAP @umap because
its trustworthiness @trust was slightly higher (#dec(F.map.trustworthiness.tsne, d: 3) against
#dec(F.map.trustworthiness.umap, d: 3)). There is one t-SNE of the season-long image
features, used whichever method is chosen. Each point is then given its own grid cell by solving an assignment
problem @assignment @scipy. @tab-adj measures how alike neighbouring tiles are.

#figure(
  table(columns: (auto,) * 5, align: center,
    table.hline(), [], [*Original*], [*Random*], [*Similarity (from Messi)*], [*Map*], table.hline(stroke: 0.5pt),
    [Mean similarity of adjacent tiles], dec(F.adjacency.original, d: 3), dec(F.adjacency.random, d: 3),
    dec(F.adjacency.similarity, d: 3), dec(F.adjacency.map, d: 3), table.hline()),
  caption: [Image (3-channel) cosine similarity of tiles that touch. Random is the mean of #F.random_seeds seeds.
    The map is built from the same features, so its high score is partly by construction.],
) <tab-adj>

#let swatch(c, label) = box[#box(width: 7pt, height: 7pt, fill: rgb(c)) #label]
#figure(
  {
    crop("../assets/grids/map.jpg", 1634, 1203, 0, 24, 1634, 1132, 86%)
    v(2pt)
    set text(8.5pt)
    // colours copied from GROUP_COLOURS in pitchtwins/config.py
    (swatch("#56B4E9")[Centre back], swatch("#009E73")[Full back], swatch("#F0E442")[Defensive mid],
     swatch("#E69F00")[Centre mid], swatch("#CC79A7")[Winger], swatch("#D55E00")[Striker]).join(h(1em))
  },
  caption: [The similarity map of all players. Border colour is
    the position group. Full backs, centre backs and midfielders form visible regions, although position was
    never an input.],
) <fig-map>

= Experiments
Two tests are applied to every method. *Position agreement\@10* is the share of a player's 10 nearest neighbours in
the same position group. It is partly circular for heatmaps, because position is largely about location.
*Split-half retrieval* is the fairer test: each player's matches are dealt alternately into halves A and B, and A
must find the same player's B among all #X.players. Top 1 and top 10 are reported.

#let row(name, k) = (name, pc(m.at(k).position_agreement), pc(m.at(k).top1), pc(m.at(k).top10),
  pc(X.team_effect.at(k).same_team_within_group))
#figure(
  table(columns: (1fr, auto, auto, auto, auto), align: (left, right, right, right, right),
    fill: (_, y) => if calc.even(y) and y > 0 { soft },
    table.hline(), [*Method*], [*Position\@10*], [*Top 1*], [*Top 10*], [*Team mates\@10*], table.hline(stroke: 0.5pt),
    ..row([Image, 3 channels], "image"), ..row([Image, touches only], "touches"), ..row([HOG], "hog"),
    ..row([Statistics], "stats"), ..row([Hybrid: 3-channel image + statistics], "hybrid"),
    ..row([Hybrid: touches + statistics], "hybrid_touches"),
    [_Chance_], pc(X.chance.position_agreement), pc(X.chance.top1), pc(X.chance.top10),
    pc(X.team_effect.image.chance_within_group), table.hline()),
  caption: [All methods on the same #X.players players. Team mates\@10 counts team mates among 10 neighbours of the
    same position group (lower means less team effect).],
) <tab-main>

*Uncertainty.* Intervals resample players only, so they do not cover the choice of season or split.
Touches beat the 3-channel image on top 1 by #ci(B.touches_minus_image.top1). Touches beat statistics on top 1
by #ci(B.touches_minus_stats.top1), but the top-10 interval reaches zero. The 3-channel hybrid is *not* better
than touches alone on top 1 (#pc(m.hybrid.top1) against #pc(m.touches.top1)). Adding statistics to touches
raises top 10 by #ci(B.hybrid_touches_minus_touches.top10). At equal weight its top-1 gain is not clear: #ci(B.hybrid_touches_minus_touches.top1). When the mixing weight was chosen on one set of players
and tested on the others, touches + statistics reached #pc(X.weight_chosen_on_other_players.touches.tuned_top1)
top 1 against #pc(X.weight_chosen_on_other_players.touches.image_only_top1) for touches alone (same season and split).
The default stayed at the planned 3-channel hybrid. Every method with a planning-prototype figure came within
#dec(prototype-gap) points of it.

*What was varied.* Channels alone and in pairs; three grid sizes with three blur levels (touches beat 3 channels
on split-half top 10 in #grid-wins of #(R.exp3.len() / 2) settings); mirroring; and subtracting each position group's mean map.
The last gave no clear change on maps as played: searching within a group, top 10 was
#pc(R.exp5.variants.as_played.raw.top10) before and #pc(R.exp5.variants.as_played.residual_half_means.top10) after. On mirrored maps
top 10 rose by #ci(R.exp5.variants.mirrored.residual_minus_raw.top10), while top 1 showed no clear change.

== Why did adding shot maps hurt?
Touches alone reach #pc(m.touches.top10) top 10; adding passes and shots gives #pc(m.image.top10). Most of the loss
comes with the shot channel, because touches plus passes still reach
#pc(R.exp2.ablation.find(a => a.channels == "touches + passes").top10). A player has a median of #dec(S.median_shots_per_player_season, d: 0) shots in the season
against #num(calc.round(S.median_touches_per_player_season)) touches. To test sparsity, each player's touches were cut to the
number of their shots (@fig-shots).

#figure(
  crop("../assets/figures/fig2b_shot_test.png", 1190, 1224, 0, 82, 1190, 543, 9.5cm),
  caption: [Split-half top 10. Equally few touches retrieve no better than shot origins, which is
    consistent with sparsity causing the weak retrieval.],
) <fig-shots>

The control has a limit. With the same small count, touches still carry more about position than shots
(#pc(S.touches_subsampled_to_shot_count.position_agreement) against #pc(S.shots_only.position_agreement)), so
sparsity is not the whole story there. As a third channel, the sparse touches hurt even more than shots did
(top 10 #pc(S.added_channel_control.three_channels_with_sparse_touches_instead.top10) against
#pc(S.added_channel_control.three_channels_with_shots.top10)). Players in the top quarter by shots find themselves
from shot maps #pc(S.by_shot_quartile.at(3).shots_top10, d: 0) of the time, the bottom quarter
#pc(S.by_shot_quartile.at(0).shots_top10, d: 0).

= Observations with screenshots
*Two lists for Messi.* Image and statistics share #dec(10 * six.messi_overlap, d: 0) of Messi's 10 nearest neighbours: not zero, but few.
The image picks players who work in the same places (Aspas, Soldado, Bale). Statistics pick players with
similar actions, led by Neymar, who plays on the opposite wing (@fig-compare, @fig-messi).

#figure(
  crop("../assets/screenshots/streamlit_compare.png", 2160, 2040, 110, 678, 1940, 690, 86%),
  caption: [The Compare tab: image twins against statistic twins (first five of eight). White frames are in both lists.],
) <fig-compare>

#figure(
  crop("../assets/figures/fig6_disagreements.png", 1190, 2006, 0, 0, 1190, 478, 11.2cm),
  caption: [Touch maps: Messi, three image twins (top) and three statistic twins (bottom).],
) <fig-messi>

*This is general.* Image and statistics neighbours overlap by #pc(six.mean_overlap) on average, and
#six.zero_overlap_players of #X.players players share none. Image twins are on the same side of the pitch
#pc(why.image_twins.same_side_share) of the time, statistic twins only #pc(why.stats_twins.same_side_share).
Statistic twins are closer in touch volume (mean gap #dec(why.stats_twins.mean_gap_in_touches_per90) per 90
against #dec(why.image_twins.mean_gap_in_touches_per90)). So an image twin means "plays in the same places",
not "is equally good" or "does the same things there".

*Teams.* Among same-group neighbours, statistics pick team mates #pc(X.team_effect.stats.same_team_within_group)
of the time (chance #pc(X.team_effect.stats.chance_within_group)). For touches it is #pc(X.team_effect.touches.same_team_within_group).
Per-90 counts seem to carry team style and possession into the similarity.

*Single matches.* The project also builds one map per player per match: #num(M.items) items including
goalkeepers, #num(outfield10) outfield. One match is noisy: with each map cut to #M.settings.n_touches touches,
the nearest map from another match belongs to the same player #pc(M.retrieval.all_candidates.top1) of the time
(chance #pc(M.retrieval.all_candidates.chance_top1)). A consistency score for #M.players_ranked outfield players
is lowest for players who switch sides, mostly full backs (@fig-cons). Mirroring right-leaning matches moves the
eight lowest from #dec(M.mirrored.least_consistent_before, d: 2) to #dec(M.mirrored.least_consistent_after, d: 2).
Odd and even matches give rankings that agree only moderately (rank correlation
#dec(M.stability.odd_even_matches.rho, d: 2)), so single ranks need care.

#figure(
  image("../assets/figures/fig8_consistency.png", width: 96%),
  caption: [Similarity between a player's own matches, minus a random-deal baseline. Compare players with each
    other, not with zero.],
) <fig-cons>

= What did you discover?
Where a player touches the ball is a strong fingerprint. From half a season, touches alone find the same player
first #pc(m.touches.top1) of the time, against a chance of #pc(X.chance.top1). The pictures also group players by
role (@fig-map). But the picture and the statistics describe different things, as the Messi lists show.
Touches and statistics together gave the highest split-half scores. At equal weight the top-1 gain is not clear;
with the weight chosen on other players it is #pc(X.weight_chosen_on_other_players.touches.tuned_top1) against #pc(X.weight_chosen_on_other_players.touches.image_only_top1).

= What changed when you visualised the data differently?
*Arrangement:* original order is no better than random (@tab-adj). Ranking and the map bring alike tiles
together, so regions and odd ones out can be seen (@fig-arr).

#figure(
  block(width: 90%, grid(columns: 2, column-gutter: 6pt,
    crop("../assets/grids/original.jpg", 1634, 1203, 0, 24, 1634, 1132, 100%),
    crop("../assets/grids/map.jpg", 1634, 1203, 0, 24, 1634, 1132, 100%))),
  caption: [The same players in original order (left) and on the similarity map (right). Adjacent-tile similarity
    is #dec(F.adjacency.original, d: 3) against #dec(F.adjacency.map, d: 3) (@tab-adj).],
) <fig-arr>

*Representation:* adding the shot channel made retrieval worse, not better (@tab-main). Changing the method changes who
looks alike: HOG and touches share #pc(X.mean_overlap_at_10.touches_vs_hog)
of neighbours, touches and statistics only #pc(X.mean_overlap_at_10.touches_vs_stats).

*Mirroring:* on touch maps, flipping the #R.exp4.players_flipped right-leaning players lets left and right match. Same-side
neighbours fall from #pc(mir.before.same_side) to #pc(mir.after.same_side), and position agreement rises slightly
(#pc(mir.before.position_agreement) to #pc(mir.after.position_agreement)). Messi's list then includes Cristiano
Ronaldo. The price: split-half top 10 drops from #pc(mir.before.top10) to #pc(mir.after.top10), because side is
real information about a player.

= What surprised you?
#draft
- The simplest picture, touches only, beat the richer three-channel one.
- On touch maps, Messi's 10 nearest neighbours are the most distant of anyone's: their mean distance is
  #dec(R.exp7.touches.at(0).times_the_median) times the typical (median) player's. On the
  3-channel image the farthest are instead full backs with one shot or none, probably because an almost empty
  shot channel pushes them away.
- Statistics, which have no pitch in them, still prefer team mates more than the pictures do.

= What did you learn?
#draft
- A representation is a choice about what counts as "similar". Both lists can be reasonable and still differ.
- A feature with few events behind it can do harm even when it sounds useful. A control with matched counts
  helps to find out why.
- A good score needs a fair test. Position agreement partly rewards a heatmap for knowing position, so
  split-half retrieval was needed.
- Visual similarity is a way to find questions, not to rank players.

= Limitations and next steps
- One league and one season. The results may not hold elsewhere.
- Event data record on-ball actions only. Off-ball movement is missing.
- Team style and possession affect both methods.
- The position test is partly circular for heatmaps.
- The 900-minute cut removes players with short seasons.
- Split-half uses one alternating split. The intervals do not cover other splits.
- The position label is just the position with the most minutes; multi-position players are simplified.
- All findings are descriptive, not causal.

*Next steps:* test other seasons and leagues; try several splits; adjust statistics for possession; add pass
direction or carry paths as features; and compare a learned image embedding with HOG and the raw grid.

= AI and collaboration disclosure
#table(columns: (3.3cm, 1fr, 4.2cm), stroke: 0.5pt + luma(170), inset: 5pt,
  fill: (_, y) => if y == 0 { soft },
  table.header([*Tool*], [*How it was used*], [*What was checked or modified*]),
  [AI assistant (planning)], [Helped write the project plan and produced the prototype reference numbers.], fill-in,
  [Claude Code: an Opus 5.6 orchestrator with Sonnet 5.6 subagents],
  [Wrote the code, ran the experiments, made the figures, and drafted this report and the README.], fill-in,
)
Checks run by the AI itself, not by the student: automated tests on a synthetic fixture, a second calculation of
playing minutes, and comparison with the prototype numbers.

*Collaborators (names and disciplines):* #fill-in \
*Nature of collaboration:* #fill-in \
*My individual contribution:* #fill-in

#pagebreak()
#bibliography("references.yml", title: "References", style: "ieee")
