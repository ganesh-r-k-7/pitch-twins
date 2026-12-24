# Decisions

Choices made while building, with the reason. Numbers come from the code's own output.

## Differences from the plan or the assignment sheet

- **`metadata.csv` and `embeddings.npy` are not committed.** The assignment tree shows them, but they are derived from
  StatsBomb data, whose agreement forbids passing the data on. Both are generated locally (`embeddings.npy` in `outputs/`).
- **Python 3.12**, not the newest version: scikit-image would not install on Python 3.15 when tested.
- **Extra feature: HOG**, not CLIP. HOG needs no deep-learning install and directly describes the shape of a heatmap.
- **Report in Typst**, which is the editable source and compiles to the PDF.

## Data

- **Open lineup intervals.** Some lineup intervals stay open after a red card or a substitution. They are cut at the card
  or `Substitution` event. After this, no team exceeds 11 x match length.
- **Known error:** player 6828 in match 3825684 is about 1.9 minutes too high, because the lineup misses a spell off the
  pitch. A separate recomputation from events agrees on the other 10,549 of 10,550 appearances.
- **Position** is the single position with most minutes, then mapped to a group. Goalkeepers are excluded.
- **Duplicate names.** Juanfran (3) and Pablo Hernandez (2) share display names, so the apps always show the team.

## Features and similarity

- **Penalties** are left out of the shot channel and of shot/xG statistics. Including them barely changes the results.
  They still count as touches.
- **Blur edge** uses scipy's `reflect` mode.
- **Split halves** are z-scored with the season mean and standard deviation; per-half scaling changes little.
- **Ties count against the player** in split-half retrieval, so a constant feature cannot score well.
- **Hybrid** leaves the query player out of the standardisation in normal search, but not in split-half, where the
  same player is the target.
- **Similarity map** uses t-SNE; its trustworthiness was slightly higher than UMAP's (0.978 against 0.971).
  It always uses the 3-channel image features, whichever method is selected.
- **Hybrid default** is the plan's version (3-channel image + statistics, equal weight). Touches + statistics scored better;
  this is reported as an experiment and the default was not changed after seeing the results.

## Results against the prototype

All reference metrics are reproduced within 3 percentage points; the largest gap is 2.2 (hybrid, top 1).
The cause of the small gaps for statistics and hybrid was not established.

## Additions, made after the core worked

- Bootstrap intervals, a hybrid weight test on held-out players, a sparsity control for shot maps, and a team-style check.
- **Match level:** player-matches with at least 10 touches, 10,324 items. This passes 10,000 only with goalkeepers. In 9,554
  of them the player spent no time in goal. 768 items have goalkeeper as the main position; in the other 2, an outfield
  player spent part of the match in goal.
