# Steam game recommendations

Which games will a Steam user go on to play? This project compares implicit-feedback ALS (our method from outside the course) with association rules from frequent itemsets and two baselines, and clusters the learned game vectors to diversify the recommendations.

## Data

The data are the Australian Steam data sets from Julian McAuley's group at UCSD (https://cseweb.ucsd.edu/~jmcauley/datasets.html). The dataset page asks users to cite: Kang & McAuley, "Self-attentive sequential recommendation" (ICDM 2018); Wan & McAuley, "Item recommendation on monotonic behavior chains" (RecSys 2018); Pathak, Gupta & McAuley, "Generating and personalizing bundle recommendations on Steam" (SIGIR 2017).

- `dataset/australian_users_items.json.gz` - games in each user's inventory, with playtime (the input of every method).
- `dataset/steam_games.json.gz` - game metadata (only the tags are used, to describe clusters).
- `dataset/australian_user_reviews.json.gz` - user reviews (not used by the results).

The notebook reads the compressed files directly from `dataset/`; they do not need to be extracted.

## Notebook

`steam_recommender.ipynb` holds the whole project; it is the notebook we hand in.

| Part | Contents |
|---|---|
| 0 Code | the `recommender` package, one module per cell; running a cell writes its module to `recommender/` |
| 1 Data preparation | duplicates, played games only, the player/game filters, the train/validation/test split, and the data figure |
| 2 Frequent itemsets | frequent pairs (PCY) and triples (A-Priori) on all baskets, and whether the PCY bitmap saves memory at this scale |
| 3 Recommender | tuning and test comparison of ALS, association rules, item-kNN and popularity; cross-check against `implicit`; clusters and diversification; summary of the results |

`steam_cleaning.ipynb` is legacy: the group's first exploration of all three files (metadata and review cleaning, plots); no result depends on it.

The files in `recommender/` are the same code as Part 0, and `tests/test_notebook_code.py` checks that they match. Running the notebook overwrites `recommender/` with its cells, so change a module in both places (or in the cell, then run it).

## Run

From the repository root, so the relative `dataset/` and `results/` paths resolve:

```bash
python -m pip install -r requirements-recommender.txt
python -m pytest
jupyter notebook steam_recommender.ipynb
```

With the cached `results/` the notebook takes about 20 minutes on a 12-core laptop; recomputing everything takes several hours, mostly the 512-factor ALS fits at about 6 minutes each.

## Code

`recommender/` implements implicit-feedback ALS (Hu, Koren & Volinsky, 2008; our outside-the-course method, implemented from scratch), the course method association rules from frequent itemsets (PCY pairs, A-Priori triples), two baselines (item-item similarity and popularity), spherical k-means clusters of the learned game vectors, and lists diversified by cluster.

| Path | Contents |
|---|---|
| `recommender/data.py` | shared data definition: played games, filters, train/validation/test split |
| `recommender/itemsets.py`, `recommender/rules.py` | PCY and A-Priori, association-rule recommender |
| `recommender/baselines.py` | item-kNN (cosine or Jaccard) |
| `recommender/als.py` | implicit-feedback ALS (NumPy + Numba), sparse loss |
| `recommender/evaluate.py` | top-k lists, ranking metrics, bootstrap intervals, diversity measures |
| `recommender/clusters.py`, `recommender/diversify.py` | spherical k-means, tag comparison, cluster-capped lists |
| `recommender/experiments.py` | tuning grids, the one-SE selection rule, cached test runs |
| `results/` | cached tuning grids and test runs (delete a file to recompute it) |
| `figures/` | figures and the test-results table for the report |
| `tests/` | unit tests for every module (`python -m pytest`) |
