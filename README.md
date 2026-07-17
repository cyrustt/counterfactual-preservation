# Approximate Counterfactual Preservation

A quantitative research toolkit for reducing the number of named features used to retrieve a counterfactual explanation while controlling degradation relative to the true full-space counterfactual.

Research collaboration: **Cyrus Tsui and Pei — Duke University**.

## Research question

For a labeled dataset, let each query's counterfactual be its nearest opposite-label point in the full feature space. If retrieval is performed using only a subset of the original features, how small can that subset be while the retrieved point remains close to the true counterfactual?

For a feature subset `S`, the projected metric selects the candidate `c_i(S)`. Preservation is then evaluated in the original full metric:

```text
rho_i(S) = D(x_i, c_i(S)) / D(x_i, c_i)
```

Both distances in this ratio intentionally use the full feature space. The subset changes which counterfactual is retrieved; the full metric measures the cost of that change on a common scale.

The optimization problem is:

```text
minimize |S|  subject to  rho(S) <= ell,
```

where `rho` aggregates per-query ratios using a maximum, mean, or quantile and `ell >= 1` is the allowed degradation.

## Why the problem is interesting

The preservation objective is not monotone in the retained feature set: removing a feature can make retrieval worse and then improve it after another feature is removed. This makes ordinary greedy elimination and monotone pruning unreliable.

The toolkit compares:

- **EXACT** — exhaustive ground truth for low-dimensional datasets
- **BEAM** — backward beam descent for larger search spaces
- **greedy** — beam width one, used as an ablation
- **mRMR** — a redundancy-aware feature-selection baseline

## Validation snapshot

The checked experiment artifacts report:

- 18/18 engine sanity checks passed
- 50/50 returned BEAM solutions independently satisfied their feasibility bound
- 354 non-monotonic direction reversals observed across random removal paths
- Mean BEAM size gap versus EXACT: 0.025 across 40 low-dimensional experiment settings
- 93 automated tests passed in a clean Python 3.12 verification environment

These checks support the implementation and empirical claims; BEAM remains a heuristic and a failure to find a subset is not a proof of nonexistence unless exhaustive search was used.

## Representative results

The preservation frontier below shows the best full-space counterfactual preservation ratio attainable at each retained-feature budget on the breast-cancer dataset. Lower is better; `rho = 1` means the retrieved counterfactual is as close as the original full-feature counterfactual. The frontier makes the main research object visible and shows BEAM closely tracking the best observed solutions.

![Counterfactual preservation frontier on the breast-cancer dataset](figures/frontier_breast_cancer_max_exact.png)

The second figure translates that frontier into the practical decision: how many named features are needed as the allowed degradation `ell` is relaxed. It compares BEAM with greedy elimination and mRMR under worst-case and 95th-percentile aggregation.

![Retained subset size versus preservation tolerance on the breast-cancer dataset](figures/size_vs_tolerance_breast_cancer.png)

## Repository map

```text
acp/              Core engine, algorithms, baselines, metrics, and CLI
configs/          Reproducible experiment configuration
tests/            Unit and regression tests
results/          Headline comparison, sanity, and runtime tables
figures/          Selected diagnostic and performance figures
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Reproduce the main experiments

```bash
python -m acp.cli run --config configs/default.yaml
pytest -q
```

Useful focused commands:

```bash
python -m acp.cli compare --dataset loan --agg quantile --ell 1.1 --k 4
python -m acp.cli frontier --dataset wine --agg quantile
```

The checked-in result tables cover engine sanity, method comparison, and runtime behavior. Additional figures provide diagnostics for non-monotonicity, runtime scaling, and the distribution of per-query preservation ratios.

## Interpretation boundaries

- A feasible subset returned by BEAM is rechecked from scratch and is sound.
- BEAM can be suboptimal because it searches a non-monotone objective heuristically.
- A negative search result is definitive only when EXACT exhausts all relevant subsets.
- The method selects original named features. PCA, LDA, and random projections address a different preservation-versus-interpretability question and are intentionally excluded from the primary comparison.

## Publication status

This repository contains the reproducible software and a focused snapshot of the empirical artifacts. Draft papers, meeting notes, internal instructions, generated figure families, and third-party reference PDFs are intentionally excluded.

No reuse license has been selected yet. Copyright remains with the authors.
