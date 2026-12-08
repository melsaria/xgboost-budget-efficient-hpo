<div align="center">

# Budget-efficient hyperparameter optimization for XGBoost

**Large language model support and a multivariate tree-structured Parzen estimator on tabular data**

Code, result files and frozen blind LLM files of the article

[![Code: MIT](https://img.shields.io/badge/code-MIT-257de0)](#license)
[![Results: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-257de0)](#license)
[![Python: 3.12](https://img.shields.io/badge/python-3.12-257de0)](#environment-and-usage)
[![xgboost: 3.4.1](https://img.shields.io/badge/xgboost-3.4.1-257de0)](#environment-and-usage)
[![Optuna: 5.0.0](https://img.shields.io/badge/optuna-5.0.0-257de0)](#environment-and-usage)
[![Article: submitted](https://img.shields.io/badge/article-submitted-f2a600)](#citation)

</div>

> M. N. Karatepe and U. Asıl, "Budget-efficient hyperparameter optimization for XGBoost on tabular data with large language model support and a multivariate tree-structured Parzen estimator," *Niğde Ömer Halisdemir University Journal of Engineering Sciences* (submitted).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img alt="Bar chart of the test gap-closure ratio G_test at 100 trials with 95% CIs. F1 · proposed pipeline 1.183, above the RS400 level of 1; TPE · default Optuna 0.913; F3 · RS + CV selection 0.787; F2 · RS + within-trial ES 0.734; rs-g · Grinsztajn RS 0.697. F1 is 0.449 ahead of F2 (Holm p = 1.5 × 10⁻⁴)." src="assets/hero-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tiles-dark.svg">
  <img alt="Four headline numbers. 1.183: G_test of F1 at 100 trials, 95% CI [1.033, 1.328]. +0.449: F1 over F2 at the same budget, Holm p = 1.5 × 10⁻⁴. +0.251: blind LLM over trials 1–50, AUBC₅₀, p = 7.8 × 10⁻⁵. 26%: validation gain lost on test, classification datasets." src="assets/tiles-light.svg" width="100%">
</picture>

## Contents

| # | Section | What it covers |
|:-:|:--|:--|
| 1 | [At a glance](#at-a-glance) | question, measure, answer |
| 2 | [The gap-closure ratio](#the-gap-closure-ratio) | how *G* is defined and read |
| 3 | [Arms and abbreviations](#arms-and-abbreviations) | the compared arms and every abbreviation used here |
| 4 | [The F1 pipeline](#the-f1-pipeline) | what the proposed 100-trial search does |
| 5 | [The blind LLM component](#the-blind-llm-component) | what the language model saw; the frozen files |
| 6 | [Pre-registered decision protocol](#pre-registered-decision-protocol) | how F1 was built without touching the test set |
| 7 | [Results](#results) | [budget curve](#budget-curve) · [ablation](#ablation) · [per dataset](#per-dataset-results) · [validation decisions on test](#validation-decisions-on-test) |
| 8 | [Datasets](#datasets) | the eight OpenML datasets |
| 9 | [Repository layout](#repository-layout) | folders, files, file counts |
| 10 | [From article to file](#from-article-to-file) | which result file stands behind which table, figure or statement |
| 11 | [Environment and usage](#environment-and-usage) | versions, data download, verification |
| 12 | [Name mapping](#name-mapping) | Turkish folder and file names in English |
| 13 | [Citation](#citation) | BibTeX |
| 14 | [License](#license) | MIT for code, CC BY 4.0 for results |

## At a glance

- **Question:** Can a 100-trial search close the gap between default XGBoost and a 400-iteration random search? How much of the validation gain holds on test?
- **Measure:** The gap-closure ratio *G*: 0 = default XGBoost, 1 = the 400-iteration random search (RS400) of Grinsztajn et al.
- **Setting:** Eight medium-sized OpenML datasets with five seeds each; one CPU machine; the test set was opened once
- **Answer:** Yes. With 100 trials, F1 goes beyond the RS400 level and beats a same-budget random search
- **Speed-up:** Mainly from TPE; the blind LLM suggestions help most in the first 50 trials
- **Caveats:** Within-trial early stopping hurts on test, and part of the validation gain does not carry over to test

## The gap-closure ratio

*G* measures how much of the gap between default XGBoost and RS400 a procedure closes on test.

- *G* = 0: The procedure stays at the level of default XGBoost (C)
- *G* = 1: The procedure gains as much as RS400
- *G* > 1: The procedure gains more than RS400; RS400 is a fixed external reference, not a ceiling

<details>
<summary><b>Formal definition</b></summary>

Take the test gain of procedure *P* on dataset *j* and seed *s* after *n* trials. Divide it by the test gap *g*<sup>T</sup><sub>j</sub>, the gain of RS400 over default XGBoost. Then average over the datasets and the seeds:

$$
G_{\mathrm{test}}(P,n)=\frac{1}{|\mathcal{S}|}\sum_{j\in\mathcal{S}}\frac{1}{|\mathcal{R}|}\sum_{s\in\mathcal{R}}
\frac{t_{js}\big(\hat{\theta}^{P}_{js}(n)\big)-t_{js}(\theta_C)}{g^{T}_{j}},
\qquad
g^{T}_{j}=\overline{\tilde{t}}{}^{\,400}_{j}-\tilde{t}_j(\theta_{\mathrm{def}}).
$$

*G*<sub>val</sub> is defined in the same way on validation data, with the validation gap *g*<sub>j</sub> as denominator. It is measured on the data used for selection, so it is optimistic. *G*<sub>test</sub> and *G*<sub>val</sub> use different denominators, so they are not in the same unit. The budget curve is *G*(*P*, *n*) on the grid *n* ∈ {1, 2, 5, 10, 20, 50, 100}; AUBC<sub>*N*</sub> is its plain mean over the grid points *n* ≤ *N*.

</details>

## Arms and abbreviations

All arms use the same search space and the same frozen candidate list *L*<sub>s</sub>. Unless stated otherwise, they also use the same budget of 100 trials. The arm labels below appear unchanged, and in this order, in all tables and charts.

- **F1 · proposed pipeline:** C at trial 0, blind LLM suggestions, multivariate TPE; CS on the small-val datasets
- **TPE · default Optuna:** Default Optuna TPE sampler; val-argmax
- **F3 · RS + CV selection:** The candidates of rs-g, selected with CS
- **F2 · RS + within-trial ES:** The candidates of rs-g, trained with within-trial ES and selected with CS; primary tuned reference
- **rs-g · Grinsztajn RS:** Counterpart of the Grinsztajn random-search procedure on the same splits; 1 000 trees, no ES, val-argmax
- **H01 · search-free configuration:** One configuration: learning rate 0.05 + internal ES; *n* = 1
- **C · default XGBoost:** Default configuration; baseline, *G* = 0

Abbreviations used in the tables and charts:

- **AUBC:** Area under the budget curve
- **C:** Default XGBoost (trial 0 of every arm)
- **CI:** 95% confidence interval
- **CS:** Selection by 5-fold cross-validation within the training set
- **CV:** Cross-validation
- **ES:** Early stopping; *within-trial*: during the training of each candidate
- **F1@*n*:** Selection from the first *n* trials of F1
- **H01–H11:** Pre-registered hypothesis cards
- **KEEP / DROP / REVIEW:** Card decisions (TUT / ÖLDÜR / İNCELE in the sealed records)
- **LLM:** Large language model
- **RS:** Random search
- **RS400:** 400-iteration random search of Grinsztajn et al.; level *G* = 1
- **small-val:** The four datasets whose validation set has fewer than 1 000 rows
- **TPE:** Tree-structured Parzen estimator
- **val-argmax:** Selecting the candidate with the highest validation score
- **Z1–Z5:** Steps of the ablation chain (chart)

## The F1 pipeline

```mermaid
flowchart LR
    C["Trial 0<br/>default XGBoost (C)"] --> L["Trials 1–5<br/>blind LLM suggestions<br/>(frozen, one set per dataset)"]
    L --> R["Trials 6–9<br/>frozen random list L<sub>s</sub>"]
    R --> T["Trials 10–99<br/>multivariate TPE<br/>(Optuna 5.0.0, seed 1000 + s)"]
    T --> S{"Validation set<br/>#lt; 1 000 rows?"}
    S -- yes --> CS["CS: select by 5-fold CV<br/>within the training set"]
    S -- no --> VA["val-argmax: select by<br/>best validation score"]
```

| Component | Trials | Setting |
|:--|:-:|:--|
| Default start | 0 | default XGBoost configuration (C), so every arm starts from the same configuration |
| Blind LLM warm start | 1–5 | five suggestions per dataset, generated once and shared by all seeds ([details](#the-blind-llm-component)) |
| Frozen random list | 6–9 | from the candidate list *L*<sub>s</sub> shared by all arms (common random numbers) |
| Multivariate TPE | 10–99 | `TPESampler(seed=1000+s)`; in Optuna 5.0.0, `multivariate=None` resolves to multivariate TPE |
| Selection | all | CS on the four small-val datasets, val-argmax on the other four; ties go to the first candidate |
| Training | all | Grinsztajn search space, 1 000 trees, no ES, `exact` tree method, one-hot encoding |

## The blind LLM component

The language model was queried **once per dataset** and saw **no evaluation result**. Four rules keep it blind:

1. **Mechanical metadata only:** Task, metric, row counts, feature counts and the largest number of categories; no dataset name, no feature names, no previous results
2. **No tools:** A fresh session per dataset; no data, file or web access
3. **One model, one generation:** `claude-opus-5-5` (Anthropic) for all eight datasets; five suggestions per dataset as a JSON list
4. **Used as they are:** No clipping, correction or reordering; the sha256 digest is checked before every run

<details>
<summary><b>Example: the metadata the model saw for one dataset, and its first suggestion</b></summary>

`meta.json` (input):

```json
{"task": "binary classification, balanced classes, metric = accuracy",
 "n_train": 10000, "n_val": 8542, "d_num": 7, "d_cat": 0, "k_max": 0}
```

`oneriler.json` (first of five suggestions):

```json
{"max_depth": 5, "learning_rate": 0.02, "min_child_weight": 5, "subsample": 0.8,
 "colsample_bytree": 0.9, "colsample_bylevel": 0.9, "gamma": 0.1, "reg_alpha": 0.01,
 "reg_lambda": 2.0, "transformed_target": false}
```

</details>

The frozen files in `varyantlar/h08-llm/` are byte-identical to the originals; one command checks them:

```bash
cd varyantlar/h08-llm && sha256sum -c SHA256SUMS   # 11 files, all OK
```

<details>
<summary><b>Frozen files and their sha256 digests</b></summary>

In the order in which they were produced:

| File | Content | sha256 (also in Section 2.4 of the article) |
|:--|:--|:--|
| `meta.json` | mechanical metadata that enter the prompts | `8e7dddbd932ced46428f44f4b12d7f256d63b2402fa89291bf7421d8b2c2a287` |
| `promptlar.json` | the eight prompts | `aa209fb15ff2a6771dcf69fe80ca1feb3fc5c4dd947ab3c553c2a7e3bd974b6c` |
| `ham/*.txt` | the eight raw answers | listed in `SHA256SUMS` |
| `oneriler.json` | the 40 parsed suggestions (8 datasets × 5) | `4d2e44e7b1fb8a44be6febf4b6a9049f5ab8bff15131291de3d41c8f02e230aa` |

</details>

## Pre-registered decision protocol

F1 is the output of a decision loop run on **validation data only**. Each change to the pipeline was proposed in a hypothesis card. The card was written, time-stamped and sha256-sealed before its first run. The test set stayed closed until the loop ended. It was then opened **once**, with an analysis script frozen in advance.

```mermaid
flowchart LR
    K["Hypothesis card<br/>one change, expected effect,<br/>thresholds, test predictions"] --> V["Run on validation<br/>(5 seeds, paired)"]
    V --> D{"Decision"}
    D -- "thresholds met" --> KEEP["KEEP"]
    D -- "not met" --> DROP["DROP"]
    D -- "unexpected / check fails" --> REV["REVIEW"]
    KEEP --> ST{"ΔG<sub>round</sub> #lt; 0.05<br/>in two rounds?"}
    DROP --> ST
    ST -- no --> K
    ST -- yes --> F["Final run, n = 100"] --> TE["Single test opening<br/>(frozen script)"]
```

The article reports the checks of this protocol: refit equality, the test predictions of the cards and the test-set access log.

## Results

Each chart comes with a one-line takeaway. The charts are drawn from the data of the article's figures. For the full tables, the statistics and the discussion, see the article.

The main result is the chart at the [top of this page](#budget-efficient-hyperparameter-optimization-for-xgboost): with 100 trials, F1 is the only arm above the RS400 level.

### Budget curve

F1 moves ahead with the first LLM suggestions and passes the RS400 level between 20 and 50 trials.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/budget-curve-dark.svg">
  <img alt="Line chart of G_test against the number of trials from 1 to 100 on a log scale, with the 95% CI of F1 as a shaded band. F1 · proposed pipeline jumps to 0.655 at two trials, crosses the RS400 level between 20 and 50 trials and ends at 1.183; TPE ends at 0.913, F3 at 0.787, F2 at 0.734, rs-g at 0.697." src="assets/budget-curve-light.svg" width="100%">
</picture>

### Ablation

Search gives the largest step. CV selection helps on test but lowers the validation score. The blind LLM mainly speeds up the start.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ablation-dark.svg">
  <img alt="Forest plot of the step difference ΔG with 95% CI for each component, on test and on validation. Z1 + search (RS): +0.565 on test; Z2 + TPE: +0.191; Z3 + CV selection (CS): +0.213 on test but −0.162 on validation; Z4 + blind LLM: +0.087; Z5 + budget 50 → 100: +0.126; blind LLM along the budget curve: +0.251." src="assets/ablation-light.svg" width="100%">
</picture>

### Per-dataset results

F1 beats default XGBoost on all eight datasets and in all 40 dataset–seed pairs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/datasets-dark.svg">
  <img alt="Dot plot of the normalized gain G_j of F1 at 100 trials for each dataset, on test and on validation. Test values: bank-marketing 1.457, compas-two-years 0.760, eye_movements 1.327, cpu_act 0.899, MagicTelescope 1.039, electricity 1.826, house_sales 1.104, Bike_Sharing_Demand 1.049." src="assets/datasets-light.svg" width="100%">
</picture>

### Validation decisions on test

Five of the seven validation decisions point the same way on test; H06 and H05 do not.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cards-dark.svg">
  <img alt="Forest plot of the card decision contrasts ΔG on validation and on the single test opening. H04, H07, H01, H02 and H08 are consistent between validation and test; H06 and H05 are not." src="assets/cards-light.svg" width="100%">
</picture>

## Datasets

The eight medium-sized datasets of the Grinsztajn et al. benchmark, with their original split protocol. Selection: CS when the validation set has fewer than 1 000 rows, otherwise val-argmax. Split sizes and denominators are in Table 2 of the article; dataset files are not redistributed here.

| Dataset | Task | Selection | OpenML |
|:--|:--|:--|--:|
| bank-marketing | classification | CS | [44126](https://www.openml.org/d/44126) |
| compas-two-years | classification | CS | [45039](https://www.openml.org/d/45039) |
| eye_movements | classification | CS | [44157](https://www.openml.org/d/44157) |
| cpu_act | regression | CS | [44132](https://www.openml.org/d/44132) |
| MagicTelescope | classification | val-argmax | [44125](https://www.openml.org/d/44125) |
| electricity | classification | val-argmax | [44120](https://www.openml.org/d/44120) |
| house_sales | regression | val-argmax | [44144](https://www.openml.org/d/44144) |
| Bike_Sharing_Demand | regression | val-argmax | [44063](https://www.openml.org/d/44063) |

## Repository layout

```text
.
├── varyantlar/                        code of each arm
│   ├── final-n100/                    final 100-trial arms F1, F2, F3
│   ├── h01-es-lr005/                  card H01 · learning rate 0.05 + internal ES (also runs C)
│   ├── h02-hpo/                       card H02 · TPE vs RS; builds the frozen list L_s
│   ├── h03-cvsec/                     card H03 · CV selection
│   ├── h04-es-hpo/                    card H04 · within-trial ES
│   ├── h05-abl-t3/                    card H05 · ablation (Probst default, AUC table)
│   ├── h05-probst/                    card H05 · Probst default (7 datasets)
│   ├── h06-topk/                      card H06 · top-five ensemble
│   ├── h07-dar/                       card H07 · learned narrow space
│   ├── h08-llm/                       card H08 · blind LLM (F1 builds on it)
│   │   ├── meta_uret.py               writes meta.json from the seed-0 split
│   │   ├── meta.json                  frozen: mechanical metadata
│   │   ├── promptlar.json             frozen: the eight prompts
│   │   ├── ham/                       frozen: the eight raw answers
│   │   ├── oneriler.json              frozen: the 40 parsed suggestions
│   │   ├── oneriler.sha256            digest of oneriler.json, checked before every run
│   │   ├── SHA256SUMS                 digests of the eleven frozen files
│   │   └── llm_kos.py                 the H08 arm: TPE with the blind LLM warm start
│   ├── h09-cvobj/                     card H09 · CV objective for TPE
│   ├── h11-kodlama/                   card H11 · categorical encoding (negative control)
│   ├── k5/                            the single test opening
│   └── ortak/                         shared code: expected values, run maps, budget gate, fresh splits
├── scripts/
│   ├── indir.py                       downloads the eight datasets from OpenML
│   ├── split_olustur.py               builds the seeded splits (Grinsztajn protocol)
│   ├── split_repo_dogrula.py          checks the splits against the original repository
│   ├── veri.py                        data loader with the test lock
│   ├── veri_denetim.py                data integrity, split and leakage checks
│   ├── rakip_kos.py                   default XGBoost through the original training code
│   └── analiz/                        13 analysis scripts; k5_analiz.py was frozen before the test opening
├── sonuclar/                          result files behind the article
│   ├── leaderboard-test.csv           main result on test
│   ├── leaderboard-val-final.csv      main result on validation
│   ├── final-egri.csv                 budget curves and training time
│   ├── ablasyon.csv                   ablation chain
│   ├── hata-analizi-kazanan.csv       error analysis of the winner (F1) against C
│   ├── karar-ek-betimsel.csv          descriptive supplement to the final decision
│   ├── hata-analizi-ek/               denominators, selection optimism, fit diagnosis
│   ├── k5-ek/                         test-stage outputs
│   ├── tahlil-tur1-ek/                validation decision round 1
│   ├── tahlil-tur2-ek/                validation decision round 2
│   ├── tahlil-tur3-ek/                validation decision round 3
│   └── tahlil-final-ek/               final validation analysis
├── assets/                            charts of this README (light and dark)
├── .gitignore
├── LICENSE
└── README.md
```

- **57** Python files in `varyantlar/` and `scripts/` (experiments and analyses)
- **13** other files in `varyantlar/h08-llm/`: the eleven frozen files, `oneriler.sha256` and `SHA256SUMS`
- **34** CSV and JSON result files in `sonuclar/`
- **12** SVG charts in `assets/` (6 charts × light and dark)
- **3** files at the top level: `README.md`, `LICENSE` and `.gitignore`
- **119** files in total

Per-run logs, prediction arrays and the hypothesis cards themselves are not included.

## From article to file

| In the article | Result file(s) in `sonuclar/` |
|:--|:--|
| Table 2 · datasets (*k*, *g*<sup>T</sup><sub>j</sub>) | `k5-ek/cipa_C1.csv`, `hata-analizi-ek/bosluk.csv` |
| Table 3 · baseline replication (test anchor) | `k5-ek/cipa_C1.csv` |
| Table 4(a) · arms relative to C | `leaderboard-test.csv`, `leaderboard-val-final.csv` |
| Table 4(b) · pre-registered contrasts | `k5-ek/karsitliklar_test.csv`, `k5-ek/karar.json` |
| Figure 1 · main result | `leaderboard-test.csv` |
| Figure 2 · decision loop | `tahlil-tur1-ek/kart_kararlari.csv`, `tahlil-tur2-ek/rapor.json`, `tahlil-tur3-ek/H0{7,8,9}_karsitliklar.csv` |
| Figure 3 · budget curve | `k5-ek/test_egri.csv`, `leaderboard-test.csv`, `final-egri.csv` (training time) |
| Table 5, Figure 4 · ablation | `ablasyon.csv` |
| Figure 5 · per dataset, calibration | `k5-ek/set_dokum.csv`, `hata-analizi-ek/kazanan/iyimserlik.csv`, `k5-ek/kalibrasyon_test.csv` |
| Table 6, Figure 6 · cards on validation and test | `k5-ek/ek_d_karsitliklar.csv`, `tahlil-tur2-ek/rapor.json`, `tahlil-tur3-ek/H07_karsitliklar.csv`, `leaderboard-val-final.csv` |
| Text · selection optimism, validation → test loss | `k5-ek/val_test_dusus.csv`, `hata-analizi-ek/kazanan/iyimserlik.csv` |
| Text · test predictions of the cards | `k5-ek/tahmin_denetimi.csv`, `k5-ek/gorulmemis_esikler_test.csv` |
| Text · H03 and H11 on test | `k5-ek/H03_test.csv`, `k5-ek/H11_tost_test.csv` |

The raw random-search results used in the denominator are public in the repository of Grinsztajn et al.: <https://github.com/LeoGrin/tabular-benchmark> (commit `9d54cf53d9fd3159e367e70a00005f4fcbf2c79d`).

## Environment and usage

| Python | xgboost | Optuna | scikit-learn | numpy | pandas | scipy | openml | pyarrow |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 3.12.15 | 3.4.1 | 5.0.0 | 1.9.1 | 2.5.3 | 3.0.6 | 1.18.1 | 0.15.1 | 25.0.1 |

Hardware: one CPU machine without GPU (8 cores, ≈ 4 GB RAM).

```bash
# 1. Verify the frozen LLM files
(cd varyantlar/h08-llm && sha256sum -c SHA256SUMS)

# 2. Download the eight datasets from OpenML and build the seeded splits
python scripts/indir.py
python scripts/split_olustur.py

# 3. Optional: check the splits against the original repository
git clone https://github.com/LeoGrin/tabular-benchmark.git rakip/tabular-benchmark
(cd rakip/tabular-benchmark && git checkout 9d54cf53d9fd3159e367e70a00005f4fcbf2c79d)
python scripts/split_repo_dogrula.py rakip/tabular-benchmark
```

The training code imports the original Grinsztajn repository, without patches, from `rakip/tabular-benchmark` at the commit above. Folder and file names follow the original (Turkish) experiment workspace, so that the code runs with its relative paths.

## Name mapping

Folder names, file names, code comments and CSV column names are in Turkish. The words below cover the folder and file names.

<details>
<summary><b>Turkish → English, alphabetical</b></summary>

| Turkish | English |
|:--|:--|
| `ablasyon` | ablation |
| `analiz` | analysis |
| `beklenti` | expected values (pre-registered) |
| `bosluk` | gap (denominator) |
| `butce` | budget |
| `butce_kapisi` | budget gate |
| `cekisme_faktoru` | contention factor |
| `cipa` | anchor |
| `dar` | narrow |
| `dogrula` | verify |
| `dusus` | drop |
| `egri` | curve |
| `ek` | supplement |
| `gorulmemis_esikler` | unseen thresholds |
| `ham` | raw |
| `hata-analizi` | error analysis |
| `İNCELE` | REVIEW |
| `indir` | download |
| `iyimserlik` | optimism |
| `kalibrasyon` | calibration |
| `karar` | decision |
| `kardes_haritasi` | sibling map |
| `karsitliklar` | contrasts |
| `kart_kararlari` | card decisions |
| `kazanan` | winner |
| `kodlama` | encoding |
| `kos` | run |
| `olustur`, `uret` | build, generate |
| `ÖLDÜR` | DROP |
| `oneriler` | suggestions |
| `onek` | prefix |
| `ornek_verimliligi` | sample efficiency |
| `ortak` | shared |
| `promptlar` | prompts |
| `rakip` | reference (competitor) |
| `rapor` | report |
| `secilen_kapasite` | selected capacity |
| `set_basina` | per dataset |
| `set_dokum` | per-dataset breakdown |
| `sonuclar` | results |
| `tahlil` | analysis |
| `tahmin_denetimi` | prediction audit |
| `taze` | fresh |
| `tur` | round |
| `TUT` | KEEP |
| `uyum_teshis` | fit diagnosis |
| `uzay` | space |
| `varyantlar` | variants (arms) |
| `veri` | data |
| `veri_denetim` | data audit |
| `yeniden_oynat` | replay |

</details>

## Citation

```bibtex
@article{karatepe_budget_efficient_hpo_xgboost,
  author  = {Karatepe, Melisa Nursu and As{\i}l, Ufuk},
  title   = {Budget-efficient hyperparameter optimization for {XGBoost} on tabular data with
             large language model support and a multivariate tree-structured {Parzen} estimator},
  journal = {Ni{\u{g}}de {\"O}mer Halisdemir University Journal of Engineering Sciences},
  note    = {Submitted}
}
```

## License

- **Code (`.py`):** MIT
- **Result files, LLM files and charts:** CC BY 4.0
- **Datasets:** Not redistributed; each keeps its own OpenML license

See [`LICENSE`](LICENSE) for the full text.
