# xG-Based Player Scouting

### An expected goals model built from StatsBomb event data, used to evaluate players the way a recruitment department would

An expected goals (xG) model trained on **37,488 non-penalty shots** from four full 2015/16 European league seasons reaches a held-out log loss of **0.2502**, statistically level with StatsBomb's own xG (**0.2503**) on the same shots. Used to rate **1,358 players**, it shows that **finishing above xG does not repeat** from one half of the season to the other (r = −0.01), while **getting chances (r = 0.80) and creating them (r = 0.68) do**, so those are the numbers a club should pay for.

[![tests](https://github.com/devartid/soccer-xg-scouting/actions/workflows/tests.yml/badge.svg)](https://github.com/devartid/soccer-xg-scouting/actions/workflows/tests.yml)

**Full report:** [xG_Player_Scouting_Report.pdf](xG_Player_Scouting_Report.pdf), a 19-page research-style write-up of the methods and findings, with references.

**Author:** Dominick DeVarti · **Data:** [StatsBomb Open Data](https://github.com/statsbomb/open-data) · **Stack:** Python, pandas, scikit-learn, statsmodels, LightGBM, SHAP, PyMC, mplsoccer

---

## Table of Contents

1. [Key Findings](#key-findings)
2. [Charts](#charts)
3. [Model Comparison](#model-comparison)
4. [Scouting Results](#scouting-results)
5. [Method](#method)
6. [Limitations](#limitations)
7. [Next Steps](#next-steps)
8. [How to Run It](#how-to-run-it)
9. [Repository Structure](#repository-structure)
10. [Notebook Workflow](#notebook-workflow)
11. [Tests](#tests)
12. [Tech Stack](#tech-stack)
13. [Interpretation](#interpretation)
14. [Data Credit](#data-credit)

---

## Key Findings

The project answers three questions. The short answers, written for a scout:

- **The model is as good as the industry benchmark on these shots.** Built only from free data, the final model (LightGBM, 27 features per shot) scores a test log loss of 0.2502 against 0.2503 for StatsBomb's own xG on the same 7,428 held-out shots. The 95% interval for the gap is −0.0035 to +0.0034, so the two are statistically level. It still holds up when a whole league is hidden during training.
- **Don't pay for a season of hot finishing.** Goals minus xG in one half of a player's season has no relationship with the other half (r = −0.01, 95% interval −0.06 to 0.05, 1,189 players). The 15 players who beat their xG by most in one half averaged +3.2 goals above xG there and −0.5 in the other.
- **Do pay for players who get into good positions and create chances.** Non-penalty xG per 90 (r = 0.80) and expected assists per 90 (r = 0.68) are strongly repeatable. A player's xG predicts his future goals better than his past goals do (r = 0.65 vs 0.58).
- **Use the shortlist to find value, not just stars.** Ranking by npxG + xA per 90 puts Suárez, Ibrahimović and Messi at the top, as expected. It also flags buy-low cases like **Edin Džeko**, 2nd in Serie A for chances per 90 but 6.2 goals below his xG, and smaller-club players like Miku (Rayo Vallecano) and Wissam Ben Yedder (Toulouse).

---

## Charts

### Every shot, coloured by the model's xG

All 37,488 non-penalty shots. Darker means a better chance. The model has learned the shape of a good chance: close, central and in front of goal, with value falling away fast outside the six-yard box and toward the byline.

<p align="center"><img src="figures/xg_shot_map.png" width="680" alt="All non-penalty shots coloured by model xG"></p>

### Calibration: our xG next to StatsBomb's

Shots are grouped by predicted xG and compared with how often they were actually scored. On the diagonal, a shot rated 0.20 goes in 20% of the time. Both models track it closely; the bars are 95% intervals for the actual rate. The lower panel shows how many shots fall in each range: most shots are low-xG.

<p align="center"><img src="figures/calibration.png" width="520" alt="Calibration curve, LightGBM vs StatsBomb xG"></p>

### Repeatability: finishing doesn't repeat, chance volume and creation do

Each dot is a player, with his odd-match-week value on the x-axis and his even-match-week value on the y-axis. Finishing (left) is a shapeless cloud. Chances taken and created (middle, right) line up along the diagonal.

<p align="center"><img src="figures/repeatability_scatter.png" width="100%" alt="Split-half repeatability scatter"></p>

### Three shortlisted players

Marker size is the chance's xG; filled orange markers are goals. Suárez's chances are the best in the data. Džeko's chances were there but the goals weren't. Özil's panel shows the shots he **created** for teammates.

<p align="center"><img src="figures/shortlist_shot_maps.png" width="100%" alt="Shot maps for Suárez, Džeko and Özil"></p>

<details>
<summary><b>More charts: feature effects, goals vs xG, league holdout, Bayesian model, EDA</b></summary>

#### What drives the model (SHAP)

Distance and angle matter most, then the three freeze-frame features (defenders in the shooting lane, keeper position, nearest defender), then headers.

<p align="center"><img src="figures/shap_summary.png" width="600" alt="SHAP summary"></p>

#### Calibration of the baseline and full logistic regressions

<p align="center"><img src="figures/calibration_logit.png" width="520" alt="Calibration of logistic regression models"></p>

#### Feature effects in the logistic regression (odds ratios)

<p align="center"><img src="figures/logit_coefficients.png" width="600" alt="Logistic regression odds ratios"></p>

#### Goals vs xG for every qualified player

<p align="center"><img src="figures/goals_vs_xg.png" width="560" alt="Goals vs xG per player"></p>

#### Which numbers repeat, with 95% intervals

<p align="center"><img src="figures/repeatability_summary.png" width="640" alt="Repeatability summary"></p>

#### League holdout: train on three leagues, test on the fourth

<p align="center"><img src="figures/league_holdout.png" width="100%" alt="League holdout"></p>

#### Bayesian model: convergence, coefficients with 94% intervals, and posterior predictive check

The four sampling chains overlap completely, which is what convergence looks like (r-hat ≤ 1.003).

<p align="center"><img src="figures/bayes_trace.png" width="100%" alt="Bayesian trace plot"></p>

<p align="center"><img src="figures/bayes_coefficients.png" width="560" alt="Bayesian coefficients"></p>
<p align="center"><img src="figures/bayes_ppc.png" width="100%" alt="Posterior predictive check"></p>

#### Exploratory analysis

<p align="center"><img src="figures/eda_goal_rate_by_context.png" width="100%" alt="Goal rate by context"></p>
<p align="center"><img src="figures/eda_distance_angle.png" width="100%" alt="Distance and angle"></p>
<p align="center"><img src="figures/eda_shot_map.png" width="100%" alt="EDA shot map"></p>

</details>

---

## Model Comparison

All models are scored once on the same **7,428 non-penalty shots from 304 held-out matches** (716 goals). Log loss is the primary metric. StatsBomb's xG (`shot_statsbomb_xg`) is scored on the same shots as the benchmark and is never used as a feature.

| Model | Log loss ↓ | Brier ↓ | ROC AUC ↑ | Predicted goals (actual 716) |
|---|---:|---:|---:|---:|
| Baseline logit (distance + angle) | 0.2770 | 0.0786 | 0.758 | 692 |
| Full logit (all features) | 0.2538 | 0.0719 | 0.808 | 693 |
| Bayesian logit (PyMC) | 0.2538 | 0.0719 | 0.808 | 693 |
| **LightGBM (tuned) — final model** | 0.2502 | 0.0712 | 0.817 | 688 |
| StatsBomb xG | 0.2503 | 0.0709 | 0.818 | 676 |

**How to read this**

- **The baseline** (distance and angle only) is where every xG write-up starts. Adding shot context, assist type and freeze-frame features takes log loss from 0.2770 to 0.2538, closing most of the gap to StatsBomb.
- **LightGBM** gains another 0.0036 by learning interactions the logistic regression can't, such as a header being far worse from 12 yards than from 4. It is level with StatsBomb on log loss and AUC; StatsBomb's Brier score is marginally better.
- **The gap to StatsBomb is not significant.** Resampling the 304 test matches 2,000 times gives a 95% interval for the log loss difference of −0.0035 to +0.0034.
- **The Bayesian model matches the frequentist logistic regression** to four decimals, as it should with 30,000 training shots. It adds uncertainty intervals, not accuracy.
- **Model selection used cross-validation, not the test set.** Five-fold grouped CV on the training matches gave LightGBM 0.2498 ± 0.0035, the full logit 0.2513 ± 0.0043 and the baseline 0.2774 ± 0.0032, so the test set was only used once, for the final scores.
- **Why log loss and not accuracy:** about 90% of shots are misses, so a model that always says "no goal" is 90% accurate and useless. Log loss rewards getting the probability right, which is what every downstream scouting number depends on.

### Does it generalise across leagues?

Each league was held out in turn: models were trained on the other three and tested on it.

| Held-out league | Shots | Full logit | LightGBM | StatsBomb xG | LightGBM − StatsBomb | LightGBM predicted ÷ actual goals |
|---|---:|---:|---:|---:|---:|---:|
| La Liga | 9,071 | 0.2618 | 0.2592 | 0.2555 | +0.0037 | 0.97 |
| Ligue 1 | 8,723 | 0.2561 | 0.2567 | 0.2567 | +0.0000 | 0.99 |
| Premier League | 9,817 | 0.2582 | 0.2564 | 0.2529 | +0.0035 | 1.03 |
| Serie A | 9,877 | 0.2319 | 0.2302 | 0.2299 | +0.0003 | 0.99 |

Hiding a whole league costs only a little accuracy: the gap to StatsBomb moves from about zero to between 0.000 and +0.004. Predicted totals stay within about 3.5% of actual goals in every league. The model over-predicts the Premier League (chances of the same quality were scored less often in England that season) and under-predicts La Liga (where finishing ran hot). **For scouting, this means xG compares fairly across these four leagues without a league adjustment.**

---

## Scouting Results

All player numbers use **out-of-fold xG**: matches are split into five groups, and each group's shots are scored by a model trained on the other four. No player's xG comes from a model that saw his own shots. Penalties are excluded from every finishing and chance metric.

### Player metrics

| Metric | How it's computed | What it tells a scout |
|---|---|---|
| **Non-penalty xG (npxG)** | Sum of model xG on the player's non-penalty shots | How many good chances he gets |
| **xG per shot** | npxG ÷ non-penalty shots | Whether he takes good shots or speculative ones |
| **Goals minus xG** | Non-penalty goals − npxG | Finishing above or below an average player |
| **xA (expected assists)** | Sum of xG on shots that came straight from his key passes | How many good chances he creates for others |

Each is reported as a season total and per 90 minutes in [`results/player_metrics.csv`](results/player_metrics.csv).

**Minimum sample: 900 minutes** (about ten full matches), so one hot month can't top the rankings. **1,358 of 2,176 players qualify**: 327 in the Premier League, 344 in La Liga, 345 in Serie A and 342 in Ligue 1.

### The repeatability test

Each player's season is split into **odd and even match weeks**. Interleaving the weeks means both halves see similar opponents, form and conditions. Each metric is computed in both halves, then correlated across players: near 1 means the metric reflects a stable ability, near 0 means it's mostly noise. The main sample is outfield players with at least **450 minutes in each half**; the result is checked on regular shooters (20+ non-penalty shots in each half) and on forwards only.

| Metric | r (all outfield, n = 1,189) | 95% interval | r (regular shooters, n = 229) | r (forwards only, n = 307) |
|---|---:|---:|---:|---:|
| **Goals minus xG per 90 (finishing)** | -0.01 | -0.06 to 0.05 | 0.05 | 0.02 |
| **Goals minus xG per shot (finishing)** | 0.00 | -0.06 to 0.06 | -0.01 | 0.02 |
| npxG per 90 (chance volume) | 0.80 | 0.77 to 0.82 | 0.68 | 0.59 |
| xA per 90 (chance creation) | 0.68 | 0.65 to 0.71 | 0.65 | 0.51 |
| Shots per 90 | 0.87 | 0.85 to 0.88 | 0.72 | 0.68 |
| xG per shot (shot quality) | 0.34 | 0.29 to 0.39 | 0.69 | 0.48 |
| Goals per 90 | 0.58 | 0.54 to 0.62 | 0.44 | 0.39 |

**Verdict:** within a season, finishing above xG is indistinguishable from noise in every sample and on both scales, while shot volume, chance volume and chance creation are strongly repeatable. This agrees with published soccer analytics work. Two more checks point the same way:

- **xG predicts future goals better than goals do.** Odd-week npxG per 90 correlates 0.65 with even-week goals per 90; odd-week goals per 90 only 0.58.
- **Hot streaks fade.** The 15 players who beat their xG by most in the odd weeks averaged +3.2 goals above xG there and −0.5 in the even weeks. Only Gareth Bale stayed well above his xG (+5.9).

**What this does not show:** half a season gives a player only 20 to 40 shots, so this test can't rule out a *small* real finishing skill for a few elite players. It does show that a single season of over-performance is not evidence of that skill.

### Shortlist: top 10 per league by npxG + xA per 90

The ranking combines the two numbers that proved repeatable: chances a player gets plus chances he creates. Goals are deliberately left out of the ranking. Goalkeepers are excluded. Click a league to expand it; the full table is [`results/shortlist.csv`](results/shortlist.csv).

<details>
<summary><b>Premier League</b></summary>

| # | Player | Team | Position | Minutes | npxG / 90 | xA / 90 | **npxG + xA / 90** | NP goals | Goals − xG |
|--:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Alexis Sánchez | Arsenal | Left Wing | 2,519 | 0.44 | 0.31 | 0.74 | 13 | +0.8 |
| 2 | Christian Benteke | Liverpool | Center Forward | 1,636 | 0.59 | 0.14 | 0.73 | 8 | -2.7 |
| 3 | Mesut Özil | Arsenal | Center Attacking Midfield | 3,135 | 0.21 | 0.45 | 0.66 | 6 | -1.5 |
| 4 | Jamie Vardy | Leicester City | Left Center Forward | 3,267 | 0.51 | 0.14 | 0.65 | 19 | +0.6 |
| 5 | Olivier Giroud | Arsenal | Center Forward | 2,550 | 0.46 | 0.17 | 0.63 | 15 | +1.9 |
| 6 | Wilfried Bony | Manchester City | Center Forward | 1,295 | 0.48 | 0.14 | 0.63 | 4 | -3.0 |
| 7 | Romelu Lukaku | Everton | Center Forward | 3,299 | 0.47 | 0.15 | 0.62 | 17 | -0.3 |
| 8 | Sergio Agüero | Manchester City | Center Forward | 2,423 | 0.53 | 0.08 | 0.60 | 20 | +5.8 |
| 9 | Daniel Sturridge | Liverpool | Center Forward | 1,022 | 0.53 | 0.06 | 0.59 | 8 | +2.0 |
| 10 | Theo Walcott | Arsenal | Left Wing | 1,433 | 0.47 | 0.11 | 0.59 | 5 | -2.6 |

</details>

<details>
<summary><b>La Liga</b></summary>

| # | Player | Team | Position | Minutes | npxG / 90 | xA / 90 | **npxG + xA / 90** | NP goals | Goals − xG |
|--:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Luis Suárez | Barcelona | Center Forward | 3,243 | 0.71 | 0.32 | 1.03 | 37 | +11.3 |
| 2 | Lionel Messi | Barcelona | Right Wing | 2,807 | 0.56 | 0.42 | 0.98 | 23 | +5.4 |
| 3 | Karim Benzema | Real Madrid | Center Forward | 2,019 | 0.83 | 0.14 | 0.98 | 24 | +5.3 |
| 4 | Neymar | Barcelona | Left Wing | 3,139 | 0.53 | 0.42 | 0.95 | 19 | +0.6 |
| 5 | Gareth Bale | Real Madrid | Right Wing | 1,777 | 0.49 | 0.35 | 0.84 | 19 | +9.3 |
| 6 | Cristiano Ronaldo | Real Madrid | Left Wing | 3,283 | 0.69 | 0.15 | 0.84 | 29 | +4.0 |
| 7 | Kévin Gameiro | Sevilla | Center Forward | 2,162 | 0.56 | 0.20 | 0.76 | 12 | -1.4 |
| 8 | Imanol Agirretxe | Real Sociedad | Center Forward | 1,204 | 0.67 | 0.06 | 0.72 | 13 | +4.1 |
| 9 | Miku Fedor | Rayo Vallecano | Center Forward | 1,596 | 0.54 | 0.14 | 0.68 | 9 | -0.5 |
| 10 | Álvaro Negredo | Valencia | Center Forward | 1,218 | 0.41 | 0.23 | 0.65 | 5 | -0.6 |

</details>

<details>
<summary><b>Serie A</b></summary>

| # | Player | Team | Position | Minutes | npxG / 90 | xA / 90 | **npxG + xA / 90** | NP goals | Goals − xG |
|--:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Gonzalo Higuaín | Napoli | Center Forward | 3,046 | 0.70 | 0.07 | 0.77 | 33 | +9.4 |
| 2 | Paulo Dybala | Juventus | Right Center Forward | 2,513 | 0.34 | 0.31 | 0.65 | 13 | +3.4 |
| 3 | Edin Džeko | AS Roma | Center Forward | 2,068 | 0.53 | 0.08 | 0.61 | 6 | -6.2 |
| 4 | Lorenzo Insigne | Napoli | Left Wing | 2,636 | 0.28 | 0.32 | 0.60 | 10 | +1.7 |
| 5 | Stevan Jovetić | Inter Milan | Left Center Forward | 1,573 | 0.42 | 0.13 | 0.56 | 5 | -2.4 |
| 6 | Josef Martínez | Torino | Left Center Forward | 985 | 0.50 | 0.06 | 0.56 | 3 | -2.5 |
| 7 | Álvaro Morata | Juventus | Left Center Forward | 1,534 | 0.40 | 0.16 | 0.55 | 6 | -0.7 |
| 8 | Nikola Kalinić | Fiorentina | Center Forward | 2,705 | 0.50 | 0.04 | 0.54 | 12 | -3.0 |
| 9 | Antonio Di Natale | Udinese | Right Center Forward | 1,208 | 0.27 | 0.27 | 0.54 | 1 | -2.7 |
| 10 | Ciro Immobile | Torino | Left Center Forward | 1,378 | 0.41 | 0.12 | 0.53 | 5 | -1.3 |

</details>

<details>
<summary><b>Ligue 1</b></summary>

| # | Player | Team | Position | Minutes | npxG / 90 | xA / 90 | **npxG + xA / 90** | NP goals | Goals − xG |
|--:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Zlatan Ibrahimović | Paris Saint-Germain | Center Forward | 2,526 | 0.78 | 0.28 | 1.06 | 31 | +9.2 |
| 2 | Ángel Di María | Paris Saint-Germain | Right Wing | 2,081 | 0.28 | 0.61 | 0.89 | 10 | +3.6 |
| 3 | Edinson Cavani | Paris Saint-Germain | Left Wing | 2,370 | 0.66 | 0.11 | 0.77 | 19 | +1.7 |
| 4 | Javier Pastore | Paris Saint-Germain | Right Center Midfield | 902 | 0.26 | 0.43 | 0.69 | 2 | -0.6 |
| 5 | Alexandre Lacazette | Lyon | Center Forward | 3,072 | 0.56 | 0.10 | 0.66 | 19 | -0.1 |
| 6 | Rachid Ghezzal | Lyon | Right Wing | 1,670 | 0.25 | 0.34 | 0.59 | 8 | +3.4 |
| 7 | Alassane Pléa | OGC Nice | Left Center Forward | 1,430 | 0.42 | 0.16 | 0.58 | 6 | -0.7 |
| 8 | Michy Batshuayi | Olympique de Marseille | Center Forward | 3,053 | 0.51 | 0.08 | 0.58 | 15 | -2.1 |
| 9 | Wissam Ben Yedder | Toulouse | Center Forward | 2,965 | 0.46 | 0.11 | 0.57 | 15 | -0.3 |
| 10 | Lucas Moura | Paris Saint-Germain | Right Wing | 2,311 | 0.32 | 0.23 | 0.56 | 8 | -0.3 |

</details>

### Three players, in plain language

**Luis Suárez (Barcelona): elite on the numbers that repeat.** He scored 37 non-penalty goals, but the case for him doesn't depend on them. He got **25.7 xG worth of chances, the most of any player in the four leagues**, and created another 11.5 xA (6th). His average shot was worth 0.19 xG, which is high for a striker taking 134 shots. Take away his +11.3 finishing surplus, which the repeatability test says not to count on, and he is still the most productive attacker in the data. A fair forecast at average finishing is about 26 non-penalty goals, which is still elite.

**Edin Džeko (Roma): the buy-low candidate.** He scored 6 non-penalty goals from 12.2 xG, 6.2 below his chances and one of the worst finishing seasons in the data. A goals-only view would write him off. But his **npxG per 90 ranked 2nd in Serie A** (3rd on npxG + xA), and his map shows a steady supply of big chances around the six-yard box. Chance volume repeats (r = 0.80) and finishing doesn't (r ≈ 0), so the bad part of his season is the part most likely to bounce back. *(Outside this dataset, for what it's worth: Džeko was Serie A's top scorer the following season, with 29 goals.)*

**Mesut Özil (Arsenal): the creator.** His own shooting is modest (6 goals), so a goals-based scout might miss him. He set up **142 shots worth 15.6 xA, the most of all 1,358 qualified players**, mostly central chances inside the box. His 19 assists ran ahead of his xA because his teammates finished well, which shouldn't be counted on. The 15.6 xA is the repeatable number to pay for.

**Reading the shortlist as a whole:** big clubs dominate. Five of Ligue 1's top ten play for PSG, Barcelona and Real Madrid take six of La Liga's ten, and Arsenal has four in the Premier League. Strong teams create more chances, so these numbers partly reflect team quality. The per-league view still surfaces players at smaller clubs who rate well on the repeatable numbers, which is where xG-based scouting adds the most value.

---

## Method

### Data

StatsBomb's free open data for the **four complete 2015/16 league seasons** in the public release. 2015/16 is the only season with full leagues *and* freeze frames in the free data; later seasons in the release cover single teams or tournaments. Bundesliga 2015/16 (34 matches) and MLS 2023 (6 matches) were skipped as too small to model.

| League | Matches | Shots | Penalties | Goals from shots |
|---|---:|---:|---:|---:|
| Premier League | 380 | 9,908 | 91 | 988 |
| La Liga | 380 | 9,168 | 97 | 1,014 |
| Serie A | 380 | 9,998 | 121 | 951 |
| Ligue 1 | 377 | 8,814 | 91 | 916 |
| **Total** | **1,517** | **37,888** | **400** | **3,869** |

- **Non-penalty shots (the modelling set):** 37,488, of which 9.5% were scored.
- **Penalties:** 400, of which 75% were scored. They get a **flat xG of 0.754**, their conversion rate in the training matches. Their xG barely varies and they would distort the open-play model.
- **Players and minutes:** 2,176 players across 42,096 player-match rows. Minutes come from the Starting XI, Substitution and red-card events, using StatsBomb's running match clock.
- **Names and positions:** common names (e.g. "Cristiano Ronaldo") and nationality come from the match lineups. Each player's position is his most frequent position across his on-ball events.
- **Loading:** `src/load_data.py` uses `statsbombpy` to look up the competitions by name, then downloads every match's events and lineup once (about 3,000 calls) and caches each match as Parquet. Later runs read from the cache.

**Three facts from the exploratory analysis** ([notebook 01](notebooks/01_data_and_eda.ipynb)):

1. **Distance dominates.** 58% of non-penalty shots come from inside the box and are scored 14.0% of the time, against 3.4% from outside. Within 6 yards it's 44.6%; beyond 30 yards, under 2%.
2. **Raw goal rates mislead.** Headers are scored more often than shots with the feet overall (10.7% vs 9.2%), but only because they're taken closer (median 9.7 vs 21.5 yards). At the same distance they're far worse: from 6 to 12 yards, 10.5% vs 26.5%.
3. **Counter-attacks produce the best chances:** 15.5% of shots from counters are scored, against 9.5% overall. Direct free kicks are the worst common type at 6.5%.

### Features

Every non-penalty shot is turned into **27 numeric features** in [`src/features.py`](src/features.py):

| Group | Features |
|---|---|
| **Geometry (2)** | Distance to the goal centre (120, 40); the angle between the two posts as seen from the shot |
| **Body part (2)** | Header, other (reference: foot) |
| **Shot type (1)** | Direct set piece: free kicks plus the 7 shots straight from a corner (reference: open play) |
| **Play pattern (7)** | From counter, corner, free kick, throw-in, goal kick, keeper, kick-off (reference: regular play) |
| **Shot flags (6)** | First time, under pressure, one-on-one, open goal, follows a dribble, won an aerial duel |
| **Assist type (5)** | From the key pass: pass, cross, through ball, cut-back, set piece (reference: no key pass, e.g. rebounds and solo runs) |
| **Freeze frame (4)** | Opposing outfield players inside the triangle between the ball and the posts; distance to the nearest one (capped at 10 yards); the keeper's distance off his line; a flag for the 32 shots with no keeper in the frame |

The shot angle uses the posts at (120, 36) and (120, 44):

$$\theta = \arctan\left(\frac{8\,(120 - x)}{(120 - x)^2 + (y - 40)^2 - 16}\right)$$

adding π when the denominator is negative (very close shots), so the angle stays between 0 and π. The code uses `arctan2`, which does both steps at once.

`shot_statsbomb_xg` and the shot outcome are **never** features; a test enforces it.

### Train/test split

- **Split by match, not by shot.** 20% of matches (304) are held out as the test set, so no game has shots on both sides. Shots from the same match share game state, teams and conditions, and splitting by shot would leak that into the test score.
- **Grouped cross-validation.** All model selection and tuning uses 5-fold `GroupKFold` on `match_id` inside the other 80% (1,213 matches, 30,060 shots).
- **Robustness:** a second evaluation trains on three leagues and tests on the fourth, for each league.
- **Final scores:** each model is refit on all training matches and scored once on the test set.

### Models

| Model | Why it's in the project | Details |
|---|---|---|
| **Logistic regression, distance + angle** | The baseline every xG write-up starts from | `statsmodels` Logit |
| **Logistic regression, all features** | Interpretable coefficients to explain to a scout | `statsmodels` Logit with standard errors and odds ratios |
| **LightGBM** | The strongest predictor | Random search over 40 settings (leaves, minimum leaf size, row and column subsampling, L2 penalty), scored by grouped-CV log loss, with early stopping per fold to pick the number of trees. Chosen: 15 leaves, 245 trees, learning rate 0.03, L2 = 20. Explained with SHAP. |
| **Bayesian logistic regression** | Coefficients with uncertainty intervals | PyMC, standardised features, Normal(0, 1) priors on the coefficients and Normal(0, 2.5) on the intercept, default NUTS sampler, 4 chains × 1,000 draws |

**The final model is LightGBM**, chosen on cross-validation. It produces every scouting number.

**Bayesian model diagnostics** ([notebook 03](notebooks/03_bayesian_xg.ipynb)):

- **Convergence:** r-hat ≤ 1.003 for every parameter, bulk ESS ≥ 3,939, zero divergences, about 30 seconds of sampling.
- **Posterior predictive check:** actual training goals (2,853) sit inside the range of simulated seasons (2,709 to 2,980), as does the goal rate in five of six distance bands. The exception is shots from 0 to 6 yards, where the model is too optimistic (simulated 45 to 52%, actual 44.4%). A model that is linear in distance and angle can't bend enough at point-blank range, which is part of why LightGBM does better.
- **What a 94% interval means:** given the data and the priors, there is a 94% probability that the feature's true effect lies inside it. The header interval sits entirely below zero, so we can be confident headers are harder to score than shots with the feet from the same spot. An interval that crosses zero, like "from a throw-in", means the data can't tell whether that factor helps or hurts.

### Evaluation

All metrics are computed on the held-out test set:

- **Log loss** (primary) and **Brier score**
- **ROC AUC**
- **A calibration curve**: binned predicted xG against the actual goal rate, with 95% intervals
- **The same metrics for StatsBomb's xG** on the same shots, as the benchmark
- **A match-level bootstrap** (2,000 resamples of the 304 test matches) for the log loss gap to StatsBomb

---

## Limitations

- **One season.** Every result comes from 2015/16. Repeatability especially would be better tested across several seasons, where a small real finishing skill might show up.
- **European leagues, not MLS.** The model is trained on the top four European leagues of 2015/16. Applying it to MLS assumes chance quality behaves the same way there; the league holdout suggests it transfers across these four, but MLS is untested.
- **No tracking data.** Freeze frames show where players stood but not how fast they were moving, which way they faced, or where the ball came from in the air. Tracking data would add pace, body orientation, pressure intensity and off-ball runs.
- **Freeze frames only at the moment of the shot.** They capture the defence when the shot is struck, not the build-up. xA only credits the final pass, so earlier passes and dribbles that created the chance get nothing.
- **Team quality is not adjusted for.** Players at dominant clubs get more and better chances. The shortlist partly reflects team strength.
- **StatsBomb's training data is unknown.** "Level with StatsBomb" is a comparison on these shots, not proof the model would match theirs everywhere.
- **Smaller approximations:** minutes use the running match clock, so stoppage time is handled approximately; position is the most frequent position in a player's events; penalties get one flat xG; the half-season repeatability samples are small for finishing; and the logistic models overrate point-blank shots (see the posterior predictive check).

---

## Next Steps

- **MLS extension.** [American Soccer Analysis](https://www.americansocceranalysis.com/) publishes free MLS shot and player xG through its [`itscalledsoccer`](https://github.com/American-Soccer-Analysis/itscalledsoccer) Python package. Running the same repeatability test on MLS players would show whether the finishing result holds in North America, and would turn the method into a practical tool for MLS recruitment.
- **Hierarchical Bayesian finishing model.** In PyMC, give each player a finishing effect drawn from a shared distribution. Players with few shots get pulled toward average, which is exactly how a careful scout should treat a striker with 15 shots, and it would show whether any players have a finishing skill that survives the shrinkage.
- **Team view.** Compare each team's xG for and against with its actual goals and points to show which teams over- or under-performed.
- **Team-strength adjustment** for player numbers, so a forward at Toulouse can be compared fairly with one at PSG.
- **Multi-season repeatability,** adding more StatsBomb or other seasons to measure year-to-year rather than half-to-half stability.
- **Interactive app.** A small Streamlit app where a user picks a player and sees his shot map and metrics. The shot-map code in `src/viz.py` is already reusable.

---

## How to Run It

Requires **Python 3.12**. From a fresh clone:

```bash
git clone https://github.com/devartid/soccer-xg-scouting.git
cd soccer-xg-scouting
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

**1. Download and cache the data** (about 10 to 15 minutes the first time; about 3,000 API calls, about 800 MB on disk, and safe to stop and re-run since it resumes where it left off):

```bash
python -m src.load_data
```

This prints the match and shot counts per league and writes `data/cache/shots.parquet`, `minutes.parquet`, `positions.parquet` and `player_names.parquet`.

**2. Run the tests:**

```bash
python -m pytest
```

**3. Run the notebooks in order** (about 7 minutes in total; notebook 02 takes the longest because of the LightGBM tuning):

```bash
for nb in notebooks/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
```

Or open them interactively with `jupyter lab` from the repository root. Each notebook regenerates its figures in `figures/` and its tables in `results/`. Notebooks 03 and 04 read files written by notebook 02 (the model comparison table and the tuned settings in `results/final_model.json`), so run them in order.

**Just want the results?** Everything the README shows is already committed: charts in [`figures/`](figures/), tables in [`results/`](results/), and executed notebooks with their outputs in [`notebooks/`](notebooks/).

---

## Repository Structure

```text
soccer-xg-scouting/
├── README.md
├── xG_Player_Scouting_Report.pdf  # full research-style report
├── requirements.txt              # pinned versions, Python 3.12
├── pytest.ini
├── .gitignore                    # ignores data/raw and data/cache
├── .github/workflows/tests.yml   # runs pytest on every push
├── assets/
│   └── statsbomb-logo.png        # StatsBomb logo, as their open-data terms request
├── src/
│   ├── __init__.py
│   ├── load_data.py              # download + cache StatsBomb events and lineups; build shots, minutes, positions, names
│   ├── features.py               # distance, angle, context, assist type and freeze-frame features
│   ├── models.py                 # match split, metrics, calibration, grouped CV, logit, LightGBM tuning, bootstrap
│   ├── scouting.py               # out-of-fold xG, player metrics, split-half repeatability test
│   └── viz.py                    # shared chart style and shot-map helpers
├── notebooks/
│   ├── 01_data_and_eda.ipynb
│   ├── 02_xg_model.ipynb
│   ├── 03_bayesian_xg.ipynb
│   └── 04_scouting.ipynb
├── tests/
│   └── test_features.py
├── figures/                      # every PNG used in this README
├── results/                      # model comparison, CV, tuning, league holdout, player and shortlist tables (CSV)
└── data/                         # created by src/load_data.py, not committed
    ├── raw/                      # events/ and lineups/: one Parquet file per match
    └── cache/                    # shots, minutes, positions, player names
```

**Result files**

| File | Contents |
|---|---|
| `results/model_comparison.csv` | Test-set log loss, Brier, AUC and predicted goals for all five models |
| `results/cv_results.csv` | Grouped cross-validation scores used for model selection |
| `results/lgbm_tuning.csv` | All 40 LightGBM settings tried, ranked by CV log loss |
| `results/final_model.json` | The chosen LightGBM settings and the flat penalty xG |
| `results/league_holdout.csv` | Train-on-three, test-on-the-fourth results per league and model |
| `results/bayes_coefficients.csv` | Posterior means, 94% HDIs, r-hat and ESS for every coefficient |
| `results/player_metrics.csv` | All 1,358 qualified players: totals and per-90 metrics |
| `results/repeatability.csv` | Split-half correlations and 95% intervals for every metric and sample |
| `results/shortlist.csv` | Top 10 per league by npxG + xA per 90 |

---

## Notebook Workflow

| Notebook | Purpose |
|---|---|
| [**01 — Data and EDA**](notebooks/01_data_and_eda.ipynb) | Match and shot counts; goal rates overall and by body part, shot type and play pattern; distance and angle distributions; shot-location and goal-rate maps; the header trap; three facts about the data. |
| [**02 — xG Model**](notebooks/02_xg_model.ipynb) | Match-based split; baseline and full logistic regression with grouped CV; odds-ratio chart; calibration; LightGBM tuning and SHAP; final-model choice; bootstrap gap to StatsBomb; league holdout. |
| [**03 — Bayesian xG**](notebooks/03_bayesian_xg.ipynb) | PyMC logistic regression with Normal(0, 1) priors; convergence diagnostics and trace plots; coefficients with 94% intervals; posterior predictive check; test-set metrics. |
| [**04 — Scouting**](notebooks/04_scouting.ipynb) | Out-of-fold xG for every shot; player metrics with the 900-minute minimum; goals vs xG; the split-half repeatability test with robustness checks; the shortlist, the xG shot map and the player shot maps. |

---

## Tests

`python -m pytest` runs 15 checks in [`tests/test_features.py`](tests/test_features.py), aimed at the mistakes that would quietly ruin an xG model:

- **Geometry:** distance and angle give known values for known points (a shot from (108, 40) is 12 yards out at 36.87°), match the spec's formula including the +π case, are symmetric, and stay between 0 and π.
- **No leakage:** `shot_statsbomb_xg`, `shot_outcome` and `is_goal` are never in the feature set, and the feature builder refuses penalties.
- **No penalties in training:** the open-play data, and the training split built from it, contain no penalties.
- **No match on both sides:** the train and test sets share no `match_id`, and the test set is 20% of matches.
- **Freeze-frame and assist logic** give the right answers on hand-built examples.

Most tests use small hand-made shots and run on a fresh clone. The three that check the real data are skipped until `python -m src.load_data` has been run. A GitHub Actions workflow ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) installs the pinned requirements and runs the suite on every push; the badge at the top shows the latest result.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.12 |
| Data | statsbombpy, pandas, NumPy, PyArrow (Parquet cache) |
| Modelling | scikit-learn (GroupKFold, metrics), statsmodels (logistic regression), LightGBM |
| Explainability | SHAP |
| Bayesian | PyMC (NUTS), ArviZ (diagnostics) |
| Visualisation | Matplotlib, mplsoccer (pitches and shot maps) |
| Testing | pytest |
| Environment | Jupyter, nbconvert, Git/GitHub |

---

## Interpretation

This is a predictive analysis, **not a causal study**. The model's coefficients and SHAP values describe associations given the other features. For example, "under pressure" comes out slightly positive because pressured shots tend to happen in dangerous areas, not because pressure helps. They explain the model, not how to coach a player. Player numbers describe one season, in one team context, and should be one input to a scouting decision alongside video, medical and character assessments, not a replacement for them.

---

## Data Credit

<p align="left"><a href="https://statsbomb.com"><img src="assets/statsbomb-logo.png" width="260" alt="StatsBomb"></a></p>

Data provided by **StatsBomb** through the [StatsBomb Open Data](https://github.com/statsbomb/open-data) repository, and accessed with [`statsbombpy`](https://github.com/statsbomb/statsbombpy). StatsBomb makes this data freely available for research and public football analytics, and asks that any published work name StatsBomb as the data source and show its logo, as done here. The raw data is not redistributed in this repository; `src/load_data.py` downloads it from StatsBomb's public repository. StatsBomb's own xG values are used only as a benchmark.
