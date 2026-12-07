# Linear Regression on the Speed Dating Dataset

This project asks what makes someone like their speed dating partner. It models the overall rating `like` (1–10), which each participant gives after a 4-minute date, as a linear function of how they rated the partner on six attributes and of context variables such as age difference, shared race and shared interests.

The full analysis is in [`Project_Regression_SpeedDating.ipynb`](Project_Regression_SpeedDating.ipynb).

## Key findings

- **The partner's looks matter most.** Attractiveness (`attr`) is the strongest predictor by a wide margin. Next come shared interests (`shar`), fun (`fun`) and the rater's guess that the partner likes them back (`prob`). Standardized coefficients: `attr` 0.65, `shar` 0.41, `fun` 0.41, `prob` 0.23, `intel` 0.17, `sinc` 0.15.
- **Three ratings explain most of the variance.** `attr`, `fun` and `shar` explain 57% of the variance of `like` at new events. All 12 variables together reach R² = 0.63 on the test set (MSE 1.28, against 3.46 when every date is predicted with the mean).
- **Context barely matters.** Measured similarity of hobbies (`int_corr`), being the same race, age difference and expected happiness add almost nothing once the ratings are known.
- **Perceived shared interests are not the same as real ones.** `shar` correlates 0.63 with `like`, but the similarity of interests measured before the event correlates only 0.04. This points to a halo effect or reverse causality.
- **Raters use the scale very differently.** The rater's identity alone explains about a third of the variance of `like`.
- **The first date of the evening gets higher ratings** than later dates at the same event.
- **Ridge regression gives only a small gain.** With λ chosen by grouped cross-validation, test MSE improves by less than 0.5%. That is expected when there are many more rows than parameters, though regularization helps more when training data is scarce.

## Contents

| Task | Topic |
|---|---|
| 1 | Data loading and cleaning: Latin-1 encoding, numbers with thousands separators, imputation by participant mean |
| 2 | Exploration: rating distributions, per-rater boxplots, effects over the evening, conditional means, correlation heatmaps |
| 3 | Correlations with `like`, perceived vs. measured shared interests, same-race effects by sex |
| 4 | A `LinRegModel` class written from scratch (closed-form least squares, MSE, R²) |
| 5 | Train/test split by event (waves 1–5 and 10–15 vs. 16–21), comparison of predictor sets A–D, residual analysis (scale-location and Q-Q plots) |
| 6 | A `RidgeRegModel` class written from scratch, λ scans, the bias–variance trade-off |
| Summary | Stated vs. revealed preferences by sex, and recommendations for participants and organizers |
| Bonus | Check against scikit-learn, choosing λ with `GroupKFold` cross-validation |

## Data

`Speed Dating Data.csv` comes from the speed dating experiment run by Fisman, Iyengar, Kamenica and Simonson at Columbia Business School (2002–2004). It has 8,378 rows (one per participant per date) and 195 columns. The file is encoded in Latin-1, so read it with `encoding='ISO-8859-1'`.

> Fisman, R., Iyengar, S. S., Kamenica, E., & Simonson, I. (2006). *Gender Differences in Mate Selection: Evidence from a Speed Dating Experiment.* The Quarterly Journal of Economics, 121(2), 673–697.

## How to run

```bash
git clone https://github.com/Htinhtin004/speed-dating-regression.git
cd speed-dating-regression
pip install -r requirements.txt
jupyter notebook Project_Regression_SpeedDating.ipynb
```

The notebook expects the CSV in the same folder with the name `Speed Dating Data.csv`.

## Tools

Python 3, pandas, NumPy, Matplotlib, scikit-learn.
