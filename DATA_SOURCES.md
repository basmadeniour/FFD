# Sources of the real-data pairs

13 (x, y) pairs from 9 public datasets, used in the pilot of stage A4. They are loaded by the notebook (cell "real-data pilot") and cached as `notebook/data/<name>.csv` with columns `x`, `y`. Rows with missing values in the two columns are dropped. The expected shape of each pair was written before the run.

| File | Dataset (access) | x → y | Rows | Note |
|---|---|---|---|---|
| `diabetes_bmi.csv`, `diabetes_s5.csv` | Diabetes (scikit-learn `load_diabetes`) | bmi → target; s5 → target | 442 | Efron, Hastie, Johnstone and Tibshirani (2004), Least Angle Regression; features are mean-centred and scaled by scikit-learn |
| `boston_lstat.csv`, `boston_rm.csv` | Boston housing (`pydataset`, from R `MASS`) | lstat → medv; rm → medv | 506 | Harrison and Rubinfeld (1978). Widely discussed for a problematic derived variable (`B`), which is not used here; scikit-learn removed the dataset for that reason. Consider replacing it before publication |
| `mtcars_wt.csv`, `mtcars_hp.csv` | mtcars (`pydataset`, from R `datasets`) | wt → mpg; hp → mpg | 32 | Henderson and Velleman (1981) |
| `cars_speed.csv` | cars (`pydataset`, from R `datasets`) | speed → dist | 50 | Ezekiel (1930) |
| `trees_girth.csv` | trees (`pydataset`, from R `datasets`) | Girth → Volume | 31 | Ryan, Joiner and Ryan (1976) |
| `airq_temp.csv`, `airq_wind.csv` | airquality (`pydataset`, from R `datasets`) | Temp → Ozone; Wind → Ozone | 116 | New York, May to September 1973; rows with missing Ozone dropped |
| `prestige_inc.csv` | Prestige (`pydataset`, from R `carData`) | income → prestige | 102 | Canadian occupations, 1971 census |
| `faithful_wait.csv` | faithful (`pydataset`, from R `datasets`) | waiting → eruptions | 272 | Old Faithful geyser; Azzalini and Bowman (1990) |
| `diamonds_carat.csv` | diamonds (`pydataset`, from R `ggplot2`) | carat → price | 1,500 | Random sample of 1,500 rows with `random_state=0` from the full table |

**Licences.** The original sources have their own terms (scikit-learn: BSD-3-Clause; the R datasets come from the R packages named above, mostly GPL-licensed packages that bundle public data). The files are included only so that the pilot can be reproduced. Check each source's terms before redistributing them elsewhere.

**Status.** The citations were written from the author's and the assistant's knowledge of these standard datasets and were not re-checked against the primary sources in this session; verify them before they go into the paper.
