# Statistics and EDA

Jupyter notebooks and python codes to present classical statistics: distributions, hypothesis tests, correlation.

See [concepts/maths.md](https://jbcodeforce.github.io/ML-studies/concepts/maths/).

## Notebooks

### Core concepts

- **Distributions.ipynb** — Plots and generates the classical distributions with numpy/scipy: uniform, normal/Gaussian (PDF and random values), exponential PDF ("power law"), binomial PMF, and Poisson PMF (with a "500 visits/day, odds of 550" example).

- **MeanMedianMode.ipynb** — Mean vs. median vs. mode with numpy: fake income data (normal, mean 27,000, std 15,000, 10,000 points) with a histogram; mean and median; then a $1B outlier added — the mean gets pulled while the median stays put. Ends with the mode of fake age data for 500 people (scipy).

- **StdDevVariance.ipynb** — Standard deviation and variance: histogram of normally distributed incomes (mean 100.0, std 10.0, 10,000 points), `std()` and `var()`; activity: change the normal parameters and relate the new shape to std/variance.

- **Percentiles.ipynb** — Percentiles: histogram of normal data (mean 1, std 0.5, 10,000 points), `np.percentile` for the 50th (median), 90th and 20th percentiles; activity: experiment with the parameters and see their effect.

- **Moments.ipynb** — Moments: first moment (mean ≈ 0), second (variance), third (skew ≈ 0 for centered data) and fourth (kurtosis ≈ 0 for normal); activity: shift the distribution to centered around 10 and observe that skew stays near zero — skew describes shape, not offset.

- **CovarianceCorrelation.ipynb** — Covariance and correlation, hand-rolled: deviations from the mean, dot product (with n−1 normalization) and correlation (divided by the two standard deviations) for page-speed vs. purchase amount — independent data gives near-zero covariance, a functionally linked case gives a strong inverse relationship, and a perfectly linear relationship gives a correlation near −1. Compares against `np.cov`/`np.corrcoef` and notes correlation does not imply causation.

- **TTest.ipynb** — T-tests and p-values: A/B test intuition on random order-amount sets A and B (B slightly higher); t-statistic and p-value as significance measures; identical-distribution case (10k and 1M samples); self-comparison (t = 0, p = 1); the p-value threshold as a judgment call. Activity: experiment with different distributions for A and B.

### Exercises

- **MeanMedianExercise.ipynb** — Guided exercise: find the mean and median of random e-commerce transaction spend data; add an outlier and see its effect on each (mean pulled up, median robust).

- **ConditionalProbabilityExercise.ipynb** — Conditional probability exercise: 100,000 fake people across age decades (20s–70s) with age-dependent purchase probability (age/100); computes P(purchase | 30s), P(30s), P(purchase), P(30s, purchase) and verifies P(E|F) = P(E,F)/P(F). Assignment: make purchase probability independent of age (fixed 0.4) and confirm the conditional probability matches the unconditional one.

- **PoliticsExercise.ipynb** — Keras exercise: predict a US congressman's party (Democrat/Republican) from 17 votes in 1984. Loads the CSV, drops rows with missing votes, encodes y/n → 1/0, trains a small MLP (32 → 16 → 1 sigmoid) and evaluates with scikit-learn `cross_val_score` (10-fold) — ~91% accuracy.

## Scripts

- **gifted_people.py** — Reproduces the Medium article "How Many Gifted People Live in the United States?": models IQ as a normal distribution (mean 100, std 15), computes the tail probability for "gifted" (IQ >= 130), multiplies by the US population to estimate the number of gifted people, and plots the bell curve with the gifted tail shaded (saved as `gifted_people.png`).

## Environment

Notebooks: `jupyter/.venv`.
