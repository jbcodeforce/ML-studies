"""
How many gifted people live in the France?

A demonstration based on the idea behind the article:
  https://medium.com/data-science-collective/how-many-gifted-people-live-in-the-united-states-57a732b8f525

IQ scores are modeled as a normal distribution with a mean of 100 and a
standard deviation of 15. A "gifted" IQ is defined as >= 130 (two standard
deviations above the mean). The probability of being gifted is the area in
the far right tail of the bell curve; multiplying that probability by the
any population number gives the estimated number of gifted people.
"""

import numpy as np
# normal distribution functions
from scipy.stats import norm
import matplotlib

# matplotlib.use("Agg")  # save figure to a file instead of opening a window
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Assumptions (edit as needed)
# ---------------------------------------------------------------------------
MEAN_IQ = 100.0
STD_IQ = 15.0
thresholds = [130, 145, 160]
colors = ["#54A24B", "#F58518", "#E45756"]
US_POPULATION = 340_000_000  # approximate; update as needed
FRANCE_POPULATION = 67_000_000  # approximate; update as needed
# Vertical label offsets (top to bottom):
label_offsets = [100, 77, 17]

# ---------------------------------------------------------------------------
# Represents the range of IQ scores for plotting the distribution
# linspace() method to generate 2,000 evenly spaced values over a score range of 40 to 180.
# ---------------------------------------------------------------------------
x = np.linspace(40, 180, 2000)
# ---------------------------------------------------------------------------
# Tail probability: the probability of being gifted
# probability density function (PDF) for the normal distribution
# ---------------------------------------------------------------------------
pdf = norm.pdf(x, MEAN_IQ, STD_IQ)

GIFTED_THRESHOLD = thresholds[0]
z_score = (GIFTED_THRESHOLD - MEAN_IQ) / STD_IQ

p_gifted = 1.0 - norm.cdf(z_score)
n_gifted = p_gifted * US_POPULATION
n_gifted_france = p_gifted * FRANCE_POPULATION

print("IQ distribution: mean = %.1f, std = %.1f" % (MEAN_IQ, STD_IQ))
print("Gifted threshold: IQ >= %.1f (z = %.1f)" % (GIFTED_THRESHOLD, z_score))
print("P(gifted)  = %.4f  (%.2f%% of the population)" % (p_gifted, 100 * p_gifted))
print("US population: %s" % format(US_POPULATION, ","))
print("Estimated gifted people: %s (%.2f%% of the US population)"
      % (format(int(round(n_gifted)), ","), 100 * p_gifted))
print("France population: %s" % format(FRANCE_POPULATION, ","))
print("Estimated gifted people: %s (%.2f%% of the France population)"
      % (format(int(round(n_gifted_france)), ","), 100 * p_gifted))

# ---------------------------------------------------------------------------
# How rare is it really? A few more thresholds for comparison
# ---------------------------------------------------------------------------
print()
print("USA Threshold comparison:")
for threshold, label in [(115, "above average"), (130, "gifted"), (145, "genius")]:
    z = (threshold - MEAN_IQ) / STD_IQ
    p = 1.0 - norm.cdf(z)
    print("  IQ >= %-3d (%-14s): %6.2f%%  -> ~%s people"
          % (threshold, label, 100 * p, format(int(round(p * US_POPULATION)), ",")))

# ---------------------------------------------------------------------------
# Plot the bell curve with the gifted tail shaded
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(x, pdf, color="black", linewidth=2,
        label="IQ Distribution (%.0f, %.0f)" % (MEAN_IQ, STD_IQ))

# Define threshold lines and annotations:
for threshold, color, dy in zip(
        thresholds,
        colors,
        label_offsets):

    # Calculate threshold probability from bell curve:
    p = 1 - norm.cdf(threshold, MEAN_IQ, STD_IQ)
    count = p * US_POPULATION

    ax.axvline(threshold,
               color=color,
               linestyle="--",
               linewidth=2)

    y = norm.pdf(threshold, MEAN_IQ, STD_IQ)

    ax.scatter(threshold,
               y,
               color=color,
               s=50,
               zorder=5)

    odds = round(1 / p)

    label = (f"IQ ≥ {threshold}\n"
             f"{p:.3%} of Americans\n"
             f"{count:,.0f} people\n"
             f"≈ 1 in {odds:,}")

    ax.annotate(label, 
                xy=(threshold, y),
                xytext=(10, dy),
                textcoords="offset points",
                fontsize=9,
                color=color,
                bbox=dict(facecolor="white",
                          edgecolor=color,
                          alpha=0.9))

# Shade the gifted region of curve:
gifted_cutoff = 130

ax.fill_between(x, 
                pdf,
                where=(x >= gifted_cutoff),
                color=colors[0],
                alpha=0.25,
                label="Gifted Range (IQ ≥ 130)")




# Format the figure:
ax.set_title("How many gifted people live in the United States?",
             fontsize=18, pad=15)

ax.set_xlabel("IQ Score", fontsize=12)

ax.set_ylabel("Probability Density", fontsize=12)

ax.set_xlim(40, 180)

ax.legend(fontsize=14)

ax.grid(alpha=0.25, linestyle=":")

plt.tight_layout()
plt.show()
fig.savefig("gifted_people.png", dpi=150)
print()
print("Plot saved to gifted_people.png")
