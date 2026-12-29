---
title: "Mathematical foundations"
source: local-import
ingested: 2026-06-19
tags: []
type: article
compiled: false
---

# Mathematical & Statistical foundations

## Covariance

Covariance measures how much two random variables change together.

![\Large cov(x,y)=\sum_{i}^{} (x_{i} - u_{x})(y_{i} - u_{y})](https://latex.codecogs.com/svg.latex?cov(x,y)=\sum_{i}^{} (x_{i} - u_{x})(y_{i} - u_{y}))

* Positive: Variables tend to move in the same direction
* Negative: Variables tend to move in opposite directions
* Zero: No linear relationship

## Correlation

Correlation measures both the direction and the normalized strength of a linear relationship between two variables:

![\Large corr(x,y)](https://latex.codecogs.com/svg.latex?corr(x,y)=\frac{cov(x,y)}{\sqrt {\sum_{i}^{} (x_{i} - u_{x})^2} * \sqrt {\sum_{i}^{} (y_{i} - u_{y})^2 })

* +1 (Perfect positive): As one variable increases, the other increases at a strictly constant linear rate.
* -1 (Perfect negative): As one variable increases, the other decreases at a strictly constant linear rate.
*  0 (No linear relationship): No straight-line trend exists between the variables (though a strong curved or non-linear pattern could still exist).

## The Gaussian 

Gaussian is the normal distribution's probability density function is:

![guassian](https://latex.codecogs.com/svg.latex?f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)){ width=300}

 where:

 - x — the value
 - μ (mu) — mean (center of the bell curve)
 - σ (sigma) — standard deviation (width of the bell curve)
 - e — Euler's number, ≈ 2.71828
 - √(2π) — ≈ 2.5066, the normalizing constant so the area under the curve equals 1

 Key properties:

 - Symmetric about x = μ
 - Mean = median = mode = μ
 - Total area under the curve = 1
 - Width set by σ: the curve drops sharply for larger σ, spreads widely for small σ

Other distributions:

### Power laws

The power-law (Pareto) distribution models heavy-tailed, positive-valued quantities — e.g., wealth or city sizes — where most values are small and a few are enormous. The tail decays as a power law, x^{-(alpha+1)},  so extreme values are far more common than under a Gaussian — most values are small, a few are enormous.

![](https://latex.codecogs.com/svg.latex?f(x;\, \alpha, x_{\min}) = \frac{\alpha\, x_{\min}^{\alpha}}{x^{\alpha+1}}, \quad x \ge x_{\min}){ width=400}

with alpha > 0 the shape parameter and x_{\min} > 0 the minimum (support lower bound).

![](https://latex.codecogs.com/svg.latex?F(X) = 1 - \frac{X_{\min}}{X}^{\alpha})

### Triangular

A [triangular distribution](https://en.wikipedia.org/wiki/Triangular_distribution) is a continuous probability distribution shaped like a triangle, defined by a minimum value (\(a\)), a maximum value (\(b\)), and a peak or most likely value—the mode (\(c\))—where \(a < b\) and \(a \le c \le b\).

* Mean:

![](https://latex.codecogs.com/svg.latex?M=\frac{a+b+c}{3}){ width=100}

* Variance:

![](https://latex.codecogs.com/svg.latex?V=\frac{a^2+b^2+c^2-ac-ab-bc}{18}){ width=200}

**Common Examples & Uses**

* Project management: Estimating task durations using optimistic (minimum), most likely, and pessimistic (maximum) time frames—often alongside PERT.
* Business & finance simulations: Modeling uncertain revenues, costs, or asset prices in Monte Carlo simulations when historical data is thin.
* Sum of uniform variables: Adding two independent uniform random variables produces a triangular distribution.

### Weibull

A flexible continuous probability distribution most famous for modeling lifetimes, failure rates, and "weakest-link" events. 

* shape k > 0 - Controls the curve's silhouette and how the failure (hazard) rate changes over time.
* scale λ > 0 - Stretches or compresses the horizontal axis. Often called characteristic life, it marks the point where 63.2% of units are expected to have failed

**Probability density function:**

![](https://latex.codecogs.com/svg.latex?f(x;\, k, \lambda) = \frac{k}{\lambda}\left(\frac{x}{\lambda}\right)^{k-1} \exp\left(-\left(\frac{x}{\lambda}\right)^{k}\right), \quad x > 0){ width=400}

**cumulative failure probability:**

![](https://latex.codecogs.com/svg.latex?F(x) = 1 - e^{-(x/\lambda)^k} \ for \  x ≥ 0){ width=300}

Key properties

- Flexible shape: unlike the exponential (which is a single special case), the shape parameter k lets the curve bend —
   increasing or decreasing hazard.
- Special cases: k = 1 gives the exponential distribution (constant hazard); k = 2 gives the Rayleigh distribution
   (wind-speed magnitudes, EM wave amplitudes).
- Hazard function:
![](https://latex.codecogs.com/svg.latex?h(x) = \frac{k}{λ}*(\frac{x}{λ}^{k−1}){ width=300}
 
 decreasing for k < 1 (infant mortality), constant for k = 1, increasing for k > 1 (wear-out / aging).

When to use it

- Reliability and survival analysis — the classic choice for time-to-failure of equipment, components, and systems;
captures wear-out behavior with k > 1.
>A machine whose lifetime is Weibull-distributed. With shape 1.5 the hazard increases over time, so the machine is more likely to fail as it gets older. What's the probability that it survives 200 hours?
- Hazard modeling — when the failure risk is expected to change over time (k ≠ 1).
- Extreme values — it is also used for the maximum/upper-tail behavior of positive-valued data.

[See examples in Distribution.ipynb](https://github.com/jbcodeforce/ML-studies/blob/main/code/statistics/Distributions.ipynb)

### Rayleigh

 The Rayleigh distribution describes the magnitude of a two-dimensional random vector with independent standard-normal
 components (e.g., wind speed). It is the k = 2 special case of the Weibull distribution.
 
![](https://latex.codecogs.com/svg.latex?f(x;\, \sigma) = \frac{x}{\sigma^2}\,\exp\left(-\frac{x^2}{2\sigma^2}\right), \quad x \ge 0){ width=400}

[See examples in Distribution.ipynb](https://github.com/jbcodeforce/ML-studies/blob/main/code/statistics/Distributions.ipynb)


### Levy

The Lévy distribution models positive-valued quantities with a heavy right tail — classically, the time for a Brownian motion to first reach a threshold. The tail decays like x^{-3/2}, so the mean and variance are infinite.

![](https://latex.codecogs.com/svg.latex?f(x;\, \mu, c) = \sqrt{\frac{c}{2\pi}}\,\frac{\exp\left(-\frac{c}{2(x-\mu)}\right)}{(x-\mu)^{3/2}}, \quad x > \mu){ width=400}

with μ the lower bound (x must exceed it) and c the scale parameter.

 - For large x, 
 
 ![](https://latex.codecogs.com/svg.latex?f(x)\sim \sqrt{(c/2π)}*x^{−3/2}){ width=300}

 When to use it

 - First-passage times — classically, the time for a standard Brownian motion (or random walk) to first reach a
   threshold is Lévy-distributed with scale c = (level)². This is the canonical reason it exists.
 - Positive-valued, heavy-tailed quantities where the right tail decays like x^{−3/2} and you can tolerate the
   undefined mean — e.g., heavy-tailed physical or geophysical fluctuations, and extreme positive-valued events in
   heavy-tail modeling.

### Uniform
There are two cases: continuous uniform distribution and discrete uniform distribution.

* Continuous:

![](https://fxtex.codecogs.com/svg.image?%5Cbegin%7Bcases%7D%5Cfrac%7B1%7D%7Bb-a%7D%2C%26%20a%20%5Cle%20x%20%5Cle%20b%20%5C%5C0%2C%26%20%5Ctext%7Botherwise%7D%5Cend%7Bcases%7D){ width=200}

    The probability density is flat (constant) across the interval, and the total area under the curve equals 1. Its CDF is:

![](https://latex.codecogs.com/svg.latex?f(x) = \frac{x-a}{b-a}, & a \le x \le b){ width=300}

* Discrete uniform on {1, 2, …, n}:

![](https://latex.codecogs.com/svg.latex?P(X = k) = \frac{1}{n}, \quad k = 0, 1, 2, \ldots n){width=300}

### Poisson

Poisson is a discrete distribution (it counts events), so it's a PMF not a PDF.

![Poisson](https://latex.codecogs.com/svg.latex?P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k = 0, 1, 2, \ldots){width=300}

* lambda as the rate parameter — the expected number of events per interval (mean = variance = λ).

## Probability

* the probability of two independent events happening at the same time: 

![](https://latex.codecogs.com/svg.latex?P(A \wedge B) = P(A) * P(B)){width=300}

* the probability of two dependent events happening at the same time:

![](https://latex.codecogs.com/svg.latex?P(A|B) = P(B|A) * P(A)){width=300}

* the probability of disjoint events A and B (they are mutually exclusive) is:

![](https://latex.codecogs.com/svg.latex?P(A \vee B) = P(A) + P(B)){width=300}

* if A and B are not mutually exclusive:

![](https://latex.codecogs.com/svg.latex?P(A \vee B) = P(A) + P(B) - P(A \wedge B)){width=300}

*What is the probability that a card chosen from a standard deck will be a Jack or a heart?* becomes P(Jack or Heart) = P(Jack) + P(heart) - P( jack of Hearts) = 16/52

## Bayesian

In machine learning, there are two main approaches: the **Bayesian** approach and the **frequentist** approach. The Bayesian approach is based on probability theory and uses Bayes' theorem to update probabilities based on new data. The frequentist approach, on the other hand, is based on statistical inference and uses methods such as hypothesis testing and confidence intervals to make decisions.

### Bayes theorem

Bayes' theorem provides a way to update probabilities based on new evidence. Understanding it involves three levels:

1. **Knowing the formula** - being able to plug in numbers
2. **Understanding why it's true** - grasping the derivation
3. **Recognizing when to apply it** - identifying real-world situations

#### The formula

The Bayes formula for the probability of hypothesis H given evidence E:

![](https://latex.codecogs.com/svg.latex?P(H|E)=\frac{P(E|H)\cdot%20P(H)}{P(E)}){width=300}

Where:

* **P(H)** - the **prior**: probability of the hypothesis before seeing evidence
* **P(E|H)** - the **likelihood**: probability of the evidence assuming the hypothesis is true
* **P(E)** - the **evidence**: total probability of seeing the evidence under all hypotheses

    ![](https://latex.codecogs.com/svg.latex?P(E)=P(H)\cdot%20P(E|H)+P(not H)\cdot%20P(E|not H)){width=300}

* **P(H|E)** - the **posterior**: updated probability of the hypothesis after seeing evidence

Another view of this formula:

![](./images/bayen.png){ width=500 }

#### The Steve example

Consider Steve, described as "meek and tidy soul, with a need for order and a passion for detail." Is Steve more likely a librarian or a farmer?

The intuitive answer might be librarian, but Bayes' theorem requires considering:

* **Prior probability**: There are roughly 20 farmers for every librarian in the population -> P(H) = 1 /( 1 + 20) = 1/21
* **Likelihood**: What fraction of librarians vs farmers fit Steve's description?

Even if 40% of librarians (4 librarians for 10 of them), this is P(E|H), and only 10% of farmers match the character description (20 of the 200 farmers), the prior matters:

* Librarians matching: 1 × 0.40 = 0.40
* Farmers matching: 20 × 0.10 = 2.00

Steve is about 5x more likely to be a farmer than a librarian.

The P(Librarian given description) = 4 /(4 + 20) = 16.7%

* Rationality is not about knowing facts, it's about recognizing which facts are relevant.
* Seeing evidence restricts the space of possibilities

#### Visual representation

A geometric interpretation uses a unit square representing the sample space:

![](./images/bayes.drawio.png)

1. Divide the square into regions representing each hypothesis (proportional to prior probabilities)
2. Within each region, shade the area where the evidence holds (proportional to likelihood)
3. The posterior is the ratio of shaded hypothesis area to total shaded area

This visualization shows how restricting to cases where evidence holds (conditioning) changes the probability.

#### Key takeaways

* Always consider base rates (priors) before updating beliefs
* New evidence updates but does not replace prior knowledge
* Context and representative sampling affect the validity of conclusions

The Bayesian approach handles uncertainty and complex data well. Frequentist methods are more common when data is abundant and variable relationships are well-defined.

[See the conditional probability notebook](https://github.com/jbcodeforce/ML-studies/blob/main/code/statistics/ConditionalProbabilityExercise.ipynb) exercise to simulate the probability of buying thing knowing the age and previous buying data: `totals` contains the total number of people in each age group and `purchases` contains the total number of things purchased by people in each age group.

[See this video from 3Blue1Brown](https://www.youtube.com/watch?v=HZGCoVF3YvM) for a geometric interpretation of Bayes' theorem.

## Data distributions

[See this notebook presenting](https://github.com/jbcodeforce/ML-studies/blob/main/code/statistics/Distributions.ipynb) some python code on different data distributions like Uniform, Gaussian, Poisson. It can be executed in VScode using the pytorch kernel.

## Normalization

Normalization of ratings means adjusting values measured on different scales to a notionally common scale, often prior to averaging.

In statistics, normalization refers to the creation of shifted and scaled versions of statistics,
where the intention is that these normalized values allow the comparison of corresponding normalized values for different
 datasets in a way that eliminates the effects of certain gross influences, as in an anomaly time series.

Feature scaling used to bring all values into the range [0,1]. This is also called unity-based normalization.

![](https://latex.codecogs.com/svg.latex?X'=(X-Xmin)/(Xmax-Xmin))

## Sigmoid function

[The Sigmoid function](https://en.wikipedia.org/wiki/Sigmoid_function) has a S shaped curve, one of them being the logistic function, to change a real to a value between 0 and 1.

![](https://latex.codecogs.com/svg.latex?\phi(z)=\frac{1}{(1+e^{-z})}){ width=200 }

It is used as an activation function of artificial neuron. The logistic sigmoid function is invertible, and its inverse is the [logit function](https://en.wikipedia.org/wiki/Logit):

![](https://latex.codecogs.com/svg.latex?logit(p)=\log_{e}{\frac{p}{1-p}}){ width=200 }

P being a probability, ![](https://latex.codecogs.com/svg.latex?{\frac{p}{1-p}}) is the corresponding odds.
