---
title: "Clustering Two Million Particle Jets: e-Means and o-Means on the Quark-Gluon Jet Dataset"
description: "How much work do e-means and o-means need to match k-means on simulated particle jets? We benchmark them on 1.9 million training jets from the Komiske, Metodiev and Thaler Quark-Gluon dataset, turned into numbers in two main ways."
date: 2026-12-05
seoTitle: "e-means and o-means on Quark-Gluon Jets"
seoDescription: "How much work do e-means and o-means need to match k-means? A clustering benchmark on 1.9 million simulated quark and gluon training jets from physics."
image: "og.png"
imageAlt: "Typical jets of four k-means clusters and the closest e-means clusters"
draft: false
math: true
tags: ["k-means", "clustering", "faiss", "benchmarking", "quark-gluon", "jets", "particle physics", "high energy physics"]
---

In the [first KEO post](../glove-e-means-o-means/), we tested whether e-means and o-means keep their speed advantage on datasets outside their original evaluations. In the [second](../calochallenge-calorimeter-showers/), we moved to detector data: showers in a calorimeter.

This article asks the same question about another object from particle physics: **jets**, the narrow sprays of particles that come out of high-energy collisions.

We use the Quark-Gluon jet dataset of Komiske, Metodiev and Thaler. It contains **2,000,000 simulated jets**, half started by a quark and half by a gluon. A jet is not a fixed-length vector, so we turned it into numbers in two main ways:

- **50 particles:** the 50 strongest particles of each jet, with three values each, giving 150 features.
- **7 numbers:** seven summary measurements of the whole jet.

Here is the main result. At \(k = 1,024\), \(4,096\) and \(16,384\), on both versions, e-means reached the test-error level of 25 iterations of Lloyd's k-means algorithm (Lloyd\@25) after a median of **1.3 to 3.0 passes** over the training data. Our reconstruction of o-means reached it using **0.22 to 1.67 full scans of distance calculations**, compared with 1.3 to 2.9 scans for our e-means. Our e-means agreed with the authors' implementation within **0.5% at every budget** on both versions.

There are important qualifications:

- **The cost depends on how a jet is turned into numbers.** Across five choices at \(k = 4,096\), e-means needed from about 1.0 to 2.9 passes.
- **The trend with \(k\) goes in opposite directions** in the two main versions, and we do not know why.
- Reaching the same error did **not** mean finding the same clusters.
- The clusters mostly sort jets by **how many particles they contain**. They say little about quark versus gluon beyond that count.

## 1. Why this dataset, and what we are not doing

Telling quark jets from gluon jets is a standard test problem for machine learning in particle physics. The dataset was originally used for **Energy Flow Networks**, a neural network that reads a jet as a set of particles.

**We are not training a quark/gluon classifier, and we are not comparing against one.** We use the jets as input to a clustering benchmark. They make a useful test for several reasons:

- **The data is not made of embeddings.** It is physics data with a variable number of particles per jet.
- **It is large.** 1.9 million training jets lets us go up to \(k = 16,384\) with more than 100 jets per cluster on average.
- **We have a label and a physical count to analyse the clusters.** Each jet is marked quark or gluon, and we know its number of particles. The clustering algorithms never receive the label.
- **Neither paper evaluates this dataset**, based on the dataset lists we examined. This does not mean the data has never been clustered.

As in the rest of KEO, we report these results separately and do not average them with the embedding, HIGGS or calorimeter results.

## 2. Prerequisites in five minutes

This section introduces the algorithms and measurements. The first KEO post has the longer mathematical explanations, so skip this section if you have read it.

### 2.1 k-means and Lloyd's algorithm

Suppose we have \(n\) data points and want to divide them into \(k\) groups. k-means places \(k\) representative points, called **centroids**, among the data. Each point is assigned to its closest centroid, and the aim is to minimise the mean squared distance:

$$
\mathrm{MSE}(C)=\frac{1}{n}\sum_{i=1}^{n}\min_{j}\|x_i-c_j\|_2^2
$$

Here \(x_i\) is one data point, \(c_j\) is one of the \(k\) centroids, and the minimum picks the closest centroid for each point.

The standard method is **Lloyd's algorithm**, which repeats two steps:

1. **Assignment:** find the nearest centroid for every data point.
2. **Update:** move each centroid to the average of the points assigned to it.

The assignment step is the expensive one. It compares all \(n\) points with all \(k\) centroids, which is \(n \times k\) distance calculations. For 1.9 million jets and 16,384 centroids, that is about 31 billion comparisons in a single iteration.

### 2.2 e-means: updating centroids without waiting for a full pass

Lloyd's algorithm reads the whole dataset before it moves the centroids. e-means works with **mini-batches** and updates the centroids after each one.

For every centroid it keeps a running sum of the points assigned to it and a running count, both updated with an exponential moving average. The step size shrinks on a schedule, and a cluster that stops receiving points can be revived. The goal is to reach a similar error in about two passes instead of 25 iterations.

### 2.3 o-means: finding the nearest centroid more efficiently

o-means keeps the e-means updates but changes the search. It groups the centroids into **coarse cells**. For each point it picks the closest few cells and compares the point only with the centroids inside them.

- `nlist` is the number of cells.
- `nprobe` is the number of cells searched for each point.

If the true nearest centroid sits in a cell that was not searched, o-means misses it. That is the trade: less work, with some risk of a wrong assignment.

The o-means paper has not been released, so we could not run an official implementation. **All o-means results here come from our own reconstruction**, based on the authors' project page.

### 2.4 How we compare: Lloyd\@25, passes and scans

- **Lloyd\@25:** Lloyd's algorithm run for 25 iterations from the same initial centroids and random seed as the other methods.
- **Relative test MSE:** a method's error on held-out jets divided by Lloyd\@25's error, minus one. Negative means lower error than Lloyd\@25.
- **Cost to match:** the number of passes or scans at which the relative test MSE reaches zero. We interpolate between tested budgets for each seed and report the median over three seeds.
- **Pass:** one complete read of the training rows.
- **Full scan:** \(n \times k\) distance calculations. An exact-search pass is one full scan. An o-means pass is less. These are counted, not timed, so they do not depend on the machine.
- **Censored seed:** a seed already at or below Lloyd\@25 at our smallest budget of one pass. Its true cost is one pass or less, so one pass is an upper bound.

## 3. The physics in one page

You do not need a background in particle physics. These terms are enough.

- **Quark and gluon:** quarks are building blocks of protons and neutrons. Gluons carry the force that holds quarks together. Neither is ever seen alone.
- **Jet:** when a quark or gluon is knocked out of a collision, it turns into a narrow spray of observable particles. That spray is a jet.
- **Constituents:** the individual particles inside a jet.
- **Transverse momentum, \(p_T\):** how strongly a particle moves sideways, away from the beam line, measured in GeV. A "hard" particle has a large \(p_T\).
- **Rapidity, \(y\):** a coordinate for the direction along the beam.
- **Azimuth, \(\phi\):** the angle around the beam.
- **Quark jets and gluon jets differ on average.** Gluons radiate more, so gluon jets tend to contain more particles and spread more widely. The difference is statistical: one jet cannot be identified with certainty.

## 4. The dataset

The data is [Pythia8 Quark and Gluon Jets for Energy Flow](https://doi.org/10.5281/zenodo.3164691) (Zenodo record 3164691, licence CC BY 4.0). These are **simulated** jets, generated with these settings:

| Setting | Value |
| --- | --- |
| Generator | Pythia 8.226 (the files without charm and bottom jets) |
| Collision energy | 14 TeV |
| Quark jets | from the process quark + gluon → Z + quark |
| Gluon jets | from the process quark + antiquark → Z + gluon |
| Z boson | decays to neutrinos, so it leaves nothing in the jet |
| Jet finding | anti-\(k_T\) algorithm (FastJet 3.3.0), radius \(R = 0.4\) |
| Jet selection | \(500 \le p_T \le 550\) GeV, \(\lvert y\rvert < 1.7\) |

We use the 20 files without charm and bottom jets, and checked each one against the checksum published on Zenodo.

### 4.1 What one row contains

Each jet is a list of particles. Each particle has four values:

| Value | Meaning |
| --- | --- |
| \(p_T\) | transverse momentum in GeV |
| \(y\) | rapidity |
| \(\phi\) | azimuth angle |
| particle ID | a code number for the type of particle |

Each jet also has one label: 0 for gluon, 1 for quark.

Different jets have different numbers of particles, so each file pads the shorter jets with zeros. **The particles are not sorted by \(p_T\).** Only 84 of the 2,000,000 jets happen to be in sorted order. This matters: keeping "the first 50 particles" without sorting would discard particles essentially at random.

### 4.2 Dataset statistics

| | Value |
| --- | --- |
| Jets | 2,000,000 |
| Quark / gluon | 1,000,000 / 1,000,000 |
| Training jets | 1,900,000 |
| Validation / test jets | 50,000 / 50,000 |
| Particles per jet | 1 to 148, mean 43.3 |
| Median particles per jet | 41 (quark 31, gluon 52) |
| Exact duplicate jets, non-finite values | none |

The files have no official train/test split, so we held out 100,000 jets at random with a fixed seed and split them evenly into validation and test. The same jets are held out in every version of the data.

### 4.3 How many particles do we need to keep?

A fixed-length vector needs a fixed number of particles. This table shows how much of a jet's total \(p_T\) survives if we keep only the strongest \(N\):

| \(N\) kept | Median jet keeps | 99% of jets keep at least | Jets that lose some particles |
| --- | --- | --- | --- |
| 32 | 99.1 % | 79.0 % | 68.8 % |
| 50 | 100 % | 91.6 % | 32.0 % |
| 100 | 100 % | 100 % | 0.28 % |

We chose 50 for the main version and tested 32 and 100 as extra checks (Section 13).

### 4.4 Four properties that affect clustering

1. **Variable length.** Jets range from 1 to 148 particles. Shorter jets leave empty slots, and 22.4% of the entries in the 50-particle version are zero before scaling.
2. **Arbitrary direction.** Each jet points somewhere different. If we kept raw angles, k-means would mainly group jets by where they point.
3. **Uneven particle strength.** A few particles carry most of a jet's momentum, and many carry very little.
4. **Particle count is informative.** The median gluon jet has 52 particles and the median quark jet 31. This turns out to dominate the clusters (Section 11).

## 5. Turning a jet into numbers

We wrote down these choices **before running any benchmark**.

First, every jet is **centred**: we subtract the \(p_T\)-weighted mean rapidity and the \(p_T\)-weighted circular mean of \(\phi\). After this, direction no longer matters. We do **not** rotate jets to a common orientation.

The **particle ID is dropped**. It is a category code, and the numerical distance between two codes has no meaning.

### 5.1 The 50-particle version (`qgjets150`)

1. Sort the particles by \(p_T\), strongest first.
2. Keep the first 50.
3. Describe each as \((\log(1+p_T),\ \Delta y,\ \Delta\phi)\), where \(\Delta\) means the offset from the jet centre.
4. Fill empty slots with zeros.
5. Standardise every column (z-score) using the training jets only.

This gives \(d = 150\).

### 5.2 The 7-number version (`qgfeat7`)

Using all the particles in a jet, with \(z\) the particle's share of the jet's total \(p_T\) and \(\Delta R\) its distance from the centre:

| Feature | Plain meaning |
| --- | --- |
| Number of particles | how many constituents |
| Sum of \(p_T\) | the jet's total transverse momentum |
| Mass | the invariant mass of the jet (particles treated as massless) |
| Width, \(\sum z\,\Delta R\) | how spread out the jet is |
| \(p_TD = \sqrt{\sum p_T^2}\,/\sum p_T\) | whether a few particles carry most of the momentum |
| Les Houches angularity, \(\sum z\sqrt{\Delta R/0.4}\) | another measure of spread |
| Largest \(z\) | the share of the single strongest particle |

The seven values are then z-scored.

### 5.3 What this choice costs

A z-score gives every column the same weight. A rarely filled particle slot therefore counts as much as a slot that every jet uses. In the 50-particle version the largest standardised value is 11.4; in the 7-number version it is 6.1. With 100 particles it reaches **55.5**, because the 100th slot is filled in only 0.28% of jets.

We are not claiming these are the best representations. They are clear, documented starting points, and Section 13 shows how much the choice matters.

## 6. The experiment

| Parameter | Configuration |
| --- | --- |
| Main benchmarks | `bench_qgjets150` and `bench_qgfeat7` |
| Training / test jets | 1,900,000 / 50,000 |
| Cluster counts | 1,024; 4,096; 16,384 |
| Jets per cluster on average | about 1,855; 464; 116 |
| Random seeds | 0, 1, 2 |
| Budgets | Lloyd 1, 2, 3, 5, 10, 25 iterations; e-means and o-means 1, 1.5, 2, 3, 5, 8, 12.8 passes |
| e-means recipe | `official` (the constants of the authors' code) |
| Implementations | our reference code for all three; the authors' code for Lloyd\@25 and e-means |
| Initialisation | \(k\) random training rows, the same for every method within a seed |
| Error reported | exact nearest-centroid MSE on the test jets |
| Extra checks | three more representations at \(k = 4,096\) |
| Experiment cells | 684 in total, 0 failed |
| Hardware | Apple M4, CPU only, 4 torch threads |

The authors' o-means needs CUDA and a fork of FAISS that we could not obtain, so it is skipped and recorded as skipped.

We do not report running times in this article. Part of the runs happened on battery power, so the timings are not comparable.

**MSE values from different representations cannot be compared.** They live in different feature spaces. Every method is compared only with Lloyd\@25 on the same version of the data.

### 6.1 The o-means index settings

At \(k = 1,024\), the library's default index would search every cell, which is just an exact search. We overrode it there and kept the defaults for the larger \(k\). These settings were fixed before the runs.

| k | Cells (`nlist`) | Cells probed (`nprobe`) | Centroids per cell | Nominal comparisons | Share of exact search |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 32 | 12 | 32 | 416 | 40.6 % |
| 4,096 | 32 | 16 | 128 | 2,080 | 50.8 % |
| 16,384 | 128 | 16 | 128 | 2,176 | 13.3 % |

Note that the share is very different at \(k = 16,384\). This matters when comparing o-means across \(k\): **the index setting changes together with \(k\)**.

## 7. Results: how many passes are needed?

### 7.1 The 50-particle version

![Gap to k-means after 25 iterations against passes over the data for the 50-particle version, in three panels for k = 1,024, 4,096 and 16,384.](figures/particles50-convergence.png)

*Figure 1. 50-particle version: relative test MSE against Lloyd\@25 as a function of passes. Blue is Lloyd, orange e-means, green our reconstructed o-means; hollow markers are the authors' code (there are none for o-means). The title in the image uses a looser rule (within 0.5% of Lloyd\@25) than the tables below (reaching zero).*

After one iteration, Lloyd is 4.7% to 5.6% above its own 25-iteration error. After one pass, our e-means is only 0.27% to 0.57% above it.

### 7.2 The 7-number version

![Gap to k-means after 25 iterations against passes over the data for the 7-number version, in three panels.](figures/summary7-convergence.png)

*Figure 2. 7-number version, same layout. Lloyd starts much further from its own 25-iteration result and is still well above it after 10 iterations. As in Figure 1, the title uses the looser 0.5% rule.*

Here Lloyd is slower to settle. After one iteration it is 9.6% to 15.1% above its 25-iteration error, and after ten iterations it is still 0.8% to 2.1% above.

### 7.3 How much work is needed to match Lloyd\@25?

Passes over the data, median of three seeds, with the range in brackets:

| Version | k | e-means (ours) | e-means (authors) | o-means |
| --- | --- | --- | --- | --- |
| 50 particles | 1,024 | 2.95 (2.17–4.30) | 2.98 (2.14–3.01) | 2.97 (2.36–2.98) |
| 50 particles | 4,096 | 1.96 (1.89–2.06) | 1.88 (1.83–1.90) | 1.91 (1.90–1.91) |
| 50 particles | 16,384 | 1.52 (1.40–1.54) | 1.27 (1.20–1.30) | 1.05 (1.00–1.17)† |
| 7 numbers | 1,024 | 1.29 (1.10–1.35) | 1.38 (1.21–1.45) | 1.22 (1.00–1.37)† |
| 7 numbers | 4,096 | 1.68 (1.51–1.69) | 1.76 (1.70–1.85) | 1.72 (1.57–1.76) |
| 7 numbers | 16,384 | 2.81 (2.36–4.12) | 2.63 (1.99–2.72) | 2.76 (1.91–3.61) |

† One of the three seeds was already at or below Lloyd\@25 at 1 pass and counts as 1 pass.

Some of the ranges are wide. At \(k = 1,024\) in the 50-particle version, the e-means curve is nearly flat where it crosses zero: its median gap is 0.12% above Lloyd\@25 at two passes, within 0.01% at three and 0.04% below at five. On a flat curve, a small difference between seeds moves the crossing point a long way.

### 7.4 The trend with k goes both ways

![Cost to match Lloyd after 25 iterations against the number of clusters, in passes and full scans, for both versions, one dot per seed.](figures/cost_vs_k.png)

*Figure 3. Cost to match Lloyd\@25 as \(k\) grows. Each dot is one seed and the bar is the median. A hollow dot is censored.*

In the 50-particle version, e-means gets **cheaper** as \(k\) grows: 2.95, 1.96, then 1.52 passes. In the 7-number version it gets **more expensive**: 1.29, 1.68, then 2.81 passes.

We do not have an explanation. It does mean that "cost falls with \(k\)" or "cost rises with \(k\)" should not be taken as a general statement from either version alone.

## 8. Computational work: where o-means saves

### 8.1 Comparing work in full-scan equivalents

![Gap to k-means after 25 iterations against work in full scans for the 50-particle version, in three panels.](figures/particles50-efficiency.png)

*Figure 4. 50-particle version: relative test MSE against work in full scans. The o-means curve is shifted left by the cost of its smaller search. The title in the image quotes the looser 0.5% rule and is not a summary of all three panels.*

| Version | k | e-means (ours), scans | o-means, scans | o-means ÷ e-means |
| --- | --- | --- | --- | --- |
| 50 particles | 1,024 | 2.85 | 1.67 | 0.59 |
| 50 particles | 4,096 | 1.89 | 1.24 | 0.66 |
| 50 particles | 16,384 | 1.47 | 0.22† | 0.15 |
| 7 numbers | 1,024 | 1.29 | 0.54† | 0.42 |
| 7 numbers | 4,096 | 1.67 | 0.96 | 0.57 |
| 7 numbers | 16,384 | 2.78 | 0.39 | 0.14 |

† Includes a censored seed.

At \(k = 16,384\), o-means needs about **one seventh** of the distance work of our e-means. Much of this follows from the index setting, which compares only 13.3% of the centroids there, against 41% to 51% at the smaller \(k\). The useful question is whether that smaller search costs accuracy.

### 8.2 Does the index find the true nearest centroid?

![Share of jets whose true nearest centroid o-means missed, and share of centroids actually compared, against passes, for the 50-particle version.](figures/particles50-omeans_shortcut.png)

*Figure 5. 50-particle version: top, how often the o-means search missed the true nearest centroid; bottom, the share of centroids actually compared, with the nominal share dashed. Three seeds.*

| Version | k | Missed nearest centroid (all budgets and seeds) | Centroids actually compared | Nominal |
| --- | --- | --- | --- | --- |
| 50 particles | 1,024 | at most 0.07 % | 48 – 79 % | 40.6 % |
| 50 particles | 4,096 | at most 0.014 % | 56 – 74 % | 50.8 % |
| 50 particles | 16,384 | 1.0 – 1.8 % | 16 – 23 % | 13.3 % |
| 7 numbers | 1,024 | 0 | 42 – 45 % | 40.6 % |
| 7 numbers | 4,096 | 0 | 56 – 58 % | 50.8 % |
| 7 numbers | 16,384 | 0 | 14 % | 13.3 % |

The index compares more centroids than its nominal figure, noticeably so in the 50-particle version, where the early passes reach almost 80% at \(k = 1,024\). The share drops as training goes on. This is what happens when centroids are spread unevenly over the cells.

For comparison, in the first KEO post the same index missed the exact nearest centroid for about 3% of GloVe-100 points and about 8% of NYTimes-256 points.

## 9. Does our e-means agree with the authors' e-means?

Our target, carried over from the earlier posts, is a difference of no more than 0.5% in test MSE.

![Difference in test error between our e-means and the authors' e-means at each budget, for the 50-particle version.](figures/particles50-parity.png)

*Figure 6. 50-particle version: held-out error of our e-means relative to the authors', one dot per seed. Within each panel, the columns from left to right are Lloyd at 25 iterations, then e-means at 1, 1.5, 2, 3, 5, 8 and 12.8 passes.*

Largest absolute difference over all budgets and seeds:

| Version | k = 1,024 | k = 4,096 | k = 16,384 |
| --- | --- | --- | --- |
| 50 particles | 0.09 % | 0.10 % | 0.26 % |
| 7 numbers | 0.34 % | 0.46 % | 0.48 % |

**Every budget passes the target.** This differs from the GloVe-100 and calorimeter experiments, where some fractional-pass budgets at large \(k\) failed it. Our Lloyd\@25 also agrees with FAISS's within 0.04% in every case.

## 10. Does matching Lloyd's error mean finding the same clusters?

Two methods can compress data with almost the same error while grouping the points differently. We checked this using seed 0: we rebuilt every set of centroids (the test MSE matched the stored results exactly) and compared the cluster assignments of all 1.9 million training jets with those of Lloyd\@25.

![Adjusted Rand index and matched share between each method at each budget and Lloyd after 25 iterations, for the 50-particle version.](figures/particles50-agreement.png)

*Figure 7. 50-particle version: agreement of each method's clusters with Lloyd\@25 (seed 0). Top, adjusted Rand index; bottom, share of jets in the matching cluster. Lloyd's own earlier iterations are shown for scale.*

We use two measures:

- **Adjusted Rand index (ARI):** how similarly two clusterings group pairs of jets. 1 means identical; 0 means no better than chance.
- **Matched share:** we pair the clusters of the two methods one-to-one, largest overlap first, and count the jets that stay in paired clusters. Because the pairing is greedy, this is a lower bound.

ARI against Lloyd\@25:

| | 50 particles: 1,024 / 4,096 / 16,384 | 7 numbers: 1,024 / 4,096 / 16,384 |
| --- | --- | --- |
| Lloyd, 3 iterations | 0.17 / 0.19 / 0.28 | 0.35 / 0.36 / 0.42 |
| Lloyd, 10 iterations | 0.45 / 0.51 / 0.66 | 0.55 / 0.58 / 0.67 |
| e-means, 3 passes | 0.13 / 0.09 / 0.06 | 0.31 / 0.26 / 0.24 |
| o-means, 3 passes | 0.12 / 0.09 / 0.06 | 0.31 / 0.26 / 0.24 |

e-means and o-means agree **weakly** with Lloyd\@25, especially in the 50-particle version. Lloyd's own iterations move steadily toward its final answer. e-means changes much less with more passes: from 1 to 12.8 passes, its ARI in the 50-particle version goes from 0.12 to 0.18 at \(k = 1,024\), and only from 0.045 to 0.061 at \(k = 16,384\).

One baseline is missing. We did not measure how well **two Lloyd runs from different starting points** agree with each other. Without it, we cannot say whether these low values are unusual for this data or what any two good clusterings would show.

### 10.1 Cluster sizes, and clusters holding a single jet

![Cluster sizes, largest first, for Lloyd after 25 iterations and e-means and o-means after 3 passes, for the 50-particle version.](figures/particles50-cluster_sizes.png)

*Figure 8. 50-particle version: cluster sizes on the training jets (seed 0). Lloyd\@25 has a cliff of tiny clusters on the right; e-means and o-means do not.*

At \(k = 16,384\) in the 50-particle version:

| Method | Empty | One jet | Fewer than 10 jets | Largest cluster |
| --- | --- | --- | --- | --- |
| Lloyd, 25 iterations | 0 | 1,799 | 3,583 | 834 |
| e-means, 3 passes | 1 | 0 | 3 | 517 |
| o-means, 3 passes | 0 | 0 | 5 | 562 |
| e-means, 1 pass | 9 | 13 | 103 | 457 |

Under Lloyd\@25, **22% of the clusters hold fewer than 10 jets**, although the average is 116.

The one-jet clusters have a simple history. The 21, 200 and 1,799 jets sitting alone after 25 iterations (at \(k = 1,024\), \(4,096\) and \(16,384\)) are the **same jets** that sat alone after the first iteration. All of them, except two at \(k = 16,384\), are the very jet that the centroid started on. Lloyd never moved those centroids.

These jets are only moderately unusual: at \(k = 4,096\) their median vector length is 14.9, against 11.5 for all jets, and only 9% lie beyond the 99th percentile. A likely reason, which we have not tested, is that in 150 dimensions, other jets are closer to a nearby averaged centroid than to one sitting exactly on a single jet.

The 7-number version has none of this:

![Cluster sizes, largest first, for the 7-number version.](figures/summary7-cluster_sizes.png)

*Figure 9. 7-number version: all three methods give similar size curves, with no empty clusters at the budgets shown.*

This matters when reading the error numbers. At 12.8 passes, e-means ends **below** Lloyd\@25 in every main setting:

| e-means (ours) at 12.8 passes, relative to Lloyd\@25 | k = 1,024 | k = 4,096 | k = 16,384 |
| --- | --- | --- | --- |
| 50 particles | −0.09 % | −0.36 % | −0.73 % |
| 7 numbers | −1.99 % | −1.72 % | −1.00 % |

Wasted one-jet clusters may be part of the reason in the 50-particle version. They cannot be the whole reason, because the 7-number version has none and shows a larger gap. We have not tested either point.

## 11. What is inside the clusters?

The clustering algorithms see only the features. Afterwards we can ask what the clusters have captured. All of this section uses seed 0.

### 11.1 The clusters follow the particle count

![Share of the variation in particle count explained by cluster membership, against passes, for the 50-particle version.](figures/particles50-particle_count.png)

*Figure 10. 50-particle version: how much of the variation in particle count is explained by which cluster a jet is in.*

| Share of particle-count variation explained by Lloyd\@25 clusters | k = 1,024 | k = 4,096 | k = 16,384 |
| --- | --- | --- | --- |
| 50 particles | 89.8 % | 90.7 % | 91.4 % |
| 7 numbers | 96.2 % | 97.8 % | 98.7 % |

e-means and o-means give nearly identical values.

In the 7-number version this is expected, since the count is one of the seven features. In the 50-particle version the count is **not** a feature, yet the clusters still explain about 90% of it. The empty slots and the softness of the filled ones are likely to reveal it, though we have not tested that.

### 11.2 What does a cluster centre look like?

![Four cluster centres drawn as jets, from mostly gluon to mostly quark, with the closest e-means centre below each.](figures/particles50-cluster_pictures.png)

*Figure 11. Four of the 1,024 centres of the 50-particle version, from mostly gluon (left) to mostly quark (right), with the closest e-means centre below each. Each dot is one particle slot, placed relative to the jet axis, with area proportional to \(p_T\).*

| Lloyd\@25 centre | Left | | | Right |
| --- | --- | --- | --- | --- |
| Quark share | 9 % | 30 % | 72 % | 95 % |
| Mean particles per jet | 82 | 45 | 30 | 20 |

The mostly-quark centre has few particles and one dominant concentration at the axis. The mostly-gluon centre has many particles, spread along a line. Because jets are not rotated to a common orientation, a cluster can gather jets stretched in one particular direction, and weak particles in other centres average out toward the middle.

The e-means centres look much like their k-means neighbours.

### 11.3 Do the clusters separate quarks from gluons?

![Information that cluster membership gives about the quark or gluon label, and the distribution of jets over cluster quark shares, for the 50-particle version.](figures/particles50-quark_information.png)

*Figure 12. 50-particle version: top, information in bits that a jet's cluster gives about its label, measured on test jets; the dashed line is what the particle count alone gives. Bottom, how jets are spread over clusters by quark share.*

We measure how many **bits** of information a jet's cluster gives about its label. One bit would settle every jet; zero would be no help. The quark share of each cluster is estimated on training jets and scored on test jets.

| Bits about quark / gluon | k = 1,024 | k = 4,096 | k = 16,384 |
| --- | --- | --- | --- |
| Particle count alone | 0.293 | 0.293 | 0.293 |
| 50 particles, Lloyd\@25 | 0.303 | 0.304 | 0.305 |
| 50 particles, e-means (3 passes) | 0.302 | 0.304 | 0.305 |
| 7 numbers, Lloyd\@25 | 0.321 | 0.327 | 0.327 |
| 7 numbers, e-means (3 passes) | 0.321 | 0.328 | 0.328 |

Many clusters are mostly quark or mostly gluon, as the lower panels of Figure 12 show. But beyond what counting the particles already tells us, the clusters add only about **0.01 bits** (50 particles) or **0.03 bits** (7 numbers). All the methods are essentially equal here, and increasing \(k\) barely helps.

This is a description of the clusters, not a tagger, and it should not be compared with trained classifiers.

### 11.4 Is any group of jets served worse?

![Error of e-means and o-means after 3 passes relative to Lloyd after 25 iterations, for quark jets, gluon jets and particle-count groups.](figures/particles50-gap_by_group.png)

*Figure 13. 50-particle version: error after 3 passes relative to Lloyd\@25, separately for groups of test jets. Below zero means the cheaper method has lower error for that group.*

e-means after 3 passes, 50-particle version:

| Group of test jets | k = 1,024 | k = 4,096 | k = 16,384 |
| --- | --- | --- | --- |
| All jets | −0.01 % | −0.16 % | −0.62 % |
| Quark | −0.28 % | −0.47 % | −0.88 % |
| Gluon | +0.20 % | +0.09 % | −0.43 % |
| 1–30 particles | −0.97 % | −1.48 % | −1.80 % |
| 31–41 particles | −0.21 % | −0.36 % | −0.62 % |
| 42–55 particles | +0.08 % | +0.02 % | −0.50 % |
| 56 or more particles | +0.54 % | +0.47 % | −0.17 % |

In this version the cheaper methods do best on jets with **few particles**. Jets with many particles are slightly worse off at the two smaller \(k\), by up to about 0.5%. In the 7-number version, all groups lie between −2.6% and +0.4%.

## 12. What the two representations do differently

| | 50 particles | 7 numbers |
| --- | --- | --- |
| Features | 150 | 7 |
| Largest standardised value | 11.4 | 6.1 |
| Lloyd after 1 iteration, above Lloyd\@25 (k = 4,096) | +5.6 % | +12.5 % |
| Lloyd after 10 iterations, above Lloyd\@25 (k = 4,096) | +0.24 % | +1.6 % |
| e-means passes to match at k = 1,024 / 4,096 / 16,384 | 2.95 / 1.96 / 1.52 | 1.29 / 1.68 / 2.81 |
| o-means scans to match | 1.67 / 1.24 / 0.22 | 0.54 / 0.96 / 0.39 |
| Largest parity difference | 0.26 % | 0.48 % |
| One-jet clusters under Lloyd\@25 (k = 16,384) | 1,799 | 0 |
| o-means missed nearest centroid (k = 16,384) | 1.0 – 1.8 % | 0 |
| Particle-count variation explained (k = 4,096) | 91 % | 98 % |

The broad ranking is the same in both: e-means reaches Lloyd\@25 in a few passes, and o-means does it with less distance work. The details, including the direction of the trend with \(k\), differ.

## 13. Does the cost depend on how we turn jets into numbers?

At \(k = 4,096\) we repeated the experiment with three more representations:

- **32 particles** instead of 50.
- **100 particles** instead of 50.
- **Physical scaling:** 50 particles described by their momentum share and by angles divided by the jet radius, with **no** z-score.

**Each version is compared with its own Lloyd\@25.**

![Cost to match Lloyd after 25 iterations at k = 4,096 under five ways of turning a jet into numbers, in passes and full scans.](figures/preprocessing_checks.png)

*Figure 14. Cost to match Lloyd\@25 at \(k = 4,096\) for five representations. One dot per seed, bar at the median; a hollow dot is censored. The authors' e-means was run only on the two main versions.*

| Representation | e-means, passes | o-means, passes | e-means, scans | o-means, scans |
| --- | --- | --- | --- | --- |
| 32 particles | 2.85 | 2.71 | 2.76 | 1.59 |
| 50 particles (main) | 1.96 | 1.91 | 1.89 | 1.24 |
| 7 numbers | 1.68 | 1.72 | 1.67 | 0.96 |
| 100 particles | 1.10 | ≤ 1.00‡ | 1.08 | ≤ 0.75‡ |
| 50 particles, physical scaling | 1.01§ | ≤ 1.00‡ | 0.99§ | ≤ 0.87‡ |

‡ All three seeds were already at or below Lloyd\@25 at 1 pass. § One seed was censored.

Moving from 32 to 100 particles takes e-means from 2.85 to 1.10 passes. Physical scaling brings the 50-particle cost down to about one pass.

Two cautions:

- The **100-particle** version has extreme standardised values (up to 55.5) from rarely filled slots, and 57% of its entries are zero before scaling. We would not take its speed as a recommendation.
- The **physical-scaling** version has 28 duplicate training rows, because single-particle jets become identical, and one test jet that duplicated a training jet was removed. Its test set has 49,999 jets.

## 14. What this experiment establishes, and what it does not

### 14.1 What the results support

1. On these simulated jets, in the two main representations and at all three \(k\), e-means reaches the test error of Lloyd\@25 in a median of about 1.3 to 3.0 passes.
2. Our o-means reconstruction reaches it in a similar number of passes, with less distance work: 14% to 66% of the scans of our e-means.
3. Our e-means agrees with the authors' within 0.5% at every budget on both main versions.
4. The cost depends clearly on the representation, from about 1.0 to 2.9 passes across five choices at \(k = 4,096\).
5. Similar error does not mean similar clusters.
6. The clusters are organised largely by particle count and add little about quark versus gluon beyond it.

### 14.2 What remains unverified

| Limitation | Why it matters |
| --- | --- |
| Three seeds | No significance tests; ranges are not confidence intervals |
| Simulated jets from one generator | Says nothing about real detector data or other generators |
| o-means is a reconstruction | The authors' implementation was not available |
| No running times | Counted work only |
| o-means index changes with \(k\) | Its savings across \(k\) mix two effects |
| Cluster analysis uses seed 0 | Indicative, not established across seeds |
| No Lloyd seed-to-seed agreement | The low agreement values have no baseline |
| Trend with \(k\) unexplained | Opposite directions in the two main versions |
| Representations chosen, not optimised | Others may behave differently |
| No jet rotation | Cluster structure partly reflects orientation |

One analysis choice was made **after** seeing the results: the cluster pictures and tables compare e-means and o-means at **3 passes**, the first tested budget at or above every median cost to match in the two main versions. It changes no benchmark result, and all budgets are saved in the CSV files.

### 14.3 A note about the baseline

Lloyd\@25 is a conventional reference point, not the best possible clustering. In the 7-number version, Lloyd is still 0.8% to 2.1% above its 25-iteration error after 10 iterations, which suggests it has not finished improving. e-means ends below Lloyd\@25 in every main setting. In the 50-particle version, Lloyd also spends many clusters on single jets.

So "matching Lloyd\@25" is a practical threshold. A stronger baseline, such as a better initialisation or more iterations, might raise the cost to match it.

## 15. Experiments that would make the results stronger

1. **Measure agreement between Lloyd runs with different seeds**, to give the partition comparison a baseline.
2. **Try k-means++ initialisation** and see whether the one-jet clusters disappear, and how the cost to match changes.
3. **Run Lloyd for longer**, especially on the 7-number version.
4. **Rotate each jet to a common orientation** before building the 50-particle vector.
5. **Hold the o-means search share fixed across \(k\)**, to separate the effect of \(k\) from the effect of the index.
6. **Run more seeds**, and repeat the cluster analysis across them.
7. **Test other jet data**, such as the Herwig version of this dataset or top-quark tagging jets.

## 16. Reproduce the experiment

These jets are not downloaded by `keo download`. From the repository root, fetch the 20 files (about 2.1 GB):

```bash
mkdir -p data/qgjets/raw
for f in QG_jets.npz QG_jets_{1..19}.npz; do
  curl -L -C - -o data/qgjets/raw/$f https://zenodo.org/api/records/3164691/files/$f/content
done
```

Build the datasets. The script checks every file's checksum first:

```bash
uv run python scripts/build_qg_jets.py
```

Run the benchmarks and the standard figures. Runs can be stopped and resumed:

```bash
uv run keo run bench_qgjets150
uv run keo run bench_qgfeat7
uv run keo run ablate_qgjets96
uv run keo run ablate_qgjets300
uv run keo run ablate_qgjets150phys
uv run keo figures bench_qgjets150 --theme both
uv run keo figures bench_qgfeat7 --theme both
```

The cluster analysis re-fits seed 0 and stops if the test MSE differs from the stored result. In our run it matched exactly in all 60 cases for each main version.

```bash
uv run python scripts/qg_cluster_eval.py capture qgjets150
uv run python scripts/qg_cluster_eval.py analyze qgjets150
uv run python scripts/qg_cluster_eval.py singletons qgjets150
uv run python scripts/qg_cluster_eval.py capture qgfeat7
uv run python scripts/qg_cluster_eval.py analyze qgfeat7
uv run python scripts/qg_cluster_eval.py summary
```

Every figure has a CSV file with the values behind it, in `results/bench_qgjets150/` and `results/bench_qgfeat7/`.

## 17. Conclusion

**e-means carried over to particle jets.** In both main representations and at every cluster count, it reached the error of Lloyd\@25 in a few passes, and our implementation tracked the authors' closely.

**o-means saved distance work**, most at \(k = 16,384\), where its index compared only a small share of the centroids and still missed the nearest one for at most about 2% of jets.

**The qualifications are as important as the headline.** The number of passes depends on how a jet is written as a vector, and even the direction of the trend with \(k\) differs between our two main versions. The cheaper methods find different clusters from Lloyd. And the clusters, whichever method produced them, mostly tell us how many particles a jet has.

The lesson matches the earlier posts: **benchmark results for clustering belong to a particular representation of a particular dataset.** For jets, deciding how to turn a variable list of particles into numbers is part of the experiment, not a detail to settle in passing.

## References and further reading

1. **Pythia8 Quark and Gluon Jets for Energy Flow** — the data used here.

   [Zenodo record 3164691](https://doi.org/10.5281/zenodo.3164691), CC BY 4.0.

2. **Energy Flow Networks: Deep Sets for Particle Jets** — P. T. Komiske, E. M. Metodiev and J. Thaler, JHEP 01 (2019) 121.

   [Read the paper (arXiv)](https://arxiv.org/abs/1810.05165).

3. **e-means: outperforming k-means (in one-tenth the epochs)** — Swann Bessa et al. (2026).

   [Read the e-means paper (arXiv)](https://arxiv.org/abs/2611.09501).

4. **FAISS** — the library the authors' e-means is part of.

   [FAISS GitHub repository](https://github.com/facebookresearch/faiss).

5. **The first KEO post** — derivations, the embedding datasets and HIGGS.

   [Read the first post](../glove-e-means-o-means/).

6. **The second KEO post** — calorimeter showers from CaloChallenge 2022.

   [Read the second post](../calochallenge-calorimeter-showers/).

7. **o-means implementation details:** we found no public paper or repository for the authors' o-means. Our reconstruction is based on the project page, and the exact algorithm remains unverified.
