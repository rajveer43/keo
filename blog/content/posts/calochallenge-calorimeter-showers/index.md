---
title: "Clustering a Particle Detector: e-Means and o-Means on CaloChallenge 2022 Dataset 1 (ATLAS Photon and Pion Showers)"
description: "What happens to e-means and o-means when the data is not an embedding but the energy a particle leaves in a detector: 121,000 simulated photon showers (368 voxels) and 120,800 pion showers (533 voxels) from CaloChallenge 2022, Dataset 1."
date: 2026-12-01
draft: false
math: true
tags: ["k-means", "clustering", "faiss", "benchmarking", "CaloChallenge", "calorimeter", "particle physics", "ATLAS"]
---

In the first KEO post we asked whether e-means and o-means keep their promise on data the papers did not use. The answer, for four embedding datasets and one physics dataset (HIGGS), was "mostly yes for e-means, partly for o-means". This post asks the same question about a very different kind of data: **the energy that a particle deposits, cell by cell, inside a detector**.

The data is Dataset 1 of the CaloChallenge 2022: simulated showers of **photons** (368 numbers per shower) and **charged pions** (533 numbers per shower) in a layered calorimeter. Nothing about it is a learned embedding. Many of the 368 numbers are zero, the non-zero ones span several orders of magnitude, and one hidden variable (the energy of the incoming particle) controls almost everything.

Our preliminary results, in one paragraph. On both particle types and at all three cluster counts we tried (k = 256, 1,024 and 4,096), e-means reaches the quality of 25 Lloyd iterations (Lloyd\@25) in about **1.1 to 1.9 passes** over the data, and our reconstruction of o-means does it with **0.37 to 1.0 full scans** of distance work against 1.2 to 1.8 for e-means. The o-means saving grows with k, and the o-means index almost never misses the true nearest centroid here (about 2 in 100,000 test showers for photons at k = 4,096). Those are the good news. The less comfortable news is that **matching Lloyd's error did not mean finding Lloyd's clusters** (the partitions agree only weakly), that the number of passes changes by a factor of five depending on how the voxel energies are scaled before clustering, and that our e-means implementation again disagrees with the authors' at fractional pass budgets at k = 4,096.

Before any of that, we explain what a calorimeter is, what a row of this dataset contains, and why preparing the features is the most important decision in the whole experiment.

## 1. Why this dataset, and what we are not doing

The CaloChallenge is a community challenge about **fast simulation**. Simulating how a particle spreads its energy in a detector with full physics is slow, so groups train generative models (GANs, normalising flows, diffusion models) to imitate it, and the challenge supplies simulated showers to train and test those models on. Dataset 1 comes from the ATLAS detector simulation and holds photons and pions.

**We are not training a generative model, and we are not judging the challenge.** We use the showers purely as a clustering problem, because they are a good stress test for the claims in the e-means and o-means papers:

- They are **not embeddings.** The e-means paper describes its method for learned vectors. Detector readouts have a different geometry: sparse, heavy-tailed, and driven by one physical variable.
- They have a **physical meaning we can check.** Every shower comes with the energy of the particle that made it, so we can ask whether the clusters mean something, which we cannot do for GloVe.
- They are **small** (about 121,000 rows), so at k = 4,096 there are only about 30 showers per cluster. That is a harsh regime for a mini-batch method.
- Neither paper evaluates them, based on the dataset lists we examined. As in the first post, this does not claim the data was never used in clustering research.

Per the usual KEO rule, these results are **reported separately and never pooled** with the embedding datasets: the cost to match Lloyd\@25 depends on the geometry of the data, and this geometry is different.

## 2. Prerequisites in five minutes

This section is a short recap. The first post has the derivations; if you read it, skip to section 3.

### 2.1 k-means and Lloyd's algorithm

Given \(n\) vectors \(x_i\in\mathbb{R}^d\), k-means looks for \(k\) centroids \(c_1,\ldots,c_k\) that minimise the average squared distance from each vector to its nearest centroid:


$$
\mathrm{MSE}(C)=\frac{1}{n}\sum_{i=1}^{n}\min_{j}\|x_i-c_j\|_2^2
$$


Lloyd's algorithm alternates two steps: assign every vector to its nearest centroid, then move each centroid to the mean of its vectors. One full assignment step costs \(n\times k\) vector-centroid comparisons, which is what makes large k expensive.

### 2.2 e-means: change how centroids are updated

e-means does not wait for a full pass to move the centroids. It processes mini-batches and keeps, for every centroid, a running **sum** and **count** of the vectors assigned to it, updated with an exponential moving average. A schedule shrinks the step size over time, and clusters that die (receive no vectors) are revived. The idea is that the centroids can be good after about two passes over the data instead of 25.

### 2.3 o-means: change how the nearest centroid is found

o-means keeps the e-means updates but replaces the exhaustive search for the nearest centroid by a two-level index. The \(k\) centroids are grouped into `nlist` coarse cells. For each vector it first finds the closest few cells, then searches only the centroids inside `nprobe` of them. If the right cells are probed, the answer is the same as exact search at a fraction of the cost. The risk is a **miss**: the true nearest centroid sits in a cell that was not probed. Note that the o-means paper has not been released; everything here uses **our reconstruction** from the project page.

### 2.4 How we compare: Lloyd\@25, passes and scans

- **Lloyd\@25** is our reference: Lloyd's algorithm for 25 iterations from the same starting centroids and seed.
- **Relative test MSE** is the held-out error of a method divided by that of Lloyd\@25, minus one. Negative means better than Lloyd\@25.
- **Cost to match** is the number of passes (or scans) at which a method's relative test MSE crosses 0, interpolated between our budgets and taken per seed, then the median over 3 seeds.
- A **pass** is one pass over the training rows. A **full scan** is \(n\times k\) distance computations, so an exact method costs one scan per pass and o-means costs less per pass. Scans are counted, not timed, so they do not depend on the machine.
- A seed is **censored** when the method is already at or below Lloyd\@25 at our smallest budget (1 pass). Its true crossing is earlier than we can measure, so we count it as 1 pass, which is an upper bound.

## 3. The physics in one page

You do not need particle physics to follow the rest, only five words.

- **Calorimeter.** A detector that measures a particle's energy by stopping it. A particle enters dense material and loses its energy in a cascade of secondary particles.
- **Shower.** That cascade. A **photon** produces an electromagnetic shower: compact, and very similar from one photon to the next at a given energy. A **charged pion** produces a hadronic shower: wider, deeper, and much more variable, and part of its energy is typically not seen by the detector.
- **Layer.** The calorimeter is built as a stack of layers, and the energy is recorded layer by layer. Dataset 1 follows ATLAS numbering. As we understand it, layers 0 to 3 are the electromagnetic part (a pre-sampler and three sampling layers) and layers 12 to 14 are the first hadronic (tile) layers. The data agrees: high-energy photon showers peak in layer 2, and the pion showers put energy into layers 12 to 14 that low-energy photons barely reach.
- **Voxel.** One cell of the readout. Within a layer the cells are arranged by **radial bin** (distance from the shower axis) and, in some layers, **angular bin** (angle around the axis). One voxel holds one number: the energy deposited there, in MeV.
- **Incident energy.** The energy of the particle that started the shower. It is not part of the 368 or 533 features. It is stored beside each shower, and the clustering never sees it.

That last point is what makes this dataset useful for checking cluster quality: incident energy is a physical covariate, not a ground-truth label (showers at one energy still differ), but it is a meaningful thing to compare clusters against.

## 4. The dataset

### 4.1 What one row is

One row is one simulated shower, written as one vector with one entry per voxel, ordered layer by layer. The binning file published by the challenge says how many voxels each layer has:

| Layer | Photons: radial × angular bins = voxels | Pions: radial × angular bins = voxels |
| --- | --- | --- |
| 0 | 8 × 1 = 8 | 8 × 1 = 8 |
| 1 | 16 × 10 = 160 | 10 × 10 = 100 |
| 2 | 19 × 10 = 190 | 10 × 10 = 100 |
| 3 | 5 × 1 = 5 | 5 × 1 = 5 |
| 12 | 5 × 1 = 5 | 15 × 10 = 150 |
| 13 | not present | 16 × 10 = 160 |
| 14 | not present | 10 × 1 = 10 |
| **Total \(d\)** | **368** | **533** |

So a photon shower is mostly the middle of the electromagnetic calorimeter (layers 1 and 2 hold 350 of the 368 voxels), while a pion shower reaches into three hadronic layers that hold 320 of its 533 voxels.

### 4.2 The numbers

We use the files exactly as the challenge ships them: a training file and a separate evaluation file for each particle (Zenodo record 8099322, DOI 10.5281/zenodo.8099322, checksums verified). We did not resplit.

| | Photons (`calo1photons368`) | Pions (`calo1pions533`) |
| --- | --- | --- |
| Training showers | 121,000 | 120,800 |
| Features \(d\) (voxels) | 368 | 533 |
| Evaluation showers | 121,000 | 120,800 |
| Held-out validation / test (50/50 split of the evaluation file, seed 0) | 60,500 / 60,500 | 60,400 / 60,400 |
| Eval showers removed as duplicates of training rows | 0 | 0 |
| Non-zero voxel entries (train) | 67.7 % | 41.3 % |
| All-zero showers (train / eval) | 4 / 6 | 942 / 973 |
| Unique rows (train) | 120,997 | 119,858 |
| Largest single voxel value (train) | about 1.8 × 10⁶ MeV | about 2.0 × 10⁶ MeV |
| Median deposited / incident energy | 0.975 | 0.78 |
| Converted file (float32, raw MeV) | 357 MB | 516 MB |
| \(n/k\) at k = 256 / 1,024 / 4,096 | 473 / 118 / 29.5 | 472 / 118 / 29.5 |

### 4.3 The incident energies

There are **15 discrete incident energies**, doubling from 256 MeV to 4,194,304 MeV (about 4 TeV). For photons there are 10,000 training showers at each energy up to 262,144 MeV, then 5,000, 3,000, 2,000 and 1,000 at the four highest. Pions follow the same scheme, with 9,800 showers at 262,144 MeV. That is why the highest-energy points in some figures below are noisier: about 500 test showers at 4 TeV.

### 4.4 Four things that make this data awkward

1. **Sparsity.** About a third of photon entries and nearly 60 % of pion entries are exactly zero. Low-energy showers touch only a few voxels.
2. **Scale.** Entries range from fractions of an MeV to about 2 × 10⁶ MeV. The total deposited energy is about the incident energy, so it also spans about four orders of magnitude between the lowest and highest energies. **If we clustered the raw numbers, k-means would mostly sort showers by their total energy**, because the distance would be dominated by a few huge voxels.
3. **All-zero showers.** A shower that deposited nothing is a real observation, not a duplicate. Photons have 4 in training, pions have 942 (0.8 %). We keep them. This needed a rule in the data pipeline, because the standard "remove evaluation rows that also appear in training" step would otherwise delete every all-zero evaluation shower, since training has some too.
4. **Pions are not photons.** Pion showers fluctuate far more: the deposited energy has a long tail down to about 20 % of the incident energy, and the all-zero showers form a sizeable group. We do not reuse photon conclusions for pions.

### 4.5 What a centroid looks like

Two pictures make the features concrete. Below, each cluster centre of the k = 1,024 k-means solution is drawn back in MeV, layer by layer, for six clusters from low to high energy (blue), next to the nearest e-means centroid after 2 passes (orange).

![Energy per detector layer for six k-means centroids, from low to high incident energy, with the nearest e-means centroid after 2 passes overlaid, on a log axis.](figures/photons-c3_layer_profiles_k1024.png)

*Figure 1. Photon centroids' energy per layer (k = 1,024, seed 0). The numbers in each panel title are the centroid's mean log₂ incident energy in MeV (8.5 is about 360 MeV, 20 is about 1 TeV). Low-energy showers peak in layer 1; from about 8 GeV upward they peak in layer 2 and leak into layers 3 and 12. The e-means centroid follows the k-means one closely except where the energy in a layer is tiny.*

The second picture draws the same idea on the detector itself: for two centroids (a low-energy and a high-energy one), the energy in every voxel of every layer, radial bin across and angular bin up.

![Voxel energy of a low-energy and a high-energy photon centroid in each of the five layers, for k-means and for e-means after 2 passes.](figures/photons-c4_detector_images_k1024.png)

*Figure 2. Photon centroids as detector images (k = 1,024, seed 0), one shared colour scale, brighter is more energy. The low-energy centroid is a small blob in the middle of layer 1; the high-energy centroid fills every layer, strongest near the shower axis (left) in layer 2.*

And one picture of the whole data cloud. Projecting 20,000 test showers onto their two leading principal components keeps 80.8 % of the spread, and colouring them by incident energy shows how much of the structure is one variable:

![Two-dimensional projection of 20,000 photon test showers coloured by incident energy, with k-means, e-means and o-means centroids at several budgets drawn on top.](figures/photons-c5_event_field_k1024.png)

*Figure 3. Photon showers (grey-to-yellow, by log₂ incident energy) projected on two of 368 directions, with centroids (k = 1,024, seed 0) of each method on top. The picture shows only two directions, so it does not show that distances in the full space are preserved, and showers are coloured by energy, not by cluster. What it does show is that the data is a thin band ordered by energy, and that the centroids of all three methods follow it.*

## 5. How we prepare the features

This was decided and written down **before any benchmark run**, so it could not be tuned on the outcome.

**Primary recipe: \(\log(1+x)\) of the MeV value, then a z-score per voxel using training statistics only.** The log compresses a range of many decades to a few units, keeps zeros at zero, and keeps the energy information. The z-score then puts every voxel on the same scale. After it, Euclidean distance means "how different is the shape and size of this shower, voxel by voxel, on a log scale".

The downside, stated up front: **the z-score gives a rarely-hit voxel the same weight as a busy one.** The rarest voxel is non-zero in only 8.0 % of photon training rows (14.3 % for pions). No voxel is constant or never active, and the largest standardised value is 9.9 for photons and 6.6 for pions, so there are no wild outliers to clip.

We did not choose this recipe because it is best. We chose it because it is defensible, and then, in section 13, we ran the three obvious alternatives to see how much the choice matters: raw MeV, raw MeV z-scored, and each shower divided by its own total energy ("energy fraction", which keeps only the shape).

## 6. The experiment

| Parameter | Configuration |
| --- | --- |
| Datasets | `calo1photons368` and `calo1pions533`, one benchmark each |
| Preprocessing | \(\log(1+x)\), then z-score with training statistics (primary) |
| Cluster counts | 256; 1,024; 4,096 |
| Random seeds | 0, 1, 2 |
| Algorithms | Lloyd (1, 2, 3, 5, 10, 25 iterations); e-means and o-means (1, 1.5, 2, 3, 5, 8, 12.8 passes) |
| e-means recipe | `official` (the constants of the authors' code) |
| Implementations | our reference code for all three; the authors' code for Lloyd\@25 and e-means |
| Initialisation | k randomly chosen training rows, seeded, the same for every method |
| Train-error rows | all training rows (no subsample) |
| Experiment cells | 252 per dataset, 0 failed |
| Hardware | Apple M4, CPU only, 4 torch threads |
| Package | keo 0.1.5 |

The authors' o-means needs CUDA and is not available to us, so it is skipped, as in every KEO benchmark. **Every o-means result in this post is for our reconstruction.**

### 6.1 The o-means index had to be set by hand

In the library defaults, the o-means search at k = 256 and k = 1,024 compares each shower against **more than 100 % of the centroids**, which is exact search and a meaningless comparison. So we set the index explicitly for every k before running anything, with one setting for both particle types: 32 cells (so the cell size is k / 32) and 12 cells probed.

| k | Cells (`nlist`) | Cells probed (`nprobe`) | Centroids per cell | Nominal comparisons per shower | Share of exact search |
| --- | --- | --- | --- | --- | --- |
| 256 | 32 | 12 | 8 | 128 | 50.0 % |
| 1,024 | 32 | 12 | 32 | 416 | 40.6 % |
| 4,096 | 32 | 12 | 128 | 1,568 | 38.3 % |

This matters for reading the results. **Each o-means pass costs roughly 38 to 50 % of an exact pass by construction**, so its cost in scans can be no lower than about 0.4 to 0.5 at one pass. What the experiment can say is whether quality survives that cheaper search, and how many passes it needs.

## 7. Results: how many passes are needed?

### 7.1 Photons

![Gap to k-means after 25 iterations against passes over the data for photons, in three panels for k = 256, 1,024 and 4,096.](figures/photons-convergence.png)

*Figure 4. Photons: relative test MSE against Lloyd\@25 as a function of passes. Blue is Lloyd, orange e-means, green our reconstructed o-means; filled markers are our implementation, hollow markers the authors' (there are no hollow o-means markers). The shaded band is the range over 3 seeds. The title baked into the image uses a looser rule (within 0.5 % of Lloyd\@25) than the table below (crossing 0).*

### 7.2 Pions

![Gap to k-means after 25 iterations against passes over the data for pions, in three panels for k = 256, 1,024 and 4,096.](figures/pions-convergence.png)

*Figure 5. Pions, same layout. The curves start higher (k-means is further from its own answer after 1 pass) and the seed bands are wider at k = 256.*

### 7.3 Cost to match Lloyd\@25

| Dataset | k | e-means (ours), passes | e-means (authors), passes | o-means, passes | e-means (ours), scans | o-means, scans |
| --- | --- | --- | --- | --- | --- | --- |
| Photons | 256 | 1.23† | 1.09† | ≤ 1.00‡ | 1.21 | 0.56‡ |
| Photons | 1,024 | 1.83 | 1.56 | 1.60 | 1.79 | 0.62 |
| Photons | 4,096 | 1.86 | 1.41 | ≤ 1.00‡ | 1.82 | 0.37‡ |
| Pions | 256 | 1.47 | 1.39 | 1.51 | 1.43 | 0.98 |
| Pions | 1,024 | 1.87 | 1.49 | 1.72 | 1.83 | 0.76 |
| Pions | 4,096 | 1.79 | 1.32 | ≤ 1.00‡ | 1.75 | 0.45‡ |

Median over 3 seeds. † One of the three seeds was already below Lloyd\@25 at 1 pass and counts as 1 pass. ‡ All three seeds were already below Lloyd\@25 at 1 pass, so the passes value is an upper bound, and the scans value is the cost of that first pass (an upper bound too).

Across seeds, e-means (ours) crossed at 1.00 to 1.27 passes (photons, k = 256), 1.76 to 1.87 (photons, k = 1,024), 1.84 to 1.86 (photons, k = 4,096), 1.45 to 1.87 (pions, k = 256), 1.77 to 1.91 (pions, k = 1,024) and 1.78 to 1.79 (pions, k = 4,096). The o-means range is widest for pions at k = 256: 1.06 to 2.04 passes.

What the table shows:

- **e-means beats Lloyd's iteration count everywhere**, as it did on the earlier datasets. 1.1 to 1.9 passes against 25 iterations is the range, across both particle types and all three k.
- **Lloyd's own convergence here is fast in error terms but not in its first steps.** After one iteration Lloyd is 3.5 / 2.4 / 1.3 % above its 25-iteration answer for photons (k = 256 / 1,024 / 4,096) and 5.3 / 3.7 / 2.1 % for pions. After ten iterations it is within 0.19 / 0.07 / 0.02 % (photons) and 0.38 / 0.14 / 0.03 % (pions). So the Lloyd\@25 bar is close to a converged answer for this data, and the useful way to read the result is that e-means gets there in the time Lloyd needs for its first or second step.
- **The passes needed are very stable across seeds at large k** (for photons at k = 4,096, 1.84 to 1.86). That is unlike HIGGS in the first post, where the seed range was wide.
- **Our e-means needs somewhat more passes than the authors'.** The difference is 0.1 to 0.5 passes, as in the earlier datasets. Section 9 looks at it.
- **o-means matches Lloyd\@25 at about the same number of passes as e-means, or fewer.** At k = 4,096 it was already below Lloyd\@25 after its first pass on both particle types, in every seed.

### 7.4 A caveat on the highest budget

In every k = 4,096 panel, our e-means and our o-means jump **up** at 12.8 passes, to about +0.7 % above Lloyd\@25 (photons +0.68 % and +0.65 %, pions +0.73 % and +0.74 %), while the authors' e-means stays about 0.4 to 0.7 % **below**. Our code is not converging worse with more training: at 8 passes it is 0.3 to 0.6 % below Lloyd\@25.

We have a likely explanation but have not tested it. At 12.8 passes the scaling law picks a batch size of 32,768. With 121,000 rows that is three full batches per epoch, and **our implementation drops the remainder rows of every epoch: 18.8 % of the data** at that setting (the smaller batch sizes at the other budgets drop 1.8 to 5.2 %). It also makes 38 centroid updates against 51 for the authors' code. This is the same suspect as the fractional-pass schedule in the first post, and the small n here makes it much more visible. It remains a hypothesis until we change the remainder handling and re-run.

## 8. Computational work: where o-means earns its place

### 8.1 Full-scan equivalents

![Gap to k-means after 25 iterations against work in full scans of the data for photons, in three panels.](figures/photons-efficiency.png)

*Figure 6. Photons: relative test MSE against work in full scans (distance computations divided by n × k). An exact pass costs 1 scan, so the e-means curve sits at nearly the same positions as in Figure 4, and the o-means curve is shifted left by the cost of its smaller search. The title baked into the image quotes the looser 0.5 % rule.*

![Gap to k-means after 25 iterations against work in full scans of the data for pions, in three panels.](figures/pions-efficiency.png)

*Figure 7. Pions, same layout.*

In the table of section 7.3, the work needed to match Lloyd\@25 was:

| Dataset | k | o-means scans ÷ e-means scans |
| --- | --- | --- |
| Photons | 256 | 0.47 (upper bound) |
| Photons | 1,024 | 0.35 |
| Photons | 4,096 | 0.20 (upper bound) |
| Pions | 256 | 0.69 |
| Pions | 1,024 | 0.41 |
| Pions | 4,096 | 0.26 (upper bound) |

**The saving grows with k**, on both particle types: o-means needs about half to two thirds of e-means' work at k = 256 and about a fifth to a quarter at k = 4,096. This is the pattern the o-means project page describes, and it is the opposite of NYTimes-256 in the first post, where the saving was small.

![Cost to match Lloyd's best answer against the number of clusters, in passes and in full scans, for photons.](figures/photons-d2_cost_vs_k.png)

*Figure 8. Photons: cost to match Lloyd\@25 as k grows (median line, min to max band over 3 seeds). Where all seeds of o-means were already below Lloyd\@25 at 1 pass (k = 256 and 4,096), the passes are an upper bound. The x axis labels are crowded because k is on a log scale; the three points are k = 256, 1,024 and 4,096.*

One honest reading: because of the index setting in section 6.1, a part of that saving is the design. A search of 38 % of the centroids costs 0.38 of a scan, and at k = 4,096 o-means needs only one pass. What the data adds is that **quality was not lost** when the search was cut. That is what the next check measures.

### 8.2 Does the index find the true nearest centroid?

We rebuilt the o-means index on the 2-pass centroids (seed 0) and counted how often the exact nearest centroid was **not** inside the probed cells.

![Missed-nearest rate against cells probed, cell-size distribution and nominal versus actual comparisons per shower, for photons at three values of k.](figures/photons-c6_omeans_index.png)

*Figure 9. Photons: left, the share of test showers whose true nearest centroid was missed, against the number of cells probed (the circled point, 12, is the benchmark setting); middle, how unevenly the centroids fall into the 32 cells; right, centroids actually compared per shower as a share of k, solid, against the nominal figure, dashed.*

At 12 cells probed, the miss rate was **0.000 % at k = 256 and 1,024, and 0.002 % at k = 4,096** for photons, and **0.018 %, 0.005 % and 0.007 %** for pions. The comparisons actually made were 51 %, 42 % and 38 % of k for photons (against 50 %, 41 % and 38 % nominal), so the cell sizes are uneven but only slightly. For scale, in the first post the same index missed the nearest centroid for about 3 % of points on GloVe-100 and about 8 % on NYTimes-256.

A cheaper setting would probably also have worked. At 4 cells probed (13 to 15 % of k at k = 4,096) the miss rate was 0.035 % for photons and 0.9 % for pions. We did not run the benchmark at that setting, so this is an indication, not a result. We do not know why this index is so accurate on calorimeter data; a candidate is that the showers lie on a narrow band ordered by energy (Figure 3), so neighbouring centroids tend to land in the same cell, but we have not tested it.

![Missed-nearest rate against cells probed for pions at three values of k.](figures/pions-c6_omeans_index.png)

*Figure 10. Pions: the same diagnostics. The miss rate falls more slowly with cells probed than for photons (at 4 cells it is still about 0.9 %), then reaches almost zero at the benchmark setting.*

## 9. Does our e-means agree with the authors' e-means?

![Difference in test error between our e-means and the authors' e-means for each pass setting, for photons.](figures/photons-parity.png)

*Figure 11. Photons: difference in held-out error between our e-means and the authors' e-means at each budget.*

The target from the first post is agreement within 0.5 % in test MSE. The largest absolute difference across all budgets was:

| Dataset | k = 256 | k = 1,024 | k = 4,096 |
| --- | --- | --- | --- |
| Photons | 0.22 % | 0.36 % | **1.15 %** |
| Pions | 0.32 % | 0.45 % | **1.47 %** |

So the gate **passes at k = 256 and 1,024 on both datasets and fails at k = 4,096**. At k = 4,096 the failures are exactly two budgets: 1.5 passes (0.78 % photons, 1.01 % pions) and 12.8 passes (1.15 % and 1.47 %). The other five budgets agree within 0.18 %. The Lloyd runs of the two implementations agree to within 0.012 % in every case.

The two failing budgets are the fractional ones with the biggest mismatch in the number of centroid updates (43 against 45 at 1.5 passes, and 38 against 51 at 12.8) and in dropped rows (see section 7.4). This is the same pattern we saw on GloVe-100, NYTimes-256 and Fashion-MNIST, and it is still not isolated by an experiment.

## 10. Does matching Lloyd's error mean finding Lloyd's clusters?

This is the part that we did not set out to measure, and it changes how the headline result should be read. MSE tells us that two clusterings are about equally good at compressing the data. It does not say they are the same clustering. We took seed 0, kept the centroids after every budget, and compared the test-set assignments with those of Lloyd\@25 from the same starting point.

![Adjusted Rand index and Hungarian-matched share of test showers between each method at each budget and Lloyd after 25 iterations, in three panels for k = 256, 1,024 and 4,096.](figures/photons-b1_agreement.png)

*Figure 12. Photons: agreement of each method's test-set partition with Lloyd\@25 (seed 0). Top, the adjusted Rand index (1 means identical); bottom, the share of test showers that sit in the one-to-one best-matched cluster. Lloyd's own earlier iterations are drawn for scale.*

| Photons, after 2 passes (or iterations) | k = 256 | k = 1,024 | k = 4,096 |
| --- | --- | --- | --- |
| Lloyd, adjusted Rand index vs Lloyd\@25 | 0.42 | 0.41 | 0.48 |
| e-means, adjusted Rand index vs Lloyd\@25 | 0.39 | 0.25 | 0.13 |
| o-means, adjusted Rand index vs Lloyd\@25 | 0.41 | 0.25 | 0.13 |
| e-means, share in the matched cluster | 0.49 | 0.34 | 0.23 |

The pions show the same trend (e-means adjusted Rand index of 0.57 / 0.47 / 0.35 at k = 256 / 1,024 / 4,096; Lloyd itself is 0.47 / 0.48 / 0.59). Three observations follow:

- **The agreement falls as k grows**, from moderate at k = 256 to weak at k = 4,096. At k = 4,096, only about a quarter of the photon test showers sit in the cluster that is matched to their Lloyd\@25 cluster.
- **Lloyd's own path converges to Lloyd\@25** (0.9 after 10 iterations at k = 4,096), while e-means and o-means stay at about the same low value from the first pass to the last. They are not slowly approaching Lloyd's partition. They settle into a **different** partition of about equal error.
- **The centroids themselves are not close.** For each Lloyd\@25 centroid at k = 4,096 we measured the distance to the nearest e-means centroid after 2 passes: the median is 3.2 (photons) and 4.7 (pions), against typical spacing between Lloyd centroids of 3.6 and 5.6. At k = 256 the median is 1.3 for photons against a spacing of 2.5.

We interpret this as: **at this k and this n, there are many different clusterings with almost the same error**, and the cheap methods find a different one rather than a worse one. That is not a defect of e-means or o-means. It does mean that a claim like "e-means gives the same clusters as k-means" is not what the error comparison supports, and that anything built on specific cluster identities (a codebook, an index of cells) would behave differently. It also fits the setting: at k = 4,096 there are only about 30 showers per cluster. We have only the seed-0 comparison for this, one seed, so we treat the pattern as indicative.

### 10.1 Cluster sizes and dead clusters

![Cluster sizes, largest first, on a log axis for k-means after 25 iterations and for e-means and o-means after 2 passes, in three panels.](figures/photons-b3_cluster_sizes.png)

*Figure 13. Photons: cluster sizes on the training showers for Lloyd\@25 and for each cheap method after 2 passes (seed 0). A curve that falls off a cliff on the right has many tiny or empty clusters.*

At k = 4,096 on photons:

| Method | Empty | One shower | Fewer than 10 showers | Largest cluster ÷ average |
| --- | --- | --- | --- | --- |
| Lloyd, 25 iterations | 0 | 333 | 1,586 | 7.2 |
| e-means, 2 passes | 16 | 13 | 889 | 5.5 |
| o-means, 2 passes | 21 | 14 | 912 | 5.2 |
| e-means, 1 pass | **352** | 199 | 1,530 | 7.6 |

Lloyd leaves **39 % of its clusters with fewer than 10 showers**, which is a lot at about 30 showers per cluster on average. e-means and o-means spread the showers more evenly, but they pay for it in the first passes: after 1 pass e-means has 352 empty clusters, which the revival step reduces to 48 at 1.5 passes and 16 at 2. The "matches Lloyd\@25 in about 2 passes" result therefore comes at a point where 16 clusters are still empty at k = 4,096. We counted them; we did not remove them.

### 10.2 The all-zero showers

The 4 all-zero photon showers in training end up together in one cluster for every method and every k, as do the 942 pion ones. For photons this cluster is tiny and at k = 4,096 holds 89 to 122 showers (3 to 4.5 % of them all-zero). For pions it is the biggest cluster: 2,138 showers in Lloyd\@25 (44 % all-zero), and 1,309 in e-means after 2 passes (72 % all-zero). The ratio of the largest cluster to the average cluster size is 72 for pion Lloyd\@25 and 44 for e-means after 2 passes, against 5 to 7 for photons. **The pions' biggest cluster is a nearly empty-detector cluster, not a physical shower class**, which is a reason to not read their k = 256 to 1,024 results as "physics clusters".

## 11. Do the clusters mean something physically?

The incident energy was never given to the clustering. We can use it to check what the clusters learned. The figure draws one row per cluster, sorted by mean energy, and one column per incident energy; the colour is the share of that cluster's training showers at that energy.

![Heatmaps of cluster composition by incident energy for k-means after 25 iterations and e-means after 2 passes at three values of k, for photons.](figures/photons-c1_energy_composition.png)

*Figure 14. Photons: composition of the clusters by incident energy (seed 0, training showers). A bright diagonal band means clusters are made of one energy; a smear means they mix energies. Left, Lloyd after 25 iterations; right, e-means after 2 passes.*

For photons the picture is clear: **from about 1 GeV upward almost every cluster is made of showers of a single incident energy**, for both methods and at every k. Only the two or three lowest energies mix. The normalised mutual information between cluster and incident energy was 0.61 / 0.53 / 0.48 at k = 256 / 1,024 / 4,096 for Lloyd\@25, and within 0.01 of that for e-means and o-means at 2 passes. (It falls with k because more clusters split one energy into several.)

![Heatmaps of cluster composition by incident energy for k-means after 25 iterations and e-means after 2 passes at three values of k, for pions.](figures/pions-c1_energy_composition.png)

*Figure 15. Pions, same layout. The diagonal is much more smeared: a pion cluster mixes three or four neighbouring energies even at k = 4,096.*

For pions the band is wide, and the mutual information is lower: 0.46 / 0.42 / 0.38 for Lloyd\@25 and, interestingly, equal or slightly higher for e-means after 2 passes (0.46 / 0.42 / 0.39). This fits the physics in section 3: hadronic showers fluctuate, so one energy produces many shower shapes and one shape can come from several energies. Incident energy is a covariate here, not a label, so a low value is not a failure.

### 11.1 Is the match the same at every energy?

"Matches Lloyd on average" could hide a method that is worse at some energies. We split the held-out showers by incident energy and computed the gap to Lloyd\@25 in each stratum, at the smallest budget at which the method matches Lloyd overall.

![Test error of e-means and o-means relative to Lloyd after 25 iterations, for each of the 15 incident energies, at three values of k, for photons.](figures/photons-c2_energy_strata.png)

*Figure 16. Photons: gap to Lloyd\@25 per incident energy (seed 0, test showers). Below 0 means the method is better at that energy. The budget used for each curve is in the CSV. About 500 test showers per energy sit at the top, so the right-hand end is noisy.*

For photons, the gap is within about ±1 % through the middle of the energy range and **negative at the two ends**: down to about −12 % at 4 TeV for k = 256, and −2 % to −3 % at both ends for k = 4,096. For pions it is the low-energy end that stands out, with −7 % at 256 MeV at k = 1,024 and −10 % at k = 4,096.

![Test error of e-means and o-means relative to Lloyd after 25 iterations, for each of the 15 incident energies, at three values of k, for pions.](figures/pions-c2_energy_strata.png)

*Figure 17. Pions, same layout.*

So the cheap methods are **not worse than Lloyd\@25 at any energy** in this seed. They are better at the extremes. We do not know why. Possible reasons are that Lloyd allocates its clusters by density and so under-serves the sparse ends of the range, or just noise in strata with a few hundred showers; we have tested neither. We have one seed here, so we would not quote the size of those gains.

![Voxel energy of a low-energy and a high-energy pion centroid in each of the seven layers, for k-means and for e-means after 2 passes.](figures/pions-c4_detector_images_k1024.png)

*Figure 18. Pion centroids as detector images (k = 1,024, seed 0). Compare with Figure 2: the high-energy centroid now fills the three hadronic layers (12 to 14) too, and the low-energy centroid is again a small blob in layer 1.*

## 12. What the two particle types do differently

| | Photons | Pions |
| --- | --- | --- |
| Voxels | 368 | 533 |
| Non-zero entries | 67.7 % | 41.3 % |
| All-zero training showers | 4 | 942 |
| Lloyd after 1 iteration, above Lloyd\@25 at k = 256 | +3.5 % | +5.3 % |
| e-means, passes to match at k = 256 / 1,024 / 4,096 | 1.23 / 1.83 / 1.86 | 1.47 / 1.87 / 1.79 |
| o-means, scans to match at k = 256 / 1,024 / 4,096 | 0.56 / 0.62 / 0.37 | 0.98 / 0.76 / 0.45 |
| Parity (largest difference) at k = 4,096 | 1.15 % | 1.47 % |
| Mutual information with incident energy at k = 1,024 (Lloyd\@25) | 0.53 | 0.42 |
| Largest cluster ÷ average, Lloyd\@25 at k = 4,096 | 7.2 | 72 |

The two datasets give the same ranking of methods and the same trend of the o-means saving with k, but pions are the harder case on every measure. The conclusion we draw is modest: the **e-means and o-means behaviour is similar across two different kinds of showers**, so the result is less likely to be a quirk of one dataset. It is still the same detector, the same simulation and the same operating point.

## 13. Does the cost depend on how the showers are scaled?

We re-ran the three non-primary recipes on the same files, at k = 1,024 and 4,096, three seeds, with the same budgets. Each recipe is compared with **its own** Lloyd\@25, because the error of a method on raw MeV and the error on log-and-z-scored voxels are measured in different spaces and **cannot be compared with each other**. Only the cost to catch the recipe's own Lloyd answer can.

![Cost to match Lloyd after 25 iterations under four ways of preparing the voxel energies, in passes and full scans, at k = 1,024 and 4,096, for photons.](figures/photons-d3_preprocessing_ablation.png)

*Figure 19. Photons: cost for e-means and o-means to match their own recipe's Lloyd\@25 under four preprocessing recipes. One dot per seed, the line is the median; a hollow dot is censored (already at or below Lloyd at 1 pass); an × means that seed never reached Lloyd\@25 at any budget.*

![The same figure for pions.](figures/pions-d3_preprocessing_ablation.png)

*Figure 20. Pions, same layout.*

Passes to match (median over 3 seeds, e-means ours / o-means):

| Recipe | Photons, k = 1,024 | Photons, k = 4,096 | Pions, k = 1,024 | Pions, k = 4,096 |
| --- | --- | --- | --- | --- |
| log1p + z-score (primary) | 1.83 / 1.60 | 1.86 / ≤ 1.00 | 1.87 / 1.72 | 1.79 / ≤ 1.00 |
| raw MeV | 1.06 / 1.30 | ≤ 1.00 / ≤ 1.00 | **5.04** / **4.14** | 1.27 / 1.01 |
| raw MeV, z-scored | 1.29 / 1.05§ | 1.92 / 1.92 | 1.65 / 1.28 | 1.73 / 1.51 |
| energy fraction | **never** / **never** | 1.88 / 1.94 | 2.79 / 3.09 | 1.56 / 1.23 |

§ One of the three seeds never reached Lloyd\@25; the median is over the other two.

What we take from it:

- **The "about 2 passes" figure is not a property of e-means alone. It is a property of e-means and a feature space.** For pions at k = 1,024 on raw MeV it took about 5 passes (3.3 to 7.1 across seeds), which is the slowest result in this post.
- **For photons at k = 1,024 on the energy fraction, neither e-means nor o-means matched Lloyd\@25 within 12.8 passes in any seed.** The best gap they reached was 0.3 to 0.7 % above it. That is a case where the claim fails, and the only one in the experiment where it fails outright.
- **Raw MeV matches Lloyd\@25 fastest for photons**, at about 1 pass. A reason may be that the raw error is dominated by a small number of very high-energy showers, so "matching" mostly measures how soon the few high-energy centroids settle. We have not checked that.
- **Scale is a decision, not a detail.** All four recipes are reasonable ways to prepare calorimeter data, and the cost to match moves between 1 and 5 passes among them, for the same algorithm on the same showers.

## 14. What this experiment establishes, and what it does not

### 14.1 What it supports

1. e-means reaches Lloyd\@25 quality in about 1.1 to 1.9 passes on both CaloChallenge Dataset 1 particle types at k = 256, 1,024 and 4,096 (primary preprocessing).
2. Our o-means reconstruction matches it with about the same number of passes or fewer, and its work falls from about half to two thirds of e-means' at k = 256 to about a fifth to a quarter at k = 4,096.
3. On this data the o-means index almost never missed the true nearest centroid at the benchmark setting (at most 0.02 % of test showers), so the saving was not paid for in accuracy.
4. Our e-means agrees with the authors' within 0.5 % at k = 256 and 1,024, and at k = 4,096 except at 1.5 and 12.8 passes.
5. The result depends on the preprocessing, by up to a factor of five in passes and in one case by failing to match at all.
6. Equal error does not mean equal clusters: the partitions found by e-means and o-means agree only weakly with Lloyd\@25 at large k.

### 14.2 What remains unverified

| Limitation | Why it matters |
| --- | --- |
| Three seeds | No significance tests; seed ranges are given, not confidence intervals |
| One machine, CPU only | Scans are hardware-independent; timings are not reported here |
| o-means is a reconstruction | The authors' o-means needs CUDA and is not available |
| n is small (about 121,000) | n/k is 29.5 at k = 4,096; the remainder-row effect (section 7.4) is stronger than on the larger datasets |
| Partition-agreement, energy and index figures use seed 0 | One seed, so they are indicative |
| One detector, one simulation | Datasets 2 and 3 of the challenge (other detectors) are not tested |
| The 12.8-pass spike and the parity failures are not isolated | The dropped-rows explanation is a hypothesis |
| o-means index set once | One setting (32 cells, 12 probed) for all k and both particles; not tuned |
| Primary recipe not shown to be best | It is the pre-registered, defensible choice |
| The 12.8-pass budget at k = 4,096 | Reference e-means and o-means end above Lloyd\@25 there |

### 14.3 A note on the baseline

Lloyd\@25 is not a converged solution. On this data Lloyd is within 0.02 to 0.03 % of its 25-iteration answer after ten iterations at k = 4,096, and e-means and o-means end 0.3 to 0.6 % **below** it at 8 passes. Matching Lloyd\@25 is a soft bar chosen for comparability with the 25-iteration convention, not a claim about the best achievable objective. k-means is a non-convex problem, and in section 10 we saw that very different clusterings have nearly the same error.

## 15. Experiments that would strengthen this

1. **More seeds** (at least 10), and the cluster-level figures over all seeds instead of seed 0.
2. **Fix and re-test the remainder rows.** Make the reference code use the leftover rows of each epoch and re-run 1.5 and 12.8 passes at k = 4,096. If the spike and the parity failures disappear, the hypothesis in section 7.4 is confirmed.
3. **Tune the o-means index.** Probe 4 cells instead of 12 and measure again. If the miss rate stays near 0.04 %, the scan saving at k = 4,096 roughly doubles.
4. **Cluster in a different feature space.** Per-layer scaling, a square-root transform, or clustering the shape and the energy separately. Section 13 suggests the choice matters more than the algorithm.
5. **Datasets 2 and 3 of the challenge** (other detectors, with much larger readouts) and larger k, where the o-means saving should matter most.
6. **GPU runs.** Our timings are CPU-only and are not reported here.
7. **Why the partitions differ.** Compare e-means partitions across seeds with each other, not only with Lloyd, to see whether the cheap methods are consistent among themselves.

## 16. Reproduce it

The two datasets are not downloaded by `keo download`. From the repository root, fetch the four files of Zenodo record 8099322 and the two binning files from the challenge homepage, then convert (here for photons; pions are the same with `pions` and 533):

```
python scripts/convert_physics_dataset.py data/calo1photons368/raw/dataset_1_photons_1.hdf5 \
  --eval-source data/calo1photons368/raw/dataset_1_photons_2.hdf5 \
  --key showers --energy-key incident_energies \
  --out data/calo1photons368/calo1photons368.hdf5
```

The converted file keeps raw MeV (float32) plus the incident energies. The \(\log(1+x)\) and the z-score are applied when the data is prepared, which is how the four preprocessing recipes share one file. The SHA-256 of each converted file is pinned in its dataset config, and a rebuild from the verified sources gives the same digest. Then:

```
uv run keo run bench_calo1photons368        # 3 k values x 3 seeds, resumable
uv run keo run bench_calo1pions533
uv run keo figures bench_calo1photons368 --theme both
uv run keo run ablate_calo1photons368_raw   # and _rawz, _frac; the same for pions
```

The cluster-level figures (sections 8.2, 10, 11 and the ablation figure) come from a script that re-fits seed 0 and checks that the test MSE equals the stored one exactly (it did, to 0.0 difference, for both datasets):

```
uv run python scripts/calo_cluster_eval.py capture photons
uv run python scripts/calo_cluster_eval.py analyze photons
uv run python scripts/calo_cluster_eval.py ablation photons
```

Every figure has a CSV with the exact numbers beside it in `results/bench_calo1photons368/` and `results/bench_calo1pions533/`. Seeds 0, 1 and 2 are in the experiment configs, and `uv.lock` pins the Python dependencies. The benchmarks ran on an Apple M4, CPU only, with keo 0.1.5.

## 17. Conclusion: the same two ideas, a different kind of data

The first post tested two ideas on embeddings: update the centroids more often (e-means) and search for them more cleverly (o-means). The calorimeter showers test the same ideas on data with a different shape.

**e-means carried over.** About 1.1 to 1.9 passes against Lloyd's 25, on photons and pions, at three cluster counts, with narrow seed ranges at large k.

**o-means carried over better than we expected.** Its saving grew with k and its index missed almost nothing, which is the case that the project page describes and the opposite of NYTimes-256. A part of that saving is the index setting we chose, and the measured miss rate shows that setting was not too aggressive.

**The caveats are as important as the headline.** Equal error was not equal clusters, so "e-means finds what k-means finds" is not what we measured. The cost to match depended strongly on how the voxel energies were scaled, and for the energy fraction at k = 1,024 it did not match at all. And our e-means again disagrees with the authors' at the fractional budgets at k = 4,096, with a likely, untested cause.

These results remain preliminary: three seeds, one machine, no significance tests, an o-means reconstruction, and a single detector. The next steps are to resolve the implementation difference, to test how far the index can be cut, and to try the other detectors of the challenge.

The broader lesson is the one from the first post, with a new emphasis: **how a method performs depends on the geometry of the data and on the features you give it, not only on the algorithm.** In a detector, a choice as plain as "which scale do the voxels use" can change the answer by more than the choice of algorithm.

## References and further reading

1\. **CaloChallenge 2022: the Fast Calorimeter Simulation Challenge** — the community challenge that produced the data.

  [CaloChallenge homepage](https://calochallenge.github.io/homepage/).

2\. **CaloChallenge 2022 Dataset 1 (ATLAS photons and pions)** — the files used here, with the binning definition of the voxels.

  [Zenodo record 8099322](https://doi.org/10.5281/zenodo.8099322).

3\. **e-means: outperforming k-means (in one-tenth the epochs)** — Swann Bessa et al. (2026).

  [Read the e-means paper (arXiv)](https://arxiv.org/abs/2611.09501).

4\. **FAISS** — the library the authors' e-means is part of.

  [FAISS GitHub repository](https://github.com/facebookresearch/faiss).

5\. **Rethinking K-Means: How e-Means and o-Means Reduce Clustering Computation** — the first KEO post, with the derivations, the embedding datasets and HIGGS.

  [Read the first post](../glove-e-means-o-means/).

6\. **o-means implementation details:** The authors' o-means needs CUDA, so we could not run it, and we found no public paper or repository for it. Our reconstruction is based on the project page; the exact algorithm remains unverified.
