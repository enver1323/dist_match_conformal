# (ICML26) DistMatch: Adaptive Binning via Distribution Matching for Robust Sequential Conformal Prediction

This is the official repository containing the source code for **"DistMatch: Adaptive Binning via Distribution Matching for Robust Sequential Conformal Prediction"**.

The codebase is built on top of the existing work [HopCPT](https://github.com/ml-jku/HopCPT).

## Introduction
**Sequential conformal prediction relies on residual exchangeability** — routinely violated by **temporal dependencies** and **distributional shifts**.

<p align="center">
  <img src="./figures/dist_vs_spci.png" width="500"/>
  <br/>
  <em>Figure 1. DistMatch adapts to extreme distribution shifts via local quantile estimation.</em>
</p>

Prior methods restore exchangeability via **reweighting**, but optimal weights are hard to estimate and small misspecifications **distort the empirical residual distribution**.

**DistMatch replaces reweighting with KS-based distribution matching.** Real-world residuals are highly skewed, and the **Kolmogorov–Smirnov statistic** reliably distinguishes them without temporal assumptions.

<p align="center">
  <img src="./figures/ks_test_residuals.png" width="500"/>
  <br/>
  <em>Figure 2. The KS statistic distinguishes two highly skewed residual distributions.</em>
</p>

A binary tree recursively partitions residuals into **approximately exchangeable leaves** with bounded distributions. Each leaf runs **online quantile regression** for **locally adaptive** inference, and a **bootstrap ensemble** of diverse split anchors preserves validity under **severe shifts**.

🏆 We prove **γ-approximate local exchangeability** and a **coverage guarantee**, achieving **state-of-the-art** performance across various real-world datasets.
## Overall Architecture

<table align="center">
  <tr>
    <td><img src="./figures/architecture_train.png" height="250"/></td>
    <td><img src="./figures/architecture_test.png" height="250"/></td>
  </tr>
  <tr>
    <td align="center"><b>(a) Training phase</b></td>
    <td align="center"><b>(b) Inference phase</b></td>
  </tr>
</table>

**Training.** Signed residuals are segmented into patches $(ε̃_t, ε_{t+1})$. At each node, a split anchor $s$ is selected to maximize the **matching-based gain (MG)** score; samples within KS distance $γ$ of $s$ are routed right, the rest left.

**Inference.** An unseen patch $ε̃_T$ is routed to a leaf via the learned anchors. The leaf-local QRF estimates conditional quantiles, with adaptive width refinement. The observed residual is then appended for online QRF updates — the tree structure is fixed.

Following is the pseudo-code of DistMatch:
<p align="center">
  <img src="./figures/pseudo-code.png" width="400"/>
</p>

## Main Results
At α = 0.1 with a Random Forest point predictor, DistMatch attains the target coverage on all five real-world datasets while producing the narrowest intervals and the lowest Winkler scores among valid methods.

<p align="center">
  <img src="./figures/main_result.png" width="800"/>
</p>


<table align="center">
  <tr>
    <td><img src="./figures/dist_w_baselines_elec_forest.png" height="250"/></td>
    <td><img src="./figures/exp_cluster_figure_combined.png" height="250"/></td>
  </tr>
  <tr>
    <td align="center"><b>(a) Visual Comparison of Prediction Intervals</b></td>
    <td align="center"><b>(b) Clustered Results and p-value from DistMatch.</b></td>
  </tr>
</table>

## Install Dependencies 
```
conda env create -f environment.yml
```

## Reproduce Experiments

All experiment scripts are located in the `/scripts` directory. The scripts corresponding to the proposed method can be found in [`/scripts/dist.sh`](/scripts/dist.sh).

```bash
bash scripts/dist.sh
```

Baselines (SPCI, HopCPT, KOWCPI, EnbPI, NexCP, CopulaCPTS, CP) can be reproduced via the corresponding scripts in the same folder.

## Keywords
Conformal Prediction, Time Series, Exchangeability, KS-Test, Trees
