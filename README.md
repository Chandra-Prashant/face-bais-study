# Face Bias Study

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

An empirical investigation into demographic bias and performance disparities across computer vision and facial recognition models. This project provides scripts, datasets, and evaluation frameworks to audit algorithmic fairness across diverse demographic attributes (e.g., age, gender, ethnicity).

---

## 📌 Project Overview

Facial analysis systems often exhibit performance gaps when evaluated on underrepresented demographic groups. This repository aims to:
- **Benchmark** popular facial recognition / detection models against balanced datasets.
- **Quantify** fairness using key performance metrics across intersecting demographic groups.
- **Analyze** root causes of model bias (e.g., dataset imbalance, feature representation errors).

---

## 🛠️ Features

- **Automated Benchmarking:** Test models against standard fairness datasets (e.g., FairFace, UTKFace).
- **Fairness Metrics:** Calculate Disparate Impact, Equalized Odds, False Positive/Negative Rate disparities across subgroups.
- **Visualization Tools:** Generate confusion matrices, accuracy heatmaps, and ROC curves split by demographic traits.

---

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have Python 3.8+ installed along with `pip`.

### 2. Installation
Clone the repository and install the dependencies:

```bash
git clone [https://github.com/Chandra-Prashant/face-bais-study.git](https://github.com/Chandra-Prashant/face-bais-study.git)
cd face-bais-study
pip install -r requirements.txt
```

