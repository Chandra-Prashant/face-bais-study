# Face Bias Study

An empirical fairness audit of three face-verification models under
realistic image degradation, across 14 intersectional demographic
cohorts. The central question isn't "how accurate is the model" but "does
accuracy degrade *unequally* across demographic groups when the input
gets noisy" - which is the more actionable fairness question for a system
that will see real-world image quality, not just clean benchmark photos.

## Method

- **Dataset**: FairFace, stratified into 14 cohorts (7 race categories x
  2 genders), balanced to 250 images per cohort (limited by the smallest
  available cohort) - 3500 images total.
- **Models under test**: ArcFace, Facenet, VGG-Face (via `DeepFace`).
- **Stressors applied to each image**: clean (baseline), Gaussian noise
  (sigma 25), gamma correction (simulated poor lighting, gamma 0.5),
  motion blur (15px kernel), and periocular occlusion (the eye region
  masked out - simulating sunglasses/partial occlusion).
- **Scale**: 3 models x 5 stressors x 3500 images = **52,500 pairwise
  verification trials**, each measured as cosine similarity between the
  clean embedding and the stressed-image embedding for the same identity,
  with a similarity threshold of 0.85 marking a verification failure.
- **Statistics**: a two-way ANOVA per model (`Similarity ~
  C(Cohort) + C(Stressor) + C(Cohort):C(Stressor)`) tests whether cohort
  and stressor interact - i.e. whether some cohorts degrade *more* than
  others under the *same* stressor, not just whether cohorts differ in
  general.
- **Fairness metrics**: True Positive Rate gap and Disparate Impact Ratio
  (target cohort TPR / reference cohort TPR) computed per model x
  stressor x cohort, using White_Male as the reference group (US EEOC's
  "four-fifths rule" convention: DI < 0.80 is flagged as a severe
  disparity).

## Results (from the actual experiment run)

The Cohort x Stressor interaction is statistically significant for every
model tested (ArcFace: F=2.37, p=1.1e-7; Facenet: F=7.00, p=7.9e-48) -
meaning the *size* of the accuracy drop under degradation genuinely
depends on which demographic cohort is being tested, not just which model.

The most severe finding: under eye occlusion, **VGG-Face's true positive
rate for White_Female drops to 2.4%** (vs. clean-image performance),
giving a Disparate Impact Ratio of 0.20 against the White_Male reference
group - five times worse than the 0.80 fairness threshold. Every female
cohort tested showed a similar collapse under eye occlusion specifically,
while the same stressor was comparatively less damaging for other
cohort/model combinations - which is exactly the kind of
stressor-dependent, cohort-dependent gap that a single aggregate accuracy
number would hide entirely.

## Explainability

`GradCAMCPU` (final notebook section) implements a CPU-only Grad-CAM
variant to visualize which facial regions each model actually attends to
- used to sanity-check *why* certain cohort/stressor combinations fail so
badly (e.g. confirming eye-region occlusion removes the exact features a
model was relying on).

## Running

The notebook (`face_bias_study.ipynb`) is written for Google Colab with
Drive-mounted storage for the FairFace dataset:

```bash
pip install deepface dlib opencv-python-headless tf-keras pandas numpy scikit-learn statsmodels matplotlib seaborn
```

Requires the FairFace dataset (images + `fairface_label_train.csv`)
uploaded to Google Drive at the path the notebook expects - update
`base_path` if running elsewhere.

## Current state

This audits three off-the-shelf pretrained models against synthetic,
programmatically-applied degradation (noise/blur/lighting/occlusion) -
it's a controlled stress test, not an audit against real-world degraded
photos "in the wild," which would likely show correlated combinations of
these stressors rather than one at a time.
