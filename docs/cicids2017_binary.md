# CIC-IDS2017 binary runner

The binary runner verifies and evaluates the cohort defined by the
[preparation protocol](cicids2017_protocol.md). It produced the
[completed research baseline](cicids2017_baseline.md), whose archived evaluation
ID is `cicids2017-binary-v1-draft`. The default command verifies inputs; fitting
requires the explicit `--execute` option. App installation does not execute it.

## Input and execution gates

Install `requirements-cicids2017.txt` in a research environment. LightGBM also
requires the platform's OpenMP runtime. There is no automatic download.

Supply a completed frozen membership study, its expected membership
SHA-256, the immutable five daily CSVs, an explicit attempted-label policy and a
new output directory **outside the repository and both input directories**.
The exact command shape for verification is:

```bash
python scripts/evaluate_cicids2017.py \
  --membership-study /path/to/completed-membership-study \
  --expected-membership-sha256 EXPECTED_MEMBERSHIP_SHA256 \
  --raw-dir /path/to/immutable-daily-csvs \
  --output-dir /path/to/new-binary-study \
  --attempted-policy observed-behaviour
```

This verifies identities and support, prints a plan, and creates no output
directory. Fitting requires deliberately adding `--execute` to the reviewed
command. There are no default data/output paths, remote calls, dashboard changes,
or automatic deployment hooks. Existing output paths and symbolic-link outputs
are refused. A partial run without `COMPLETE.json` is not a successful study.

All completion-listed artifact sizes/hashes, the original release identity and
the preparation source hashes must match. Membership must have both targets in
each retained role, valid primary labels and no retained feature/episode/dependency
overlaps. Raw file identities are verified before execution. Reconstructed
predictors and source labels must match the frozen retained rows. Changing the
prepared cohort requires a separate audited membership version, not a fresh split.

## Prespecified learning and selection

Retain the frozen Monday-Wednesday fitting, Thursday validation and Friday test
membership, including its purged rows. The primary profile remains 80 columns
without ports. The separate `attack-intent` target policy uses the same membership
but defines a separate output study. It cannot replace primary scores post hoc.

Fit StandardScaler and Protocol OneHotEncoder once on retained fitting rows
only. Reuse those transformed arrays across candidates. Transform validation/test
without refitting. No resampling, feature selection, calibration, validation refit,
random resplitting or automated hyperparameter search is included.

The fixed candidate roster, seed 42 and at most two CPU workers are:

1. Prior-probability baseline.
2. Logistic Regression, `lbfgs`, maximum 400 iterations, default C=1.
3. LightGBM with 15 leaves.
4. LightGBM with 31 leaves.

Both tree candidates use 200 estimators, learning rate 0.05, maximum depth 8,
minimum child size 50, maximum bin count 63 and deterministic column-wise mode.
Requested LightGBM load failures stop execution; `--without-lightgbm` explicitly
records a different roster rather than silently dropping candidates.

Each fitting dependency group receives equal total sample weight, normalized to
mean one. The transformer is unweighted but training-side only; the estimator
receives group-balanced weights. No additional class-balanced weighting is applied.
Groups containing both targets remain intact. A convergence warning makes a
candidate ineligible; other captured warnings are reported. Unexpected errors stop
the run. A winning baseline is explicitly flagged, not described as a useful IDS.

For each candidate, select its cutoff using **all validation dependency groups**
and group-balanced F1. Evaluate distinct probability cutoffs plus the 0.5 reference.
Cutoff ties prefer closest to 0.5, then the higher cutoff. Select the candidate
with highest validation group-balanced F1; exact model ties prefer the earlier,
simpler roster entry. Neither test predictions nor test scores enter selection.

Write selection details, the fitted pipeline, and `SELECTION_FROZEN.json` before
reconstructing test predictors. Do not refit the winning model on validation data.
Score test once at the frozen cutoff and the prespecified 0.5 reference. Use
`classes_ == 1` to identify attack probability. The saved pipeline's bare
`predict()` does not apply the separately recorded selected cutoff.

## Group-aware interpretation

At the selected and 0.5 cutoffs, report raw confusion counts, precision, recall,
F1, false-positive rate, accuracy, average precision and ROC-AUC. Report a second
version with equal total mass per dependency group. Weighted confusion values
are weighted masses, not integer record counts. These two estimands are not
interchangeable, and neither estimates real-world deployment prevalence.

Report per-category **binary detection** recall, or benign false-positive rate,
with row/group support. These are not multiclass classification scores. Missing
metric denominators are JSON null, not fabricated zero-success evidence. Report
largest-group share and mixed-label group counts. No ordinary row-bootstrap
confidence intervals or claims of proven packet-level independence are produced.

The audited cohort has unseen validation/test attack families, one group covering
87.8% of test Portscan records, and eleven Heartbleed fitting rows in one group.
Even group-balanced scores do not remove capture-day confounding or make rare-class
performance reliable. This remains a retrospective offline binary attack-shift
challenge, not a production IDS validation or standard closed-set multiclass study.

## Outputs and limits

A new executed study contains its plan, candidate validation probabilities and
cutoff curves, selection and frozen decision policy, fitted pipeline, test
probabilities and both metric reports, source snapshots, dependency versions,
input/code hashes and a final completion manifest. Existing studies are never
overwritten, and no old model/result/notebook/app path is an output target.
Dense batch learning still needs several gigabytes of memory; chunked CSV reading
does not make Logistic Regression or LightGBM fully out-of-core learners.

Dataset redistribution rights remain unresolved; the public workflow distributes
code and aggregate evidence rather than captures, prediction tables or trained
CIC bundles. CI uses synthetic data only. The completed real-data execution is
reported in the baseline document with its failure cases, frozen decision policy
and aggregate provenance. The frozen membership package and raw inputs are
supplied separately, not downloaded or distributed by this runner. Dataset terms
and software test results are independent requirements.
