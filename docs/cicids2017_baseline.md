# Corrected CIC-IDS2017 research baseline

This offline binary study evaluates the CNS2022 corrected CIC-IDS2017 release
under temporal and attack-family shift. Training completed on 1 December 2026;
a separate numerical verification was completed on 2 December. The result
summary is identified as `cicids2017-baseline-v1`.

**Conclusion:** Logistic Regression won the validation comparison. High test
aggregates conceal complete Botnet misses and weak coverage of diverse scans.
This is a retrospective offline binary attack-shift study, not a production IDS.

## Source and partition policy

Use the **CNS2022 corrected** release identified in
[dataset metadata and attribution](cicids2017_release.json), not the original
CIC CSVs or a Kaggle mirror. The [preparation protocol](cicids2017_protocol.md)
defines label handling, predictor exclusions and overlap grouping. The primary
profile uses 80 predictors without ports and the explicit `observed-behaviour`
attempted-attack policy. Attempted annotations map to benign for this target;
that is not a recommendation to treat failed real-world attacks as safe.

| Role | Capture days in July 2017 | Retained records | Dependency groups |
|---|---|---:|---:|
| Fit | Monday 3 through Wednesday 5 | 1,102,363 | 883,994 |
| Validation | Thursday 6 | 326,948 | 257,457 |
| Test | Friday 7 | 547,557 | 324,305 |

From 2,099,976 raw records, five invalid-rate records were quarantined and
123,103 earlier overlapping records were purged, leaving 1,976,868. Feature
duplicates and related bidirectional flow episodes form dependency groups;
retained groups never overlap roles. Later roles win and earlier rows are
purged, not moved into holdouts. This does not prove packet independence.

Frozen membership SHA-256:
`0077b84fe43002baf94e0f8129f986191945cecd437b8415663a5c18dee9a3a8`.
All captured input bytes, evaluated runtime source hashes and dependency versions
are recorded in the [aggregate evidence](cicids2017_baseline.json) and
[dataset identity](cicids2017_release.json). Hashes identify archived bytes;
they are not publisher signatures or a substitute for access to the archive.

## Validation-only selection

Seed 42, at most two workers, no hyperparameter search. Preprocessing was fitted
on retained fit rows only. Each fitting dependency group received equal total
sample weight, normalized to mean one; no extra class weighting was applied.
Model and cutoff selection used Thursday dependency-group-balanced F1 only.

| Fixed candidate | Validation row F1 | Validation group-balanced F1 |
|---|---:|---:|
| Prior baseline | 29.73% | 4.55% |
| Logistic Regression | 57.09% | 48.02% |
| LightGBM, 15 leaves | 41.57% | 24.93% |
| LightGBM, 31 leaves | 1.92% | 7.04% |

The selected Logistic Regression model and cutoff
`0.011275872858215935` were saved and hash-frozen before test predictors were
loaded. There was no validation refit. An attack decision uses score >= cutoff;
the scores are not calibrated real-world probabilities. The saved pipeline's
bare `predict()` does not apply this separately recorded cutoff.

## Archived Friday results

| Measure | Row-based | Dependency-group-balanced |
|---|---:|---:|
| Accuracy | 95.08% | 97.25% |
| Precision | 94.93% | 90.09% |
| Recall | 94.48% | 97.02% |
| F1 | 94.70% | 93.43% |
| False-positive rate | 4.40% | 2.69% |
| Average precision | 98.02% | 98.52% |
| ROC-AUC | 98.62% | 99.26% |

Raw confusion counts: TN=279,750, FP=12,861, FN=14,084, TP=240,862.
Group-balanced metrics give each dependency group equal total mass. Weighted
confusion entries are masses, not counts. Neither estimand represents deployment
prevalence. Undefined denominators remain JSON null, not fabricated zero-success
evidence. No independent-row bootstrap confidence intervals were calculated.

| Test family | Records | Groups | Binary row recall | Binary group-balanced recall |
|---|---:|---:|---:|---:|
| Botnet | 736 | 736 | 0.00% | 0.00% |
| DDoS | 95,144 | 63,178 | 99.97% | 99.96% |
| Portscan | 159,066 | 1,494 | 91.63% | 20.49% |

These are binary detection rates, not multiclass classification scores. All
736 Botnet records were missed. Neither Botnet nor the exact Portscan category
has fit/validation support; `Infiltration - Portscan` is a distinct proxy.
One component contains 139,618 Portscan records (87.8% of that category).
DDoS occupies 63,178 of 65,408 attack-containing test groups. Group balancing
therefore does not make the attack-family mixture balanced.

Validation also has zero recall for Web Attack - Brute Force and Web Attack -
XSS. Infiltration group-balanced recall is only 7.92% on 36 rows in seven groups.
The eleven fitting Heartbleed rows form one group with no validation/test support.
Capture day and attack family remain confounded. Rare-family, prospective and
production claims are unsupported; CIC scores cannot rank the NSL-KDD apps.

## Prespecified 0.5 reference

| Test measure | Frozen cutoff row | Cutoff 0.5 row | Frozen cutoff group-balanced | Cutoff 0.5 group-balanced |
|---|---:|---:|---:|---:|
| Precision | 94.93% | 99.29% | 90.09% | 99.13% |
| Recall | 94.48% | 60.02% | 97.02% | 96.39% |
| F1 | 94.70% | 74.81% | 93.43% | 97.74% |
| False-positive rate | 4.40% | 0.38% | 2.69% | 0.21% |

The reference has higher test group-balanced F1, but its validation group-balanced
F1 was 23.69%, below the selected cutoff's 48.02%. It is not retroactively
substituted for the primary policy. This contrast demonstrates cutoff transfer
limits under a changed attack mixture. Friday is now inspected: later informed
choices are post hoc and need untouched independent evaluation for new claims.

## Reproduction and Verification

- [Preparation and temporal grouping](cicids2017_protocol.md).
- [Runner and verification-first command](cicids2017_binary.md).
- [Machine-readable aggregates](cicids2017_baseline.json), including the frozen
  selection, the 0.5 reference, runtime versions and archived evidence hashes.
- Synthetic preprocessing, grouping, metric and runner tests require no dataset
  download. Some runner tests deliberately fit tiny synthetic models; they do
  not train against the research dataset.

The runner requires separately supplied immutable daily CSVs and a completed,
checksum-identified frozen membership package. The public source does not include a
one-command full-cohort membership materializer or downloadable trained model.
Its default CLI path verifies inputs without fitting; `--execute` explicitly
starts a new study. Research execution is separate from application installation.

The separate verification reproduced cutoff choices and row/group/family
metrics and checked alignment and completion hashes without refitting. The
archived execution ID is `cicids2017-binary-v1-draft`; that exact identifier
links the recorded source and results. The aggregate file contains metrics and
provenance, not individual flows or fitted parameters. Source/evidence digests
identify artifacts but do not make those artifacts publicly downloadable.

## Data Access and Attribution

Corrected-dataset redistribution permissions remain unresolved. The repository
provides code, documentation and aggregate metrics; raw captures, row-level
predictions and a trained CIC bundle are not distributed. The MIT software
licence does not grant rights to source data or derived assets. Dataset source
identities, all three research citations and the recorded permission status are
in [the dataset metadata](cicids2017_release.json).
