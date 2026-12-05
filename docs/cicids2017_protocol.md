# CIC-IDS2017 preparation and evaluation protocol

Status: historical preparation specification used by the
[completed research baseline](cicids2017_baseline.md) and its
[binary runner](cicids2017_binary.md). Its frozen identifier remains
`cicids2017-cns2022-preparation-v1-draft`. The app edition remains Intrusion
Detector v2; dataset protocol identifiers do not name app editions. Nothing
changes the NSL-KDD reference workflow, `legacy/nsl-kdd`, or notebook outputs.

## Source and permissions

Use only the CNS2022 corrected `CICIDS2017_improved.zip` artifact recorded in
[the release identity](cicids2017_release.json). Its five daily CSVs contain
2,099,976 records and the same 91 columns. They are not the original CIC CSVs,
the earlier WTMC2021 correction, CSE-CIC-IDS2018, or a relabelled Kaggle copy.
The SHA-256 values freeze the downloaded bytes; they are not publisher signatures.

[UNB's permissions](https://www.unb.ca/cic/datasets/) require attribution and
permit reuse/redistribution of its datasets. The corrected archive contains no
licence or README, and the inspected correction pages supply no separate explicit
data licence grant. Research use is contemplated by the authors, but public
redistribution of this corrected release remains unresolved. Do not add raw data,
rows in examples, or dataset-derived downloadable bundles to GitHub/PyPI without
a further permissions review. The code's MIT licence does not relicense the data.
Preserve all three citations in the release identity. No third-party research
implementation is copied here.

## Frozen preparation decisions

- Keep all raw files immutable outside the repository. Verify the recorded file
  hash before reading and after exhausting each bounded iterator; verify row count
  at exhaustion. Consume the iterator completely before declaring a preparation
  complete. No hidden downloads, shared server paths, or output overwrites exist.
- Require the exact source header. Empty/malformed fields, unknown labels, bad
  address/port/protocol metadata, inconsistent attempted annotations, and wrong
  capture dates fail explicitly. Data rows get stable one-based IDs such as
  `monday.csv:1`, independent of pandas indexes and chunk size.
- The primary feature profile has **80 columns**. Exclude `id`, `Flow ID`, IPs,
  timestamps, `Label`, `Attempted Category`, both ports, and both header-length
  columns. The separate port sensitivity profile has **82 columns**; its scores
  must not be substituted for primary-profile scores after examining the test.
- The audit found five rows with infinite rates. Invalid selected predictors
  enter a separate, traceable quarantine return value; no imputation, clipping,
  source rewrite or arbitrary label repair occurs. Missing source fields are
  integrity failures rather than silently accepted extra quarantine rows.
- Both header-length measurements are excluded for every row because 593 rows
  contain suspect negative measurements. Do not drop those 593 records wholesale:
  three of the eleven non-attempted Heartbleed records would be lost. Record the
  anomaly flag as metadata, never as a predictor. Do not guess an overflow repair.
- Preserve `-1` for non-applicable ICMP code/type on non-ICMP flows. For ICMP
  flows, require integer code/type values between zero and 255. Protocol is a
  categorical numeric code, including the audited code 0, not an NSL-KDD token.
- An explicit `attempted_policy` is mandatory. The proposed primary policy,
  `observed-behaviour`, maps attempted annotations to BENIGN, following the
  [authors' guidance](https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html).
  The prespecified `attack-intent` sensitivity maps them to their base attack.
  Preserve raw labels and annotations in either case. These are different target
  definitions, not an instruction to treat failed real-world attacks as safe.
  Never learn attempted categories as additional classes or input features.
- The audit has 27 source labels and 16 base categories. Do not force these into
  NSL-KDD's five categories. Report rare classes, their record/group counts, and
  undefined metrics; do not silently merge them to improve macro-F1.

`make_preprocessor` returns an **unfitted** StandardScaler for numeric columns
and OneHotEncoder for Protocol. A runner must clone and fit it only on
the retained fitting partition. Transform validation/test without refitting.
Do not fit imputation, scaling, resampling, feature selection or calibration on
the whole dataset. No resampling or feature ranking is implemented in this stage.

## Temporal and overlap protocol

The primary challenge is binary detection under time/attack shift:

| Nominal role | UTC capture dates |
|---|---|
| Fit | Monday July 3 through Wednesday July 5, 2017 |
| Validation | Thursday July 6, 2017 |
| Test | Friday July 7, 2017 |

Source rows are not chronologically sorted. Use parsed UTC timestamps and
declared capture days, never a row-number cutoff. The source audit informed this
retrospective protocol; do not call it preregistered or previously uninspected.

Before creating partitions, compute these groups on the **entire prepared
cohort**, not independently per chunk:

1. SHA-256 of ordered, unscaled float64 predictor bytes, with canonical signed
   zero and a schema/version prefix. Targets and excluded metadata cannot affect
   this key. This is a new fingerprint representation, not the audit database's
   JSON fingerprint string; numerical equality has the same declared float64
   interpretation. Missing/nonfinite vectors are refused.
2. Bidirectional endpoint/protocol episodes, sorted by timestamp. A flow ends at
   its timestamp plus `Flow Duration` microseconds. Join overlapping flows or
   gaps of at most 120 seconds using the **running maximum interval end**.
   This conservative relationship is not proof of a packet-level TCP session.
   True packet independence requires further PCAP/extractor validation.
3. Connected components of both relationships, including transitive links.
   A duplicate link and an episode link must not independently leak across roles.

The latest nominal role in a connected component wins. Purge earlier rows;
do not move them into later holdouts. Thus test rows take precedence over
validation and fitting, and validation over fitting. Flows crossing a role's
midnight boundary are purged from the earlier role even if no matching future
record exists. Reject flow intervals extending outside the audited capture window.
Report original/quarantined/purged/retained counts and class/group support.
The retained distributions differ from the raw captures; do not hide that fact.
This is an offline cohort-defined experiment, not a streaming deployment proof.

`partition_support` exposes missing binary classes and unseen multiclass targets.
If a binary role is empty or single-class, stop the future evaluation rather than
searching seeds or relaxing group isolation. Do not promise ordinary closed-set
multiclass results: attack families on Thursday/Friday are absent earlier in the
week. Report known/unseen categories separately; a later closed-set study needs
its own group-aware protocol rather than silently switching to random row splits.

## Historical training approval gates

The baseline completed these gates before its December 2026 execution. They
remain requirements for a separately approved new study, not work performed
when the source or aggregate evidence is installed or tested:

1. Review these preparation choices, label policy and permissions limitations.
2. Materialize a new write-once preparation package with input/code/dependency
   hashes, quarantine, membership, group support and preservation checks. Freeze
   it before training; refuse overwriting old studies or deployment assets.
3. Audit retained support and grouping after the two suspect columns are removed.
   The earlier 82/84-feature audit counts are not results for this 80/82 profile.
4. Implement a separately reviewed runner: prior baseline, Logistic Regression
   and bounded LightGBM candidates, two CPU workers and seed 42. Use validation
   only for model/threshold selection, then freeze both before test scoring.
   Preserve the 0.5 comparison and report precision, recall, F1, average precision,
   false-positive rate, confusion counts and per-class/group support. No accuracy
   target, operationally optimal threshold, or guaranteed improvement is claimed.
5. Keep calibration and uncertainty estimation on independent/group-aware
   training-side data. Never bootstrap repeated flows as independent observations.

The richer dashboard, NSL-KDD model bundles and hosted defaults remain unchanged.
No newer-dataset package is promoted merely because its preprocessing tests pass.

## Local verification

```bash
MPLBACKEND=Agg python -B -m pytest tests/test_cicids2017.py -p no:cacheprovider -W error::FutureWarning
MPLBACKEND=Agg python -B -m pytest tests -p no:cacheprovider -W error::FutureWarning
```

Tests use synthetic fixtures. Only a transformer is fitted on synthetic rows to
verify that holdout transformations do not alter training-side statistics.
No CIC model training occurs, and no downloaded research data are needed in CI.
