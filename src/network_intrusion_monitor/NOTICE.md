# Network Intrusion Monitor Data and Model Attribution

Network Intrusion Monitor's local dashboard includes the existing NSL-KDD reference
models, a small demonstration sample, a sampled explanation background and
aggregate benchmark evidence. It does not include complete training captures,
the original v1 bundle, CIC-IDS2017 assets or research experiment directories.

NSL-KDD source: University of New Brunswick Canadian Institute for Cybersecurity,
https://www.unb.ca/cic/datasets/nsl.html.

M. Tavallaee, E. Bagheri, W. Lu and A. A. Ghorbani, *A detailed analysis of the
KDD CUP 99 data set*, IEEE CISDA 2009, DOI: 10.1109/CISDA.2009.5356528.

The MIT licence applies to this project's software; it does not relicense source
datasets or third-party dependencies. Models are trusted release artifacts with
recorded provenance, not suitable for arbitrary public model uploads. Benchmark
scores do not establish detection on modern production traffic.

The browser UI bundles Lucide 1.90.0. Its upstream licence is included at
`_app/ui_preview/static/vendor/LICENSE`; the corresponding source archive is
recorded in the adjacent README. Chart scripts are served by the installed
Plotly dependency.
