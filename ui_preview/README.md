# Network Intrusion Monitor UI Preview

A local browser interface over the existing NSL-KDD reference bundle.
It can run directly from the source checkout as described below. The package's
browser-UI release uses the same files as its default interface; `--ui streamlit`
retains the earlier packaged dashboard. Neither interface changes a hosted app.

With a Python 3.12 virtual environment activated, run from the repository root:

```bash
python -m pip install -r ui_preview/requirements.txt
python -m ui_preview.server --port 8530
```

Open `http://127.0.0.1:8530/`. Stop the server with Ctrl+C. The listener is
loopback-only; this preview is not configured for public deployment.

## Workspaces

- Connections: reference examples, complete manual inputs, bounded CSV upload,
  session-only threshold selection, filtering, sorting and result export.
- Model evidence: the frozen binary/category benchmarks, class reports,
  confusion matrices and validation threshold tradeoffs.
- Explanations: existing global SHAP evidence and bounded local explanations
  with model-output reconstruction checks.
- Traffic logs: synthetic or uploaded access logs, request-volume charts,
  rule scores, filters, display masking and CSV export.

The interface uses the existing inference, validation and explanation helpers.
No training runs at startup. Models, saved results, notebooks and published
metrics are not written. Uploaded inputs stay in memory for their request and
in the browser tab; no history database or server-side upload files are used.
Browser reload clears the tab's input state.

Connection uploads retain the existing 500-row / 2 MiB limit. Log uploads retain
the existing 5,000-line / 2 MiB limit. Binary scores are not calibrated real-world
risk estimates. Log rule scores are separate from the connection models.
The balanced reference sample does not estimate actual traffic prevalence.

Chart JavaScript is served from the installed Plotly runtime. Lucide 1.90.0 icons
are served locally with their upstream licence. No CDN requests are required.

Preview tests:

```bash
python -m pip install -r ui_preview/requirements-test.txt
MPLBACKEND=Agg python -B -m pytest ui_preview/tests -p no:cacheprovider
```
