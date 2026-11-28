# Dashboard Release Assets

`reference_v1/` is the explicit deployment bundle for the NSL-KDD v3 preview.
It is not the original notebook model directory and does not replace research
studies. Model files are trusted repository-owned artifacts; never substitute
uploaded or third-party pickle/joblib files without an appropriate security review.

The manifest records input, study, explanation, model/data hashes, class order,
decision threshold, and runtime dependencies. A clean deployment verifies those
assets before loading models. Examples are category-balanced demonstration rows,
not a performance sample. See [the dashboard notes and dataset attribution](../docs/dashboard.md).

`legacy_v1/` contains byte-for-byte copies of the original notebook models and
ten demonstration rows, plus checksums and original reference predictions. It is
used only by `app/legacy/app.py`. Neither edition's release assets overwrite the
other edition, the original `Models/` directory, or saved research studies.
