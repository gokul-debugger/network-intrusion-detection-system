"""Loopback-only preview using the unchanged reference inference services."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from src.dashboard_bundle import load_bundle
from src.dashboard_inputs import BINARY_FIELDS, MAX_UPLOAD_BYTES, demo_log, mask_ip, parse_connection_csv, parse_log_upload, safe_csv, validate_connections
from src.explainability import explain_pipeline
from src.web_traffic import requests_per_minute, summarize_traffic

STATIC = Path(__file__).resolve().parent / "static"


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError("Unsupported response value")


class Json(JSONResponse):
    def render(self, content):
        return json.dumps(content, ensure_ascii=True, allow_nan=False, default=scalar, separators=(",", ":")).encode()


async def bounded_body(request):
    content = bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Inputs are limited to 2 MiB.")
    if not content:
        raise ValueError("The request contains no data.")
    return bytes(content)


async def json_body(request):
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
        raise HTTPException(415, "Expected application/json.")
    def reject_constant(value):
        raise ValueError("Non-finite JSON values are not accepted.")
    try:
        value = json.loads(await bounded_body(request), parse_constant=reject_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Malformed JSON input.") from error
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def threshold_value(value, release):
    if value is None:
        return release.manifest["binary_threshold"]
    if isinstance(value, bool):
        raise ValueError("Threshold must be a finite number between zero and one.")
    try:
        number = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError("Threshold must be a finite number between zero and one.") from error
    if not np.isfinite(number) or not 0 <= number <= 1:
        raise ValueError("Threshold must be a finite number between zero and one.")
    return number


def scored(release, frame, threshold, reference=False):
    frame = validate_connections(frame)
    prediction, unknown = release.predict(frame, threshold)
    rows = []
    for position, record in enumerate(prediction.to_dict(orient="records")):
        record["features"] = frame.iloc[position].to_dict()
        record["id"] = position
        if reference:
            example = release.examples.iloc[position]
            record["source_row"] = int(example.source_row)
            record["reference_label"] = example.attack_category
        else:
            record["source_row"], record["reference_label"] = None, None
        rows.append(record)
    if reference:
        order = release.examples.assign(_order=release.examples.groupby("attack_category", sort=False).cumcount()).sort_values("_order", kind="stable").index
        rows = [rows[int(index)] for index in order]
    return {"rows": rows, "unknown_categories": unknown, "threshold": threshold, "source": "reference" if reference else "input"}


@asynccontextmanager
async def lifespan(app):
    app.state.bundle = await run_in_threadpool(load_bundle)
    app.state.compute = asyncio.Semaphore(2)
    yield


async def compute(request, function, *args):
    async with request.app.state.compute:
        return await run_in_threadpool(function, *args)


async def bootstrap(request):
    release = request.app.state.bundle
    encoder = release.models["binary"].named_steps["preprocessor"].named_transformers_["categorical"]
    categories = {name: list(values) for name, values in zip(CATEGORICAL_FEATURES, encoder.categories_)}
    return Json({"dataset": "NSL-KDD", "model": "LightGBM", "threshold": release.manifest["binary_threshold"],
                 "features": FEATURE_COLUMNS, "numeric": NUMERIC_FEATURES, "categories": categories,
                 "binary_fields": sorted(BINARY_FIELDS), "background_rows": len(release.background),
                 "study_sha256": release.manifest["study_manifest_sha256"],
                 "limits": {"connections": 500, "log_lines": 5000, "bytes": MAX_UPLOAD_BYTES}})


async def reference(request):
    release = request.app.state.bundle
    threshold = threshold_value(request.query_params.get("threshold"), release)
    return Json(await compute(request, scored, release, release.examples[FEATURE_COLUMNS], threshold, True))


async def predict(request):
    release = request.app.state.bundle
    data = await json_body(request)
    if set(data) - {"features", "threshold"} or not isinstance(data.get("features"), list):
        raise ValueError("Supply a features array and an optional threshold.")
    return Json(await compute(request, scored, release, pd.DataFrame(data["features"]), threshold_value(data.get("threshold"), release)))


async def upload_connections(request):
    release = request.app.state.bundle
    frame = parse_connection_csv(await bounded_body(request))
    return Json(await compute(request, scored, release, frame, threshold_value(request.query_params.get("threshold"), release)))


async def template(request):
    frame = request.app.state.bundle.examples.groupby("attack_category", sort=False).head(1)[FEATURE_COLUMNS]
    return Response(safe_csv(frame), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="connection-template.csv"'})


async def evidence(request):
    release = request.app.state.bundle
    key = request.query_params.get("benchmark", "historical_test")
    if key not in ("historical_test", "harder_test"):
        raise ValueError("Unknown benchmark.")
    return Json({"benchmark": key, "rows": release.audit[key]["rows"], "metrics": release.metrics[key],
                 "threshold": release.manifest["binary_threshold"], "curve": release.curve.to_dict(orient="records")})


async def importance(request):
    task = request.query_params.get("task", "binary")
    if task not in ("binary", "multiclass"):
        raise ValueError("Unknown explanation task.")
    release = request.app.state.bundle
    frame = pd.read_csv(release.path / f"{task}_global_importance.csv")
    return Json({"task": task, "rows": frame.to_dict(orient="records"), "sample_rows": 32, "background_rows": len(release.background)})


def local_explanation(release, frame, task, label):
    with release.lock:
        result = explain_pipeline(release.models[task], release.background, frame, task, workers=2)
    labels = [str(value) for value in result["output_labels"]]
    if label not in labels:
        raise ValueError("The requested class is not available for this task.")
    axis = labels.index(label)
    values = result["grouped_values"][0, :, axis]
    return {"task": task, "label": label, "units": result["units"], "base": float(result["base_values"][0, axis]),
            "output": float(result["model_outputs"][0, axis]), "error": result["max_reconstruction_error"],
            "features": [{"feature": name, "value": frame.iloc[0][name], "contribution": float(value)} for name, value in zip(FEATURE_COLUMNS, values)]}


async def explain(request):
    data = await json_body(request)
    if set(data) - {"features", "task", "label"} or not isinstance(data.get("features"), dict):
        raise ValueError("Supply exactly one connection's features.")
    task = data.get("task", "binary")
    if task not in ("binary", "multiclass"):
        raise ValueError("Unknown explanation task.")
    label = str(data.get("label", "1" if task == "binary" else "normal"))
    if label not in (["1"] if task == "binary" else ["normal", "dos", "probe", "r2l", "u2r"]):
        raise ValueError("Unknown explanation class.")
    frame = validate_connections(pd.DataFrame([data["features"]]))
    result = await compute(request, local_explanation, request.app.state.bundle, frame, task, label)
    return Json(result)


def log_result(content, masked):
    frame, audit = parse_log_upload(content)
    summary = summarize_traffic(frame)
    rpm = requests_per_minute(frame)
    if masked:
        frame["ip"] = frame.ip.map(mask_ip)
    columns = ["timestamp", "ip", "method", "path", "status", "risk_score", "risk_level", "user_agent"]
    return {"summary": summary, "audit": audit, "masked": masked, "rows": frame[columns].to_dict(orient="records"),
            "volume": rpm.to_dict(orient="records"), "statuses": frame.status.value_counts().sort_index().to_dict()}


async def logs(request):
    masked = request.query_params.get("masked", "true")
    if masked not in ("true", "false"):
        raise ValueError("The masked setting must be true or false.")
    if request.method == "POST":
        content = await bounded_body(request)
    else:
        try:
            seed = int(request.query_params.get("seed", "42"))
        except ValueError as error:
            raise ValueError("Invalid demonstration seed.") from error
        if not 0 <= seed < 2**32:
            raise ValueError("Invalid demonstration seed.")
        content = demo_log(seed)
    result = await compute(request, log_result, content, masked == "true")
    result["source"] = "upload" if request.method == "POST" else "synthetic"
    return Json(result)


@lru_cache(maxsize=1)
def plotly_source():
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


async def chart_library(request):
    return Response(plotly_source(), media_type="text/javascript", headers={"Cache-Control": "public, max-age=3600"})


async def home(request):
    return FileResponse(STATIC / "index.html")


async def input_error(request, error):
    return Json({"error": str(error)}, status_code=422)


async def http_error(request, error):
    return Json({"error": error.detail}, status_code=error.status_code)


async def unexpected_error(request, error):
    return Json({"error": "The operation could not be completed. Check the local server output."}, status_code=500)


class LocalBoundary:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        host = headers.get(b"host", b"").decode("latin1")
        origin = headers.get(b"origin")
        if scope["method"] == "POST" and (headers.get(b"sec-fetch-site") == b"cross-site" or (origin and origin.decode("latin1") != f"http://{host}")):
            return await Json({"error": "Cross-origin requests are not accepted."}, status_code=403)(scope, receive, send)

        async def secure_send(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).extend([
                    (b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"), (b"cross-origin-resource-policy", b"same-origin"),
                    (b"content-security-policy", b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")])
            await send(message)
        await self.app(scope, receive, secure_send)


def create_app():
    return Starlette(debug=False, lifespan=lifespan, routes=[
        Route("/", home), Route("/health", lambda request: Json({"status": "ok", "mode": "local-preview"})),
        Route("/api/bootstrap", bootstrap), Route("/api/reference", reference),
        Route("/api/predict", predict, methods=["POST"]), Route("/api/connections", upload_connections, methods=["POST"]),
        Route("/api/template.csv", template), Route("/api/evidence", evidence), Route("/api/importance", importance),
        Route("/api/explain", explain, methods=["POST"]), Route("/api/logs", logs, methods=["GET", "POST"]),
        Route("/assets/plotly.js", chart_library), Mount("/assets", StaticFiles(directory=STATIC)),
    ], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]), Middleware(LocalBoundary)],
        exception_handlers={ValueError: input_error, HTTPException: http_error, Exception: unexpected_error})


app = create_app()

if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8530)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
