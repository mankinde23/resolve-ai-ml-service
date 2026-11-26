import logging
import os
import re
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request

from app.model import classifier
from app.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.triage import decide_triage
from app.severity import assess_severity

from app.gemini_client import GeminiNotConfiguredError
from app.resolution import generate_resolution
from app.resolution_schemas import ResolutionResponse
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logger = logging.getLogger("resolve_ai")

MODEL_VERSION = os.getenv("MODEL_VERSION", "baseline-v1")

TRIAGE_CONFIDENCE_THRESHOLD = float(
    os.getenv("TRIAGE_CONFIDENCE_THRESHOLD", "0.75")
)

if not 0.0 <= TRIAGE_CONFIDENCE_THRESHOLD <= 1.0:
    raise ValueError(
        "TRIAGE_CONFIDENCE_THRESHOLD must be between 0 and 1."
    )

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading Resolve AI classification model")
    classifier.load()
    logger.info("Classification model loaded: %s", MODEL_VERSION)
    yield


app = FastAPI(
    title="Resolve AI ML Service",
    version="1.0.0",
    description=(
        "ML inference API for support ticket classification "
        "and intelligent triage."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_tracking_middleware(
    request: Request,
    call_next,
):
    incoming_id = request.headers.get("X-Request-ID")

    if incoming_id and REQUEST_ID_PATTERN.fullmatch(incoming_id):
        request_id = incoming_id
    else:
        request_id = str(uuid4())

    request.state.request_id = request_id

    start_time = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.exception(
            "request_failed request_id=%s method=%s path=%s duration_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_completed request_id=%s method=%s path=%s "
        "status_code=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )

    return response


@app.get("/health", response_model=HealthResponse)
def health():
    loaded = classifier.model is not None

    return {
        "status": "ok" if loaded else "not_ready",
        "model_loaded": loaded,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request: PredictionRequest,
    http_request: Request,
):
    request_id = http_request.state.request_id
    start_time = time.perf_counter()

    try:
        prediction = classifier.predict(request.text)

        severity_result = assess_severity(request.text)

        triage = decide_triage(
            prediction,
            TRIAGE_CONFIDENCE_THRESHOLD,
            severity_result,
        )

        result = {
            **triage,
            "model_version": MODEL_VERSION,
            "severity": severity_result["severity"],
            "severity_reason": severity_result["reason"],
            "needs_more_information": severity_result[
                "needs_more_information"
            ],
        }

        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "prediction_completed request_id=%s model_version=%s "
            "category=%s action=%s duration_ms=%.2f",
            request_id,
            MODEL_VERSION,
            result["predicted_category"],
            result["action"],
            duration_ms,
        )

        return result

    except RuntimeError:
        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.warning(
            "prediction_service_not_ready request_id=%s duration_ms=%.2f",
            request_id,
            duration_ms,
        )

        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )

    except Exception:
        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.exception(
            "prediction_failed request_id=%s duration_ms=%.2f",
            request_id,
            duration_ms,
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        )


@app.post("/resolve", response_model=ResolutionResponse)
async def resolve(
    request: PredictionRequest,
    http_request: Request,
):
    request_id = http_request.state.request_id

    try:
        result = await generate_resolution(
            request.text,
            request_id,
        )

        logger.info(
            "resolution_completed request_id=%s "
            "category=%s severity=%s retrieval_count=%s "
            "latency_ms=%s grounded=%s",
            request_id,
            result.predicted_category,
            result.severity,
            result.retrieval_count,
            result.latency_ms,
            result.grounded,
        )

        return result

    except GeminiNotConfiguredError:
        raise HTTPException(
            status_code=503,
            detail="Gemini integration is not configured.",
        )

    except Exception:
        logger.exception(
            "resolution_failed request_id=%s",
            request_id,
        )

        raise HTTPException(
            status_code=502,
            detail="AI resolution service failed.",
        )    
# import os
# from contextlib import asynccontextmanager

# from fastapi import FastAPI, HTTPException
# from fastapi.responses import JSONResponse

# from app.model import classifier
# from app.schemas import (
#     HealthResponse,
#     PredictionRequest,
#     PredictionResponse,
# )
# from app.triage import decide_triage

# from app.severity import assess_severity

# MODEL_VERSION = os.getenv("MODEL_VERSION", "baseline-v1")
# TRIAGE_CONFIDENCE_THRESHOLD = float(
#     os.getenv("TRIAGE_CONFIDENCE_THRESHOLD", "0.75")
# )

# if not 0.0 <= TRIAGE_CONFIDENCE_THRESHOLD <= 1.0:
#     raise ValueError(
#         "TRIAGE_CONFIDENCE_THRESHOLD must be between 0 and 1."
#     )


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     classifier.load()
#     yield


# app = FastAPI(
#     title="Resolve AI ML Service",
#     version="1.0.0",
#     description=(
#         "ML inference API for support ticket classification "
#         "and intelligent triage."
#     ),
#     lifespan=lifespan,
# )


# @app.get("/health", response_model=HealthResponse)
# def health():
#     loaded = classifier.model is not None

#     return {
#         "status": "ok" if loaded else "not_ready",
#         "model_loaded": loaded,
#         "model_version": MODEL_VERSION,
#     }


# @app.post("/predict", response_model=PredictionResponse)
# def predict(request: PredictionRequest):
#     try:
#         # prediction = classifier.predict(request.text)

#         # triage = decide_triage(
#         #     prediction=prediction,
#         #     confidence_threshold=TRIAGE_CONFIDENCE_THRESHOLD,
#         # )

#         # severity_result = assess_severity(request.text)
#         prediction = classifier.predict(request.text)
#         severity_result = assess_severity(request.text)
#         triage = decide_triage(
#          prediction,
#          TRIAGE_CONFIDENCE_THRESHOLD,
#          severity_result,
# )
#         return {
#             **triage,
#             "model_version": MODEL_VERSION,
#             "severity": severity_result["severity"],
#             "severity_reason": severity_result["reason"],
#             "needs_more_information": severity_result["needs_more_information"],
#         }

#     except RuntimeError:
#         raise HTTPException(
#             status_code=503,
#             detail="Prediction service is not ready.",
#         )

#     except Exception:
#         # Replace with structured internal logging in production.
#         return JSONResponse(
#             status_code=500,
#             content={"detail": "Prediction failed."},
#         )
