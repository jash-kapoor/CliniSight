import asyncio
import hmac
from contextlib import asynccontextmanager

import modules.settings as settings
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from logger import logger
from middlewares.exception_handlers import catch_exception_middleware
from modules.lab_indexer import cleanup_expired_reports
from modules.settings import ALLOWED_ORIGINS, HOST, PORT
from routes.ask_question import router as ask_router
from routes.upload_report import router as upload_report_router


async def _hourly_cleanup_loop() -> None:
    """Run expired report cleanup once per hour in the background."""
    while True:
        await asyncio.sleep(3600)
        try:
            cleanup_expired_reports()
        except Exception as exc:
            logger.warning("Background report cleanup failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        cleanup_expired_reports()
    except Exception as exc:
        logger.warning("Startup report cleanup failed: %s", exc)
    cleanup_task = asyncio.create_task(_hourly_cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="CliniSight API",
    description="API for CliniSight Lab Report Explainer",
    lifespan=lifespan,
)

# Middleware exception handlers
app.middleware("http")(catch_exception_middleware)


@app.middleware("http")
async def verify_shared_api_key(request: Request, call_next):
    """Require X-API-Key matching API_SHARED_SECRET on all routes except /health."""
    if request.url.path != "/health" and request.method != "OPTIONS":
        secret = settings.API_SHARED_SECRET
        if secret:
            provided = request.headers.get("X-API-Key", "")
            if not provided or not hmac.compare_digest(provided, secret):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing API key"},
                )
    return await call_next(request)


# CORS Setup (registered last so it runs first and handles OPTIONS / 401 CORS headers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
# 1. Asking query
app.include_router(ask_router)
# 2. Lab report upload, verification & parsing
app.include_router(upload_report_router)


@app.get("/health")
async def health_check():
    """Lightweight health check endpoint for Render/load balancers."""
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("main:app", host=HOST, port=PORT)
