import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from logger import logger
from middlewares.exception_handlers import catch_exception_middleware
from modules.lab_indexer import cleanup_expired_reports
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

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware exception handlers
app.middleware("http")(catch_exception_middleware)

# Routers
# 1. Asking query
app.include_router(ask_router)
# 2. Lab report upload, verification & parsing
app.include_router(upload_report_router)
