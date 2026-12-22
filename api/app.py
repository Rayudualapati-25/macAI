"""Builds the web app: guard, API and the static dashboard."""
from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from api.envelope import failure
from api.guard import Guard
from api.jobs import JOBS
from api.routes import data_routes, run_routes
from api.runs import Job, RunManager, RunStore
from core.errors import NotFoundError
from security.approvals import ApprovalStore

DASHBOARD = Path(__file__).resolve().parent.parent / "dashboard"


def _describe(error: RequestValidationError) -> str:
    """Name the field and the problem, without repeating what was sent."""
    return "; ".join(f"{e['loc'][-1]}: {e['msg'].removeprefix('Value error, ')}" for e in error.errors())


def _add_error_answers(app: FastAPI) -> None:
    @app.exception_handler(NotFoundError)
    def not_found(_request: Request, error: NotFoundError) -> JSONResponse:
        return failure(404, str(error))

    @app.exception_handler(ValueError)
    def not_possible(_request: Request, error: ValueError) -> JSONResponse:
        return failure(400, str(error))

    @app.exception_handler(RequestValidationError)
    def not_valid(_request: Request, error: RequestValidationError) -> JSONResponse:
        return failure(422, _describe(error))

    @app.exception_handler(HTTPException)
    def http_problem(_request: Request, error: HTTPException) -> JSONResponse:
        return failure(error.status_code, str(error.detail))

    @app.exception_handler(Exception)
    def unexpected(_request: Request, _error: Exception) -> JSONResponse:
        return failure(500, "Something unexpected went wrong. The terminal shows the details.")


def create_app(*, token: str, jobs: Mapping[str, Job] = JOBS) -> FastAPI:
    manager = RunManager(RunStore(), jobs)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        ApprovalStore().close_requests(manager.start())
        yield
        manager.close()

    app = FastAPI(title="Personal-AI", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(Guard, token=token)
    _add_error_answers(app)
    app.include_router(run_routes(manager))
    app.include_router(data_routes)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(DASHBOARD / "index.html")

    app.mount("/static", StaticFiles(directory=DASHBOARD))
    return app
