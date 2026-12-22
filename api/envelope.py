"""The one shape every API answer has."""
from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse


def success(data: Any, **metadata: Any) -> dict[str, Any]:
    return {"success": True, "data": data, "error": None, "metadata": metadata}


def failure(status: int, message: str) -> JSONResponse:
    return JSONResponse({"success": False, "data": None, "error": message, "metadata": {}}, status_code=status)
