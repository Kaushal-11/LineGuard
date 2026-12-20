"""
    uvicorn lineguard.api.main:app --reload
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from lineguard import __version__
from lineguard.api.schemas import AskRequest, AskResponse, InspectResponse

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="LineGuard", version=__version__)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/version")
def version() -> dict:
    return {"version": __version__, "models": {}}


@app.post("/inspect", response_model=InspectResponse)
async def inspect(
    image: Annotated[UploadFile, File()],
    mode: Annotated[Literal["detect", "anomaly", "both"], Query()] = "detect",
) -> InspectResponse:
    data = await image.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large")
    raise HTTPException(501, "Not implemented yet")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    raise HTTPException(501, "Not implemented yet")
