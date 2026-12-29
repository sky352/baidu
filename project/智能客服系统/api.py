#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FastAPI service for the paper assistant skeleton."""

from contextlib import asynccontextmanager
import os
import sys
from typing import Optional

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from service import SmartCSService

_service = SmartCSService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    result = await _service.initialize(user_id="research_user")
    print(f"Paper Assistant API ready: indexed={result.get('papers_indexed', 0)}")
    yield
    _service.shutdown()


app = FastAPI(
    title="Paper Assistant API",
    description="Multi-agent paper retrieval and reading assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    user_id: Optional[str] = None


class InitRequest(BaseModel):
    user_id: str = "research_user"


@app.post("/api/init")
async def init_system(req: InitRequest):
    global _service
    _service = SmartCSService()
    return await _service.initialize(user_id=req.user_id)


@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    if not _service.initialized:
        return JSONResponse({"error": "系统未初始化"}, status_code=503)

    async def event_generator():
        async for chunk in _service.chat_stream(req.message):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat/sync")
async def chat_sync(req: ChatRequest):
    if not _service.initialized:
        return JSONResponse({"error": "系统未初始化"}, status_code=503)
    return await _service.chat(req.message)


@app.get("/api/health")
async def health_check():
    if not _service.initialized:
        return JSONResponse({"status": "not_initialized"}, status_code=503)
    return await _service.health_check()


@app.get("/api/papers")
async def list_papers(limit: int = Query(default=10, ge=1, le=50)):
    return {"papers": _service.get_papers(limit=limit)}


@app.get("/api/papers/search")
async def search_papers(query: str = Query(default=""), limit: int = Query(default=8, ge=1, le=20)):
    return {"query": query, "papers": _service.search_papers(query, limit=limit)}


@app.get("/api/library")
async def get_library(limit: int = Query(default=20, ge=1, le=50)):
    return {"library": _service.get_library(limit=limit)}


@app.get("/api/tasks")
async def get_tasks(limit: int = Query(default=20, ge=1, le=50)):
    return {"tasks": _service.get_download_tasks(limit=limit)}


@app.get("/api/notes")
async def get_notes(limit: int = Query(default=20, ge=1, le=50)):
    return {"notes": _service.get_notes(limit=limit)}


@app.get("/api/profile")
async def get_profile():
    return _service.get_profile()


@app.get("/api/history")
async def get_history(limit: int = Query(default=10, ge=1, le=100)):
    return {"history": _service.get_history(limit=limit)}


@app.get("/api/status")
async def get_status():
    return _service.get_system_status()


@app.get("/api/traces")
async def get_traces(limit: int = Query(default=5, ge=1, le=20)):
    return {"traces": _service.get_traces(limit=limit)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
