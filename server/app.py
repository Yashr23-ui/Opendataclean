# server/app.py
from __future__ import annotations
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any, Dict


from server.environment import OpenDataCleanEnvironment
from models import DataCleanAction, DataCleanObservation, DataCleanState

# One environment instance per task (simple single-session server)
_envs: Dict[str, OpenDataCleanEnvironment] = {}

def get_env(task: str) -> OpenDataCleanEnvironment:
    if task not in _envs:
        _envs[task] = OpenDataCleanEnvironment(task=task)
    return _envs[task]


app = FastAPI(
    title="OpenDataClean",
    description="Tabular data cleaning benchmark — OpenEnv compatible",
    version="0.1.0",
)


# ── Health check (hackathon validator pings this) ────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "env": "OpenDataClean", "version": "0.1.0"}

@app.get("/health")
def health():
    return {"status": "ok"}


# ── Reset ─────────────────────────────────────────────────────────────────────
class ResetRequest(BaseModel):
    task: str = "easy"

@app.post("/reset")
def reset(req: ResetRequest):
    env = get_env(req.task)
    obs = env.reset()
    return {"observation": obs.model_dump(exclude_none=True)}


# ── Step ──────────────────────────────────────────────────────────────────────
class StepRequest(BaseModel):
    task: str = "easy"
    action: DataCleanAction

@app.post("/step")
def step(req: StepRequest):
    env = get_env(req.task)
    try:
        obs, reward, done = env.step(req.action)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "observation": obs.model_dump(exclude_none=True),
        "reward": reward,
        "done": done,
    }


# ── State ─────────────────────────────────────────────────────────────────────
class StateRequest(BaseModel):
    task: str = "easy"

@app.post("/state")
def state(req: StateRequest):
    env = get_env(req.task)
    s = env.state()
    return s.model_dump(exclude_none=True)


# ── Tasks list (for grader enumeration) ───────────────────────────────────────
@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"id": "easy",   "difficulty": "easy",   "description": "Handle missing values and duplicates"},
            {"id": "medium", "difficulty": "medium",  "description": "Fix types, normalize categories, standardize dates"},
            {"id": "hard",   "difficulty": "hard",    "description": "Clean and reconcile multi-table business data"},
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=False)