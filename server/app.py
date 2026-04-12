from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from openenv.core.env_server import create_fastapi_app
    OPENENV_AVAILABLE = True
except ImportError:
    OPENENV_AVAILABLE = False

from server.environment import OpenDataCleanEnvironment
from models import DataCleanAction, DataCleanObservation, DataCleanState

# ── Per-task environment registry ─────────────────────────────────────────────
_envs: Dict[str, OpenDataCleanEnvironment] = {}

def get_env(task: str) -> OpenDataCleanEnvironment:
    if task not in _envs:
        _envs[task] = OpenDataCleanEnvironment(task=task)
    return _envs[task]

# ── Create app ────────────────────────────────────────────────────────────────
if OPENENV_AVAILABLE:
    # Use easy task as the default OpenEnv instance
    _env_instance = OpenDataCleanEnvironment(task="easy")
    app = create_fastapi_app(_env_instance, DataCleanAction, DataCleanObservation)
else:
    app = FastAPI(
        title="OpenDataClean",
        description="Tabular data cleaning benchmark — OpenEnv compatible",
        version="0.1.0",
    )

# ── Standard endpoints ────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "env": "OpenDataClean", "version": "0.1.0"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"id": "easy",   "difficulty": "easy",   "description": "Handle missing values and duplicates"},
            {"id": "medium", "difficulty": "medium",  "description": "Fix types, normalize categories, standardize dates"},
            {"id": "hard",   "difficulty": "hard",    "description": "Clean and reconcile multi-table business data"},
        ]
    }

# ── Multi-task endpoints ───────────────────────────────────────────────────────
@app.post("/reset/{task}")
def reset_task(task: str):
    try:
        env = get_env(task)
        obs = env.reset()
        return {"observation": obs.model_dump(exclude_none=True)}
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=f"{str(e)}\n{traceback.format_exc()}")

@app.post("/step/{task}")
def step_task(task: str, action: DataCleanAction):
    try:
        env = get_env(task)
        obs = env.step(action)          # ✅ obs only, no tuple unpack
        return {
            "observation": obs.model_dump(exclude_none=True),
            "reward": obs.reward,       # ✅ from obs
            "done": obs.done,           # ✅ from obs
            "info": obs.metadata,       # ✅ includes final_grade when done
        }
    except Exception as e:
        import traceback
        raise HTTPException(status_code=400, detail=f"{str(e)}\n{traceback.format_exc()}")

@app.get("/state/{task}")
def state_task(task: str):
    try:
        env = get_env(task)
        return env.state.model_dump(exclude_none=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)