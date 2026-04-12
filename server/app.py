from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from openenv.core.env_server import create_fastapi_app
    _test = create_fastapi_app  # noqa: just check importability
    OPENENV_AVAILABLE = True
except Exception:
    OPENENV_AVAILABLE = False

from server.environment import OpenDataCleanEnvironment
from server.leaderboard  import submit as lb_submit, get_top, get_by_agent, summary as lb_summary
from server.session      import registry as session_registry
from models import (
    DataCleanAction, DataCleanObservation, DataCleanState,
    LeaderboardSubmission,
    SessionCreateRequest, SessionJoinRequest, SessionStepRequest,
)

# ── Per-request environment registry ─────────────────────────────────────────
# FIX: Use per-request env instances keyed by a request token / task.
# For simple single-user compatibility we keep one env per task but
# document the limitation. For production, use session endpoints instead.
_envs: Dict[str, OpenDataCleanEnvironment] = {}


def get_env(task: str) -> OpenDataCleanEnvironment:
    """
    Returns a per-task environment instance.
    NOTE: For multi-user/concurrent use, use /session/* endpoints instead,
    which give each agent a fully isolated env instance.
    """
    if task not in _envs:
        _envs[task] = OpenDataCleanEnvironment(task=task)
    return _envs[task]


# ── App factory ───────────────────────────────────────────────────────────────
if OPENENV_AVAILABLE:
    app = create_fastapi_app(OpenDataCleanEnvironment, DataCleanAction, DataCleanObservation)
else:
    app = FastAPI(
        title       = "OpenDataClean",
        description = "Tabular data cleaning RL benchmark — OpenEnv & Gymnasium compatible",
        version     = "2.0.0",
    )


# ── Health / meta ─────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "env": "OpenDataClean", "version": "2.0.0"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"id": "easy",   "difficulty": "easy",
             "description": "Handle missing values and duplicates (procedurally generated)"},
            {"id": "medium", "difficulty": "medium",
             "description": "Fix types, normalize categories, standardize dates"},
            {"id": "hard",   "difficulty": "hard",
             "description": "Clean and reconcile multi-table dataset"},
        ]
    }


# ── Core episode endpoints ────────────────────────────────────────────────────

@app.post("/reset/{task}")
def reset_task(task: str):
    """
    Reset the environment for a task and return the initial observation.
    For isolated multi-agent episodes, use /session/create + /session/{id}/join instead.
    """
    if task not in ("easy", "medium", "hard"):
        raise HTTPException(status_code=404, detail=f"Unknown task: {task}")
    try:
        env = get_env(task)
        obs = env.reset()
        return {"observation": obs.model_dump(exclude_none=True)}
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500,
                            detail=f"{e}\n{traceback.format_exc()}")


@app.post("/step/{task}")
def step_task(task: str, action: DataCleanAction):
    """
    Submit one action for the current episode of a task.
    For isolated multi-agent episodes, use /session/{id}/step/{agent} instead.
    """
    if task not in ("easy", "medium", "hard"):
        raise HTTPException(status_code=404, detail=f"Unknown task: {task}")
    try:
        env = get_env(task)
        obs = env.step(action)
        return {
            "observation": obs.model_dump(exclude_none=True),
            "reward":      obs.reward,
            "done":        obs.done,
            "info":        obs.metadata,
        }
    except Exception as e:
        import traceback
        raise HTTPException(status_code=400,
                            detail=f"{e}\n{traceback.format_exc()}")


@app.get("/state/{task}")
def state_task(task: str):
    if task not in ("easy", "medium", "hard"):
        raise HTTPException(status_code=404, detail=f"Unknown task: {task}")
    try:
        env = get_env(task)
        return env.state.model_dump(exclude_none=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Leaderboard endpoints ─────────────────────────────────────────────────────

@app.get("/leaderboard")
def leaderboard_summary():
    """Top-3 entries per task."""
    return lb_summary()


@app.get("/leaderboard/{task}")
def leaderboard_task(task: str, n: int = 10):
    """Top-N entries for a specific task."""
    return {"task": task, "entries": get_top(task=task, n=n)}


@app.post("/leaderboard/submit")
def leaderboard_submit(entry: LeaderboardSubmission):
    """Submit a completed episode score."""
    saved = lb_submit(entry.model_dump())
    return {"status": "ok", "entry": saved}


@app.get("/leaderboard/agent/{agent_name}")
def leaderboard_agent(agent_name: str):
    """All entries for a specific agent."""
    return {"agent": agent_name, "entries": get_by_agent(agent_name)}


# ── Multi-agent session endpoints ─────────────────────────────────────────────

@app.post("/session/create")
def session_create(req: SessionCreateRequest):
    """
    Create a new multi-agent session with a fixed seed.
    All agents joining this session play the exact same dirty dataset.
    """
    try:
        session = session_registry.create(task=req.task, seed=req.seed)
        return {"session_id": session.id, "task": session.task, "seed": session.seed}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/session/list")
def session_list():
    """List all active sessions."""
    return {"sessions": session_registry.list_all()}


@app.post("/session/{session_id}/join")
def session_join(session_id: str, req: SessionJoinRequest):
    """
    Join a session as a named agent.
    Returns the initial rich observation for this agent's isolated episode instance.
    """
    try:
        raw_obs, _ = session_registry.join(session_id, req.agent_name)
        return {"agent": req.agent_name, "observation": raw_obs}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/session/{session_id}/step/{agent_name}")
def session_step(session_id: str, agent_name: str, req: SessionStepRequest):
    """Advance one step for a specific agent in a session."""
    try:
        action_dict = req.action.model_dump(exclude_none=True)
        raw_obs, reward, done, info = session_registry.step(
            session_id, agent_name, action_dict
        )
        return {
            "observation": raw_obs,
            "reward":      round(reward, 4),
            "done":        done,
            "info":        info,
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500,
                            detail=f"{e}\n{traceback.format_exc()}")


@app.get("/session/{session_id}/status")
def session_status(session_id: str):
    """Current scores / progress for all agents in a session."""
    try:
        return session_registry.status(session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/session/{session_id}/compare")
def session_compare(session_id: str):
    """Final ranked comparison of all agents in a session."""
    try:
        return session_registry.compare(session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)