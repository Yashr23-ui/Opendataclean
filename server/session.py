"""server/session.py
Multi-agent session registry.

Tournament model (Option A):
  - A session binds a task + seed.
  - Each agent that joins gets its own OpenDataCleanEnv instance seeded identically,
    so every agent plays the exact same dirty dataset.
  - Agents step independently; final scores are compared on /session/{id}/compare.
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from env.environment import OpenDataCleanEnv
from env.observations import build_observation


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class AgentState:
    env:          OpenDataCleanEnv
    steps:        int              = 0
    total_reward: float            = 0.0
    rewards:      list[float]      = field(default_factory=list)
    done:         bool             = False
    final_grade:  dict | None      = None


@dataclass
class Session:
    id:      str
    task:    str
    seed:    int
    agents:  dict[str, AgentState] = field(default_factory=dict)


# ── Registry ──────────────────────────────────────────────────────────────────

class SessionRegistry:
    """Thread-safe registry of multi-agent sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def create(self, task: str, seed: int | None = None) -> Session:
        """Create a new session.  Auto-generates a seed if none provided."""
        if seed is None:
            import random
            seed = random.randint(0, 2 ** 31 - 1)
        session_id = str(uuid.uuid4())[:8]
        session    = Session(id=session_id, task=task, seed=seed)
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def list_all(self) -> list[dict]:
        with self._lock:
            return [
                {"session_id": s.id, "task": s.task, "seed": s.seed,
                 "agents": list(s.agents.keys())}
                for s in self._sessions.values()
            ]

    # ── Agent lifecycle ───────────────────────────────────────────────────────

    def join(
        self, session_id: str, agent_name: str
    ) -> tuple[dict, AgentState]:
        """Agent joins a session and receives the initial rich observation dict."""
        session = self._require(session_id)

        env = OpenDataCleanEnv(task=session.task)
        # reset() with the session seed → identical dataset for every agent
        env.reset(seed=session.seed)

        raw_obs     = build_observation(env.df)
        agent_state = AgentState(env=env)

        with self._lock:
            session.agents[agent_name] = agent_state

        return raw_obs, agent_state

    def step(
        self,
        session_id: str,
        agent_name: str,
        action_dict: dict,
    ) -> tuple[dict, float, bool, dict]:
        """Advance one step for a specific agent.  Returns rich obs dict."""
        session = self._require(session_id)
        agent   = self._require_agent(session, agent_name)

        if agent.done:
            raise RuntimeError(f"Agent '{agent_name}' has already finished.")

        result = agent.env.step(action_dict)

        # Handle both 4-tuple (legacy) and 5-tuple (gymnasium)
        if len(result) == 5:
            _, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            _, reward, done, info = result

        raw_obs = build_observation(agent.env.df)

        agent.steps        += 1
        agent.total_reward += float(reward)
        agent.rewards.append(float(reward))
        agent.done          = done

        if "final_grade" in info:
            agent.final_grade = info["final_grade"]

        return raw_obs, float(reward), done, info

    # ── Reporting ─────────────────────────────────────────────────────────────

    def status(self, session_id: str) -> dict:
        session = self._require(session_id)
        return {
            "session_id": session.id,
            "task":       session.task,
            "seed":       session.seed,
            "agents": {
                name: {
                    "steps":        a.steps,
                    "total_reward": round(a.total_reward, 4),
                    "done":         a.done,
                    "final_grade":  a.final_grade,
                }
                for name, a in session.agents.items()
            },
        }

    def compare(self, session_id: str) -> dict:
        """Return ranked leaderboard for this session."""
        session = self._require(session_id)
        agents  = session.agents

        def _score(a: AgentState) -> float:
            if a.final_grade:
                return a.final_grade.get("score", 0.0)
            return 0.0

        ranked = sorted(agents.items(), key=lambda kv: _score(kv[1]), reverse=True)
        return {
            "session_id": session_id,
            "task":       session.task,
            "seed":       session.seed,
            "ranking": [
                {
                    "rank":         i + 1,
                    "agent":        name,
                    "score":        _score(a),
                    "steps":        a.steps,
                    "total_reward": round(a.total_reward, 4),
                    "final_grade":  a.final_grade,
                }
                for i, (name, a) in enumerate(ranked)
            ],
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _require(self, session_id: str) -> Session:
        s = self.get(session_id)
        if s is None:
            raise KeyError(f"Session '{session_id}' not found.")
        return s

    @staticmethod
    def _require_agent(session: Session, agent_name: str) -> AgentState:
        a = session.agents.get(agent_name)
        if a is None:
            raise KeyError(
                f"Agent '{agent_name}' has not joined session '{session.id}'. "
                "Call /session/{id}/join first."
            )
        return a


# Global singleton
registry = SessionRegistry()
