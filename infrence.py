import os
import json
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from env.environment import OpenDataCleanEnv

# -------------------------
# LOAD ENV VARIABLES
# -------------------------
load_dotenv()

API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

BENCHMARK = "OpenDataClean"
TASKS = ["easy", "medium", "hard"]
MAX_STEPS = 5
SUCCESS_SCORE_THRESHOLD = 0.30

client = None

# -------------------------
# LOGGING HELPERS
# -------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# -------------------------
# BASELINE FALLBACK POLICY
# -------------------------

def choose_action_baseline(task: str, obs: dict, step: int) -> dict:
    """
    Deterministic fallback if LLM output fails.
    """

    if task == "hard":
        if step == 1:
            return {"action_type": "drop_duplicates"}
        return {"action_type": "done"}

    duplicate_rows = obs.get("duplicate_rows", 0)
    missing = obs.get("missing_per_column", {})

    if duplicate_rows > 0 and step == 1:
        return {"action_type": "drop_duplicates"}

    if task == "easy":
        if missing.get("age", 0) > 0:
            return {"action_type": "fill_missing", "column": "age", "strategy": "mean"}
        if missing.get("salary", 0) > 0:
            return {"action_type": "fill_missing", "column": "salary", "strategy": "mean"}
        return {"action_type": "done"}

    if task == "medium":
        if missing.get("income", 0) > 0:
            return {"action_type": "fill_missing", "column": "income", "strategy": "mean"}
        if missing.get("age", 0) > 0:
            return {"action_type": "fill_missing", "column": "age", "strategy": "mean"}
        return {"action_type": "done"}

    return {"action_type": "done"}


# -------------------------
# ACTION VALIDATION
# -------------------------

VALID_ACTIONS = {
    "drop_duplicates",
    "drop_missing_rows",
    "fill_missing",
    "cast_type",
    "done"
}

def sanitize_action(action: dict, task: str, obs: dict) -> dict:
    """
    Ensures the action is valid for the environment.
    Falls back if malformed.
    """
    if not isinstance(action, dict):
        return choose_action_baseline(task, obs, 1)

    action_type = action.get("action_type")

    if action_type not in VALID_ACTIONS:
        return choose_action_baseline(task, obs, 1)

    # normalize fill_missing
    if action_type == "fill_missing":
        if "column" not in action:
            return choose_action_baseline(task, obs, 1)
        if "strategy" not in action:
            action["strategy"] = "mean"

    # normalize cast_type
    if action_type == "cast_type":
        if "column" not in action or "value" not in action:
            return choose_action_baseline(task, obs, 1)

    return action


# -------------------------
# PROMPT FOR LLM
# -------------------------

def build_llm_prompt(task: str, obs: dict, step: int) -> str:
    return f"""
You are an AI agent solving a tabular data cleaning task.

Task difficulty: {task}
Current step: {step}

Current observation:
{json.dumps(obs, indent=2, default=str)}

Your job:
Choose exactly ONE next cleaning action that improves data quality.

Allowed actions:
1. {{"action_type": "drop_duplicates"}}
2. {{"action_type": "drop_missing_rows"}}
3. {{"action_type": "fill_missing", "column": "<column_name>", "strategy": "mean"}}
4. {{"action_type": "fill_missing", "column": "<column_name>", "strategy": "mode"}}
5. {{"action_type": "cast_type", "column": "<column_name>", "value": "int"}}
6. {{"action_type": "cast_type", "column": "<column_name>", "value": "float"}}
7. {{"action_type": "cast_type", "column": "<column_name>", "value": "str"}}
8. {{"action_type": "done"}}

Rules:
- Return ONLY valid JSON
- Do NOT explain anything
- Do NOT include markdown
- Do NOT include code fences
- Only return one action object

Examples:
{{"action_type": "drop_duplicates"}}
{{"action_type": "fill_missing", "column": "age", "strategy": "mean"}}
{{"action_type": "done"}}
""".strip()


# -------------------------
# LLM POLICY
# -------------------------

def choose_action_with_llm(task: str, obs: dict, step: int) -> dict:
    """
    Uses OpenAI client to choose next action.
    Falls back to baseline if API key missing or output malformed.
    """
    global client

    if client is None:
        return choose_action_baseline(task, obs, step)

    prompt = build_llm_prompt(task, obs, step)

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict JSON-only data cleaning agent."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.0,
            max_tokens=120
        )

        raw = (completion.choices[0].message.content or "").strip()

        # try parse JSON
        action = json.loads(raw)

        return sanitize_action(action, task, obs)

    except Exception as e:
        print(f"[DEBUG] LLM action selection failed: {e}", flush=True)
        return choose_action_baseline(task, obs, step)


# -------------------------
# RUN SINGLE TASK
# -------------------------

def run_task(task: str) -> None:
    env = OpenDataCleanEnv(task=task)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()
        final_info = {}

        for step in range(1, MAX_STEPS + 1):
            action = choose_action_with_llm(task, obs, step)
            action_str = str(action)

            obs, reward, done, info = env.step(action)

            error = info.get("error")
            rewards.append(float(reward))
            steps_taken = step
            final_info = info

            log_step(
                step=step,
                action=action_str,
                reward=float(reward),
                done=bool(done),
                error=error
            )

            if done:
                break

        if "final_grade" in final_info:
            score = float(final_info["final_grade"]["score"])
        else:
            score = 0.0

        score = max(0.0, min(1.0, score))
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        log_step(
            step=steps_taken + 1,
            action="exception",
            reward=0.0,
            done=True,
            error=str(exc)
        )
        success = False
        score = 0.0

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":
    if API_KEY:
        client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
        print("[DEBUG] OpenAI client initialized. LLM-driven action selection enabled.", flush=True)
    else:
        print("[DEBUG] No API key found. Falling back to deterministic baseline.", flush=True)

    for task in TASKS:
        run_task(task)