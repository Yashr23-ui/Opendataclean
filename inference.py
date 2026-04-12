import os
import json
from typing import List, Optional

from openai import OpenAI
from env.environment import OpenDataCleanEnv

# ── Environment variables (per guidelines) ────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# Initialize OpenAI client with HF_TOKEN as api_key (per guidelines)
client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

BENCHMARK = "OpenDataClean"
TASKS = ["easy", "medium", "hard"]
MAX_STEPS = 15
SUCCESS_SCORE_THRESHOLD = 0.30

# -------------------------
# LOGGING HELPERS
# -------------------------

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} rewards={rewards_str}",
        flush=True,
    )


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
    """Smart deterministic fallback policy."""

    if task == "hard":
        sequences = [
            {"action_type": "select_table", "table": "customers"},
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing", "column": "customer_id", "strategy": "mean"},
            {"action_type": "select_table", "table": "sales"},
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing", "column": "amount", "strategy": "mean"},
            {"action_type": "normalize_category", "column": "category"},
            {"action_type": "done"},
        ]
        idx = step - 1
        if idx < len(sequences):
            return sequences[idx]
        return {"action_type": "done"}

    if task == "medium":
        sequences = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing", "column": "age", "strategy": "mean"},
            {"action_type": "fill_missing", "column": "income", "strategy": "mean"},
            {"action_type": "fill_missing", "column": "gender", "strategy": "mode"},
            {"action_type": "fill_missing", "column": "customer_id", "strategy": "mean"},
            {"action_type": "cast_type", "column": "age", "value": "int"},
            {"action_type": "cast_type", "column": "income", "value": "int"},
            {"action_type": "normalize_category", "column": "gender"},
            {"action_type": "standardize_date", "column": "signup_date"},
            {"action_type": "done"},
        ]
        idx = step - 1
        if idx < len(sequences):
            return sequences[idx]
        return {"action_type": "done"}

    if task == "easy":
        sequences = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing", "column": "age", "strategy": "mean"},
            {"action_type": "fill_missing", "column": "salary", "strategy": "mean"},
            {"action_type": "fill_missing", "column": "employee_id", "strategy": "mean"},
            {"action_type": "fill_missing", "column": "department", "strategy": "mode"},
            {"action_type": "cast_type", "column": "employee_id", "value": "int"},
            {"action_type": "done"},
        ]
        idx = step - 1
        if idx < len(sequences):
            return sequences[idx]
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
    "normalize_category",
    "standardize_date",
    "remove_outliers",
    "select_table",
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

def build_llm_prompt(task: str, obs: dict, step: int, action_history: list) -> str:
    return f"""
You are an AI agent solving a tabular data cleaning task.

Task difficulty: {task}
Current step: {step} of 15

Actions already taken (DO NOT repeat these unless the column has changed):
{json.dumps(action_history[-5:], indent=2) if action_history else "None"}

Current observation:
{json.dumps(obs, indent=2, default=str)}

Your job:
Choose exactly ONE next cleaning action that improves data quality.
If missing values are all handled, move to the next issue or call done.
If you have already cast a column's type, do NOT cast it again.

Allowed actions:
1. {{"action_type": "drop_duplicates"}}
2. {{"action_type": "fill_missing", "column": "<col>", "strategy": "mean"}}
3. {{"action_type": "fill_missing", "column": "<col>", "strategy": "mode"}}
4. {{"action_type": "cast_type", "column": "<col>", "value": "int"}}
5. {{"action_type": "cast_type", "column": "<col>", "value": "float"}}
6. {{"action_type": "normalize_category", "column": "<col>"}}
7. {{"action_type": "standardize_date", "column": "<col>"}}
8. {{"action_type": "remove_outliers", "column": "<col>"}}
9. {{"action_type": "select_table", "table": "customers"}}
10. {{"action_type": "select_table", "table": "sales"}}
11. {{"action_type": "done"}}

Rules:
- Return ONLY valid JSON, no explanation, no markdown
- If observation shows duplicate_rows=0, do NOT call drop_duplicates again
- If a column has no missing values, do NOT fill it again
- Call done when data looks clean

Examples:
{{"action_type": "normalize_category", "column": "gender"}}
{{"action_type": "standardize_date", "column": "signup_date"}}
{{"action_type": "done"}}
""".strip()


# -------------------------
# LLM POLICY
# -------------------------

def choose_action_with_llm(task: str, obs: dict, step: int, action_history: list = []) -> dict:
    global client

    if client is None:
        return choose_action_baseline(task, obs, step)

    prompt = build_llm_prompt(task, obs, step, action_history)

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
        action = json.loads(raw)
        return sanitize_action(action, task, obs)

    except Exception as e:
        err_str = str(e)
        if "402" not in err_str:
            print(f"[DEBUG] LLM action selection failed: {e}", flush=True)
        return choose_action_baseline(task, obs, step)

# -------------------------
# RUN SINGLE TASK
# -------------------------

def run_task(task: str) -> None:
    env = OpenDataCleanEnv(task=task)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.001
    success = False
    action_history: List[dict] = []

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()
        final_info = {}

        for step in range(1, MAX_STEPS + 1):
            action = choose_action_with_llm(task, obs, step, action_history)
            action_history.append(action)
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
            raw_score = final_info["final_grade"].get("score", 0.0)
            score = max(0.001, min(0.999,float(raw_score)))
        else:
            score = 0.001
            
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
        score = 0.001

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

# -------------------------
# MAIN
# -------------------------

if __name__ == "__main__":
    if API_KEY:
        try:
            client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
            print("[DEBUG] OpenAI client initialized. LLM-driven action selection enabled.", flush=True)
        except Exception as e:
            print(f"[DEBUG] Failed to initialize OpenAI client: {e}. Falling back to baseline.", flush=True)
            client = None
    else:
        print("[DEBUG] No API key found. Falling back to deterministic baseline.", flush=True)
        client = None

    for task in TASKS:
        run_task(task)