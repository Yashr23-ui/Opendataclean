import os
import json
from typing import List, Optional

from openai import OpenAI
from env.environment import OpenDataCleanEnv

# ── Environment variables (per hackathon guidelines) ──────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN     = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# OpenAI client (api_key = HF_TOKEN, per guidelines)
client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# ── Runtime constants ─────────────────────────────────────────────────────────
BENCHMARK             = "OpenDataClean"
TASKS                 = ["easy", "medium", "hard"]
MAX_STEPS             = 15
SUCCESS_SCORE_THRESHOLD = 0.5  # FIX: aligned with openenv.yaml hard threshold (lowest)

# Leaderboard submission endpoint (running HF Space server)
LEADERBOARD_URL = os.getenv(
    "LEADERBOARD_URL",
    "http://localhost:8000/leaderboard/submit",
)

VALID_ACTIONS = {
    "drop_duplicates", "drop_missing_rows", "fill_missing", "cast_type",
    "normalize_category", "standardize_date", "remove_outliers",
    "select_table", "done",
}


# ── Output format (competition spec) ─────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int, action: str, reward: float, done: bool, error: Optional[str]
) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, score: float, steps: int, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} score={score:.3f} steps={steps} rewards={rewards_str}",
        flush=True,
    )


# ── Leaderboard submission (non-blocking) ─────────────────────────────────────

def submit_to_leaderboard(
    task: str, score: float, steps: int, rewards: List[float], seed: int | None = None
) -> None:
    try:
        import requests
        payload = {
            "agent_name":  f"llm-{MODEL_NAME.split('/')[-1].lower()[:20]}",
            "model":       MODEL_NAME,
            "task":        task,
            "score":       round(score, 4),
            "steps":       steps,
            "rewards_sum": round(sum(rewards), 4),
            "seed":        seed,
        }
        requests.post(LEADERBOARD_URL, json=payload, timeout=5)
    except Exception:
        pass   # never fail inference due to leaderboard issues


# ── Baseline fallback policy (deterministic) ──────────────────────────────────

def choose_action_baseline(task: str, obs: dict, step: int) -> dict:
    """Smart deterministic fallback — runs if LLM call fails."""
    if task == "hard":
        seq = [
            {"action_type": "select_table",       "table": "customers"},
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing",        "column": "customer_id", "strategy": "mean"},
            {"action_type": "select_table",        "table": "sales"},
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing",        "column": "amount",      "strategy": "mean"},
            {"action_type": "normalize_category",  "column": "category"},
            {"action_type": "remove_outliers",     "column": "amount"},
            {"action_type": "done"},
        ]
    elif task == "medium":
        seq = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing",        "column": "age",         "strategy": "mean"},
            {"action_type": "fill_missing",        "column": "income",      "strategy": "mean"},
            {"action_type": "fill_missing",        "column": "gender",      "strategy": "mode"},
            {"action_type": "fill_missing",        "column": "region",      "strategy": "mode"},  # FIX: added region
            {"action_type": "fill_missing",        "column": "customer_id", "strategy": "mean"},
            {"action_type": "cast_type",           "column": "age",         "value": "int"},
            {"action_type": "cast_type",           "column": "income",      "value": "int"},
            {"action_type": "normalize_category",  "column": "gender"},
            {"action_type": "standardize_date",    "column": "signup_date"},
            {"action_type": "done"},
        ]
    else:  # easy
        seq = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing",  "column": "age",         "strategy": "mean"},
            {"action_type": "fill_missing",  "column": "salary",      "strategy": "mean"},
            {"action_type": "fill_missing",  "column": "employee_id", "strategy": "mean"},
            {"action_type": "fill_missing",  "column": "department",  "strategy": "mode"},
            {"action_type": "normalize_category", "column": "department"},
            {"action_type": "cast_type",     "column": "employee_id", "value": "int"},
            {"action_type": "done"},
        ]

    idx = step - 1
    return seq[idx] if idx < len(seq) else {"action_type": "done"}


# ── Action sanitisation ───────────────────────────────────────────────────────

def sanitize_action(action: dict, task: str, obs: dict, step: int) -> dict:
    if not isinstance(action, dict):
        return choose_action_baseline(task, obs, step)
    if action.get("action_type") not in VALID_ACTIONS:
        return choose_action_baseline(task, obs, step)
    if action.get("action_type") == "fill_missing":
        if "column" not in action:
            return choose_action_baseline(task, obs, step)
        action.setdefault("strategy", "mean")
    if action.get("action_type") == "cast_type":
        if "column" not in action or "value" not in action:
            return choose_action_baseline(task, obs, step)
    return action


# ── LLM prompt ────────────────────────────────────────────────────────────────

def _flatten_obs_for_prompt(obs: dict, task: str) -> tuple[dict, dict, dict, dict, dict]:
    """
    FIX: Handle both single-table obs (easy/medium) and multi-table obs (hard).
    Returns (missing_cols, type_errors, noise_info, outliers, val_counts).
    """
    if task == "hard" and any(k in obs for k in ("customers", "sales")):
        # Aggregate signals from all tables
        missing_cols = {}
        type_errors  = {}
        noise_info   = {}
        outliers     = {}
        val_counts   = {}
        for table_name, tobs in obs.items():
            if not isinstance(tobs, dict):
                continue
            for col, v in tobs.get("missing_per_column", {}).items():
                if v > 0:
                    missing_cols[f"{table_name}.{col}"] = v
            for col, v in tobs.get("dtype_mismatches", {}).items():
                if v:
                    type_errors[f"{table_name}.{col}"] = v
            for col, v in tobs.get("non_canonical_samples", {}).items():
                noise_info[f"{table_name}.{col}"] = v
            for col, v in tobs.get("outlier_counts", {}).items():
                outliers[f"{table_name}.{col}"] = v
            for col, v in tobs.get("value_counts", {}).items():
                val_counts[f"{table_name}.{col}"] = v
        return missing_cols, type_errors, noise_info, outliers, val_counts

    # Single-table case
    missing_cols = {c: v for c, v in obs.get("missing_per_column", {}).items() if v > 0}
    type_errors  = {c: v for c, v in obs.get("dtype_mismatches", {}).items() if v}
    noise_info   = obs.get("non_canonical_samples", {})
    outliers     = obs.get("outlier_counts", {})
    val_counts   = obs.get("value_counts", {})
    return missing_cols, type_errors, noise_info, outliers, val_counts


def build_llm_prompt(task: str, obs: dict, step: int, action_history: list) -> str:
    missing_cols, type_errors, noise_info, outliers, val_counts = _flatten_obs_for_prompt(obs, task)

    # For hard task, show summary of each table
    obs_summary = obs
    if task == "hard" and any(k in obs for k in ("customers", "sales")):
        obs_summary = {
            table: {
                "shape": tobs.get("shape"),
                "total_missing": tobs.get("total_missing"),
                "duplicate_rows": tobs.get("duplicate_rows"),
                "outlier_counts": tobs.get("outlier_counts"),
                "category_noise_fracs": tobs.get("category_noise_fracs"),
            }
            for table, tobs in obs.items()
            if isinstance(tobs, dict)
        }

    return f"""
You are an AI agent solving a tabular data cleaning task.

Task: {task}  |  Step: {step}/{MAX_STEPS}

=== ISSUES DETECTED ===
Columns with missing values : {json.dumps(missing_cols)}
Columns with dtype mismatches: {json.dumps(type_errors)}
Category noise (non-canonical): {json.dumps(noise_info)}
Outlier counts per column    : {json.dumps(outliers)}
Value counts (top-5 per col) : {json.dumps(val_counts)}

=== CURRENT OBSERVATION ===
{json.dumps(obs_summary, indent=2, default=str)[:2000]}

=== RECENT ACTIONS (avoid repeating) ===
{json.dumps(action_history[-5:], indent=2) if action_history else "None"}

=== YOUR TASK ===
Choose exactly ONE cleaning action. Return ONLY valid JSON, no markdown, no explanation.

Allowed actions:
{{"action_type": "drop_duplicates"}}
{{"action_type": "fill_missing", "column": "<col>", "strategy": "mean"|"mode"}}
{{"action_type": "cast_type",    "column": "<col>", "value": "int"|"float"|"str"}}
{{"action_type": "normalize_category", "column": "<col>"}}
{{"action_type": "standardize_date",   "column": "<col>"}}
{{"action_type": "remove_outliers",    "column": "<col>"}}
{{"action_type": "select_table", "table": "customers"|"sales"}}
{{"action_type": "done"}}

Rules:
- For hard task, use select_table to switch tables before operating on their columns
- Do NOT drop_duplicates if duplicate_rows == 0
- Do NOT fill_missing on a column with 0 missing
- Call done when all obvious issues are resolved
""".strip()


# ── LLM policy ────────────────────────────────────────────────────────────────

def choose_action_with_llm(
    task: str, obs: dict, step: int, action_history: list = []
) -> dict:
    prompt = build_llm_prompt(task, obs, step, action_history)
    try:
        completion = client.chat.completions.create(
            model    = MODEL_NAME,
            messages = [
                {"role": "system",
                 "content": "You are a strict JSON-only data cleaning agent."},
                {"role": "user", "content": prompt},
            ],
            temperature = 0.0,
            max_tokens  = 120,
        )
        raw    = (completion.choices[0].message.content or "").strip()
        action = json.loads(raw)
        return sanitize_action(action, task, obs, step)
    except Exception as e:
        if "402" not in str(e):
            print(f"[DEBUG] LLM failed: {e}", flush=True)
        return choose_action_baseline(task, obs, step)


# ── Single-task runner ────────────────────────────────────────────────────────

def run_task(task: str) -> None:
    env = OpenDataCleanEnv(task=task, use_generator=True)

    rewards:        List[float] = []
    steps_taken:    int         = 0
    score:          float       = 0.001
    success:        bool        = False
    action_history: List[dict]  = []
    episode_seed:   int | None  = None

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    try:
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            obs_vec, info = reset_result
            episode_seed  = info.get("seed")
        else:
            obs_vec = reset_result
            info    = {}

        from env.observations import build_observation
        raw_obs    = build_observation(env.df)
        final_info: dict = {}

        for step in range(1, MAX_STEPS + 1):
            action = choose_action_with_llm(task, raw_obs, step, action_history)
            action_history.append(action)
            action_str = str(action)

            step_result = env.step(action)

            if len(step_result) == 5:
                _, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                _, reward, done, info = step_result

            raw_obs = build_observation(env.df)

            error = info.get("error")
            rewards.append(float(reward))
            steps_taken = step
            final_info  = info

            log_step(step=step, action=action_str, reward=float(reward),
                     done=done, error=error)

            if done:
                break

        if "final_grade" in final_info:
            score   = max(0.001, min(0.999, float(
                final_info["final_grade"].get("score", 0.0)
            )))
        else:
            score = 0.001

        # Task-specific success thresholds aligned with openenv.yaml
        thresholds = {"easy": 0.7, "medium": 0.6, "hard": 0.5}
        success = score >= thresholds.get(task, SUCCESS_SCORE_THRESHOLD)

    except Exception as exc:
        log_step(step=steps_taken + 1, action="exception",
                 reward=0.0, done=True, error=str(exc))
        success, score = False, 0.001

    finally:
        log_end(success=success, score=score, steps=steps_taken, rewards=rewards)
        submit_to_leaderboard(
            task=task, score=score,
            steps=steps_taken, rewards=rewards,
            seed=episode_seed,
        )


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for task in TASKS:
        run_task(task)