from env.environment import OpenDataCleanEnv
from env.grader import grade

for task in ["easy", "medium", "hard"]:
    print(f"\n===== TASK: {task.upper()} =====")

    env = OpenDataCleanEnv(task=task)
    obs = env.reset()

    print("Initial Observation:")
    print(obs)

    # ---- sample action sequence ----
    if task in ["easy", "medium"]:
        actions = [
            {"action_type": "drop_duplicates"},
            {"action_type": "fill_missing", "column": "age", "strategy": "mean"},
            {"action_type": "done"}
        ]
    else:
        actions = [
            {"action_type": "drop_duplicates"},
            {"action_type": "done"}
        ]

    for i, action in enumerate(actions, start=1):
        print(f"\n--- Step {i}: {action} ---")
        obs, reward, done, info = env.step(action)

        print("Reward:", reward)
        print("Done:", done)
        print("Info:", info)

        if done:
            break

    # ---- run grader ----
    result = grade(env.df, env.metadata)

    print("\n===== GRADER RESULT =====")
    print(result)