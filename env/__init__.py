# env/__init__.py
"""
Register OpenDataClean-v1 with Gymnasium when the package is imported,
so `gymnasium.make("OpenDataClean-v1")` just works.
"""
try:
    import gymnasium as gym
    gym.register(
        id="OpenDataClean-v1",
        entry_point="env.environment:OpenDataCleanEnv",
        kwargs={"task": "easy"},
        max_episode_steps=15,
    )
except Exception:
    pass   # gymnasium not installed — skip registration silently
