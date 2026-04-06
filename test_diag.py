import sys
import traceback
from env.environment import OpenDataCleanEnv

for task in ['easy', 'medium', 'hard']:
    print(f'=== TASK: {task.upper()} ===', flush=True)
    try:
        env = OpenDataCleanEnv(task=task)
        obs = env.reset()
        if isinstance(obs, dict) and 'shape' in obs:
            print(f'  reset OK, shape={obs["shape"]}', flush=True)
        elif isinstance(obs, dict):
            for k, v in obs.items():
                print(f'  table={k}, shape={v["shape"]}', flush=True)
        
        action = {'action_type': 'drop_duplicates'}
        obs2, reward, done, info = env.step(action)
        print(f'  step OK, reward={reward:.4f}, done={done}, info={info}', flush=True)
    except Exception as e:
        print(f'  ERROR: {e}', flush=True)
        traceback.print_exc()
    print()
