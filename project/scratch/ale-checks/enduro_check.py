import gymnasium as gym, ale_py, numpy as np
gym.register_envs(ale_py)
env = gym.make("ALE/Enduro-v5")
print("max_episode_steps:", env.spec.max_episode_steps, "info keys sample:", list(env.reset(seed=100)[1].keys()))
for e in range(3):
    env.reset(seed=100+e); n=0; info={}
    while True:
        _, r, t, tr, info = env.step(env.action_space.sample()); n+=1
        if t or tr: break
    print("ep", e, "steps", n, "term", t, "trunc", tr, "info", info, "ale_frame", env.unwrapped.ale.getEpisodeFrameNumber())
