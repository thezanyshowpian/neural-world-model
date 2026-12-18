import gymnasium as gym, ale_py, numpy as np, sys
from PIL import Image
sys.path.insert(0,'.')
gym.register_envs(ale_py)
from src.p1.policies.riverraid import RiverRaidScripted
env=gym.make('ALE/Riverraid-v5'); o,i=env.reset(seed=0); p=RiverRaidScripted(); p.reset(0)
hist=[]
for t in range(2000):
    o,r,te,tr,i=env.step(p.act(o,i)); hist.append(o[:165].copy())
    if r>=500:
        print('bridge reward at step',t,'reward',r); idx=[t-12,t-8,t-4,t-2,t,t+3]
        Image.fromarray(np.concatenate([hist[k] if k<len(hist) else hist[-1] for k in idx[:5]],1)).save('project/scratch/p1-001/riverraid_bridge_validation.png')
        break
