import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.rl_agent.reward import recompense_v2g
from ev2gym.rl_agent.etat import etat_v2g

def creer_env():
    return EV2Gym(config_file="ev2gym/example_config_files/V2GProfitPlusLoads.yaml",
                  reward_function=recompense_v2g, state_function=etat_v2g)

env = make_vec_env(creer_env, n_envs=1, seed=0)        # ajoute aussi un Monitor (récompense par journée)
env = VecNormalize(env, norm_obs=True, norm_reward=True, gamma=0.99)

model = PPO("MlpPolicy", env, n_steps=850, batch_size=85, gamma=0.99, seed=0, verbose=1)
model.learn(total_timesteps=300_000)

os.makedirs("results", exist_ok=True)
model.save("results/ppo_sans_safety")
env.save("results/ppo_sans_safety_vecnormalize.pkl")         # indispensable pour réutiliser l'agent plus tard