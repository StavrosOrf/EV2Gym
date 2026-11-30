"""PPO v4 avec couche : poids B (manquant 20 €/kWh, sous la limite basse 0,2 €/kWh), learning_rate 3e-4.

Usage : python train_ppo_v4.py
Sortie : results/ppo_safe_v4.zip et results/ppo_safe_v4_vecnormalize.pkl
"""
import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.rl_agent.reward import recompense_v4
from ev2gym.rl_agent.etat import etat_v2g
from ev2gym.securite import CoucheSecurite


CONFIG = "ev2gym/example_config_files/config_rl.yaml"


def creer_env():
    env = EV2Gym(config_file=CONFIG,
                 reward_function=recompense_v4, state_function=etat_v2g)
    env = CoucheSecurite(env)
    return env


env = make_vec_env(creer_env, n_envs=1, seed=0)
env = VecNormalize(env, norm_obs=True, norm_reward=True, gamma=0.99)

model = PPO("MlpPolicy", env, n_steps=850, gamma=0.99, seed=0, verbose=1,
            batch_size=425, n_epochs=10, learning_rate=3e-4, target_kl=0.02)
model.learn(total_timesteps=600_000)

os.makedirs("results", exist_ok=True)
model.save("results/ppo_safe_v4")
env.save("results/ppo_safe_v4_vecnormalize.pkl")
