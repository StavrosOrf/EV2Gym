import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible
from ev2gym.rl_agent.reward import recompense_v2g, PRIX_KWH_BATTERIE, FIN_DE_VIE
from ev2gym.rl_agent.etat import etat_v2g
from ev2gym.securite import CoucheSecurite, CoucheTransformateur

CONFIG = "ev2gym/example_config_files/V2GProfitPlusLoads.yaml"
JOURNEES = range(500, 510)

def creer_env(graine=None):
    return EV2Gym(config_file=CONFIG, seed=graine,
                  reward_function=recompense_v2g, state_function=etat_v2g)

def jouer(graine, politique, couche=None):
    env = creer_env(graine)
    if couche is not None:
        env = couche(env)
    obs, _ = env.reset(seed=graine)
    done = False
    while not done:
        obs, r, done, _, stats = env.step(politique(env.unwrapped, obs))
    diag = getattr(env, "info", {})          # vide si pas de couche
    env = env.unwrapped
    dt = env.timescale / 60
    tr = env.transformers[0]
    fixe = tr.inflexible_load + tr.solar_power           # charges + solaire (kW)
    site = fixe + env.current_power_usage                # site complet (kW)
    haut = np.maximum(0, site - tr.max_power).sum() * dt
    bas  = np.maximum(0, tr.min_power - site).sum() * dt
    haut_sans_ve = np.maximum(0, fixe - tr.max_power).sum() * dt   # vraiment inévitable
    bas_sans_ve  = np.maximum(0, tr.min_power - fixe).sum() * dt   # évitable en chargeant à midi
    return {
        "énergie (€)":    -stats["total_profits"],
        "usure (€)":      sum(PRIX_KWH_BATTERIE * ev.battery_capacity / FIN_DE_VIE
                              * (ev.calendar_loss + ev.cyclic_loss) for ev in env.EVs),
        "manquant (kWh)": sum(max(0, min(ev.desired_capacity, ev.max_energy_AFAP) - ev.current_capacity)
                              for ev in env.EVs),
        "surcharge (kWh)": stats["total_transformer_overload"] * dt,
        "revendu (kWh)":  stats["total_energy_discharged"],
        "récompense":     stats["total_reward"],
        "au-dessus (kWh)": haut,
        "en dessous (kWh)": bas,
        "au-dessus sans VE": haut_sans_ve,
        "en dessous sans VE": bas_sans_ve,
        "conflits": diag.get("conflits", 0),
        "kWh min coupés": diag.get("kWh minimum coupés", 0.0),
    }

# Les trois politiques
afap = ChargeAsFastAsPossible()
rng = np.random.default_rng(0)
model = PPO.load("results/ppo_court")
vn = VecNormalize.load("results/ppo_court_vecnormalize.pkl", DummyVecEnv([creer_env]))
model2 = PPO.load("results/ppo_sans_safety")
vn2 = VecNormalize.load("results/ppo_sans_safety_vecnormalize.pkl", DummyVecEnv([creer_env]))
vn2.training = False
vn.training = False                       # ne plus mettre à jour les moyennes pendant l'évaluation

politiques = {
    "charge au plus vite": lambda env, obs: afap.get_action(env),
    "aléatoire":           lambda env, obs: rng.uniform(-1, 1, env.number_of_ports),
    "PPO court":           lambda env, obs: model.predict(vn.normalize_obs(obs), deterministic=True)[0],
    "PPO 300k sans couche": lambda env, obs: model2.predict(vn2.normalize_obs(obs), deterministic=True)[0],
}
lignes = []
for nom, pol in politiques.items():                 # les méthodes seules
    for g in JOURNEES:
        lignes.append({"méthode": nom, "graine": g, **jouer(g, pol)})

essais = [
    ("charge au plus vite + couche transfo", "charge au plus vite", CoucheTransformateur),
    ("aléatoire + couche complète",          "aléatoire",           CoucheSecurite),
    ("PPO 300k + couche complète",           "PPO 300k sans couche", CoucheSecurite),
]
for nom, pol, couche in essais:                     # les méthodes avec couche
    for g in JOURNEES:
        lignes.append({"méthode": nom, "graine": g, **jouer(g, politiques[pol], couche=couche)})

df = pd.DataFrame(lignes)
df.to_csv("results/eval_rl.csv", index=False)
print(df.drop(columns="graine").groupby("méthode").mean().round(2).to_string())