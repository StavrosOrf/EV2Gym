"""Évaluation des contrôleurs de recharge sur des journées identiques.

Usage : python eval_rl.py
Sorties : results/eval_rl.csv (une ligne par scénario, méthode et journée)
          results/eval_rl.md  (tableaux récapitulatifs)
"""
import os

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ev2gym.models.ev2gym_env import EV2Gym
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible
from ev2gym.rl_agent.reward import recompense_v2g, PRIX_KWH_BATTERIE, FIN_DE_VIE
from ev2gym.rl_agent.etat import etat_v2g
from ev2gym.securite import CoucheSecurite, CoucheTransformateur

JOURNEES = range(1000, 1100)
REFERENCE = "Charge au plus vite + couche transfo"

sans_v2g = lambda env: CoucheSecurite(env, v2g=False)

# scénario -> (fichier de configuration, [(méthode, agent, couche de sécurité)])
SCENARIOS = {
    "projet (revente x1,0)": ("ev2gym/example_config_files/V2GProfitPlusLoads.yaml", [
        ("Charge au plus vite",                  None,               None),
        (REFERENCE,                              None,               CoucheTransformateur),
        ("Aléatoire + couche",                   "aleatoire",        CoucheSecurite),
        ("PPO entraîné sans couche",             "ppo_sans_safety",  None),
        ("PPO entraîné sans couche, + couche",   "ppo_sans_safety",  CoucheSecurite),
        ("PPO v1 avec couche (ppo_safe)",        "ppo_safe",         CoucheSecurite),
        ("PPO v2 avec couche (ppo_safe_v2)",     "ppo_safe_v2",      CoucheSecurite),
        ("PPO v3 avec couche, usure dense",      "ppo_safe_v3",      CoucheSecurite),
        ("PPO v4 avec couche, poids B",          "ppo_safe_v4",      CoucheSecurite),
        ("PPO G2V (sans revente)",               "ppo_g2v",          sans_v2g),
    ]),
    "article (revente x1,2)": ("configs/article.yaml", [
        ("Charge au plus vite",                  None,               None),
        (REFERENCE,                              None,               CoucheTransformateur),
        ("PPO avec V2G + couche",                "ppo_v2g_article",  CoucheSecurite),
        ("PPO G2V (sans revente)",               "ppo_g2v_article",  sans_v2g),
    ]),
}

# Orfanoudakis et al., EV2Gym, Table VII (100 tirages, EV2Gym 1.0)
ARTICLE = pd.DataFrame([
    ("AFAP (article)",    "−23,4 ± 6,4", "100", "0"),
    ("MPC (article)",     "17,8 ± 9,3",  "76",  "462"),
    ("PPO (article)",     "23,7 ± 10,2", "46",  "123"),
    ("Optimal (article)", "3,7 ± 6,1",   "100", "469"),
], columns=["méthode", "profit (€)", "satisfaction (%)", "déchargé (kWh)"])

COLONNES = ["coût (€)", "énergie (€)", "usure (€)", "manquant (kWh)",
            "au-dessus (kWh)", "en dessous (kWh)", "revendu (kWh)", "récompense"]
COLONNES_ARTICLE = ["profit (€)", "satisfaction (%)", "chargé (kWh)", "revendu (kWh)", "Qlost (x1e-3)"]


def creer_env(config, graine=None):
    return EV2Gym(config_file=config, seed=graine,
                  reward_function=recompense_v2g, state_function=etat_v2g)


def jouer(config, graine, politique, couche=None):
    """Simule une journée et renvoie ses indicateurs."""
    env = creer_env(config, graine)
    if couche is not None:
        env = couche(env)
    obs, _ = env.reset(seed=graine)
    done = False
    while not done:
        obs, _, done, _, stats = env.step(politique(env.unwrapped, obs))
    diag = getattr(env, "info", {})
    env = env.unwrapped

    dt = env.timescale / 60
    tr = env.transformers[0]
    fixe = tr.inflexible_load + tr.solar_power
    site = fixe + env.current_power_usage
    energie = -stats["total_profits"]
    usure = sum(PRIX_KWH_BATTERIE * ev.battery_capacity / FIN_DE_VIE
                * (ev.calendar_loss + ev.cyclic_loss) for ev in env.EVs)
    return {
        "coût (€)":           energie + usure,
        "énergie (€)":        energie,
        "usure (€)":          usure,
        "manquant (kWh)":     sum(max(0, min(ev.desired_capacity, ev.max_energy_AFAP) - ev.current_capacity)
                                  for ev in env.EVs),
        "au-dessus (kWh)":    np.maximum(0, site - tr.max_power).sum() * dt,
        "en dessous (kWh)":   np.maximum(0, tr.min_power - site).sum() * dt,
        "revendu (kWh)":      stats["total_energy_discharged"],
        "récompense":         stats["total_reward"],
        "profit (€)":         stats["total_profits"],
        "satisfaction (%)":   100 * stats["average_user_satisfaction"],
        "chargé (kWh)":       stats["total_energy_charged"],
        "Qlost (x1e-3)":      1e3 * stats["battery_degradation"],
        "en dessous sans VE": np.maximum(0, tr.min_power - fixe).sum() * dt,
        "conflits":           diag.get("conflits", 0),
        "kWh min coupés":     diag.get("kWh minimum coupés", 0.0),
    }


def politique_de(config, agent):
    """Politique associée à une méthode ; None si l'agent n'a pas été entraîné."""
    if agent is None:
        afap = ChargeAsFastAsPossible()
        return lambda env, obs: afap.get_action(env)
    if agent == "aleatoire":
        rng = np.random.default_rng(0)
        return lambda env, obs: rng.uniform(-1, 1, env.number_of_ports)
    if not os.path.exists(f"results/{agent}.zip"):
        return None
    model = PPO.load(f"results/{agent}")
    vn = VecNormalize.load(f"results/{agent}_vecnormalize.pkl",
                           DummyVecEnv([lambda: creer_env(config)]))
    vn.training = False
    return lambda env, obs: model.predict(vn.normalize_obs(obs), deterministic=True)[0]


def en_markdown(table):
    try:
        return table.to_markdown(index=False)
    except ImportError:
        return "```\n" + table.to_string(index=False) + "\n```"


def ecarts_apparies(d, ordre):
    """Écart de coût jour par jour avec la référence : moyenne ± erreur-type."""
    cout = d.pivot(index="graine", columns="méthode", values="coût (€)")
    manq = d.pivot(index="graine", columns="méthode", values="manquant (kWh)")
    lignes = []
    if REFERENCE not in cout:
        return pd.DataFrame(lignes)
    for m in ordre:
        if m == REFERENCE:
            continue
        e = cout[m] - cout[REFERENCE]
        lignes.append({"méthode": m,
                       "écart de coût (€/jour)": f"{e.mean():+.2f} ± {e.std() / len(e) ** 0.5:.2f}",
                       "moins cher": f"{int((e < 0).sum())} jours / {len(e)}",
                       "écart de manquant (kWh/jour)": f"{(manq[m] - manq[REFERENCE]).mean():+.2f}"})
    return pd.DataFrame(lignes)


def main():
    lignes = []
    for scenario, (config, methodes) in SCENARIOS.items():
        if not os.path.exists(config):
            print(f"[{scenario}] configuration absente ({config}), scénario ignoré")
            continue
        for nom, agent, couche in methodes:
            politique = politique_de(config, agent)
            if politique is None:
                print(f"[{scenario}] {nom} : results/{agent}.zip absent, méthode ignorée")
                continue
            print(f"[{scenario}] {nom}")
            for g in JOURNEES:
                lignes.append({"scénario": scenario, "méthode": nom, "graine": g,
                               **jouer(config, g, politique, couche)})

    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(lignes)
    df.drop(columns="scénario").to_csv("results/eval_rl.csv", index=False)

    pd.set_option("display.width", 220)
    md = [f"# Évaluation sur {len(JOURNEES)} journées (graines {JOURNEES.start}-{JOURNEES.stop - 1})\n",
          "Coût = électricité + usure de la batterie (€/jour). "
          "Profit = électricité seule, comme dans l'article.\n"]

    for scenario in df["scénario"].unique():
        d = df[df["scénario"] == scenario]
        ordre = list(dict.fromkeys(d["méthode"]))
        moy = d.groupby("méthode")[COLONNES].mean().loc[ordre]
        ecarts = ecarts_apparies(d, ordre)
        art = (d.groupby("méthode")[COLONNES_ARTICLE].mean().loc[ordre].round(1).astype(str) + " ± "
               + d.groupby("méthode")[COLONNES_ARTICLE].std().loc[ordre].round(1).astype(str))

        print(f"\n=== Scénario {scenario} : moyennes par journée ===")
        print(moy.round(2).to_string())
        print(f"\nÉcart apparié avec « {REFERENCE} » (moyenne ± erreur-type) :")
        print(ecarts.to_string(index=False))
        print("\nIndicateurs de l'article (moyenne ± écart-type) :")
        print(art.to_string())

        md.append(f"\n## Scénario {scenario}\n")
        md.append(en_markdown(moy.round(2).reset_index()))
        md.append(f"\n\nÉcart apparié avec « {REFERENCE} » (moyenne ± erreur-type) :\n")
        md.append(en_markdown(ecarts))
        md.append("\n\nIndicateurs de l'article (moyenne ± écart-type) :\n")
        md.append(en_markdown(art.reset_index()))

        if scenario.startswith("article"):
            print("\nTable VII de l'article (EV2Gym 1.0) :")
            print(ARTICLE.to_string(index=False))
            md.append("\n\nTable VII de l'article (EV2Gym 1.0, 100 tirages) :\n")
            md.append(en_markdown(ARTICLE))

    projet = df[df["scénario"] == df["scénario"].iloc[0]]
    print(f"\nSolaire sous la limite basse sans véhicule : "
          f"{projet['en dessous sans VE'].mean():.2f} kWh/jour")

    with open("results/eval_rl.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Résultats écrits dans results/eval_rl2.csv et results/eval_rl2.md")


if __name__ == "__main__":
    main()