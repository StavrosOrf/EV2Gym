# Recharge de véhicules électriques avec usure de la batterie (PPO)

Projet basé sur [EV2Gym](https://github.com/StavrosOrf/EV2Gym) 2.0 (Orfanoudakis et al., [arXiv 2404.01849](https://arxiv.org/abs/2404.01849)).
Des agents PPO gèrent la recharge d'un parking de 10 bornes : coût de l'électricité + usure des batteries,
sous la limite du transformateur. La documentation d'origine d'EV2Gym est dans `README_EV2Gym.md`.

## Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| `ev2gym/example_config_files/config_rl.yaml` | configuration du projet |
| `ev2gym/rl_agent/reward.py` | récompenses `recompense_v2g`, `recompense_v2g_dense`, `recompense_v4` |
| `ev2gym/rl_agent/degradation.py` | usure de la batterie en euros |
| `ev2gym/rl_agent/etat.py` | observation de l'agent |
| `ev2gym/securite.py` | couche de sécurité (transformateur + départs) |
| `train_ppo_*.py` | un script d'entraînement par agent |
| `eval_rl.py` | évaluation de tous les agents |

Corrections du simulateur : `get_how_overloaded()` dans `transformer.py`, graine des charges dans `ev2gym_env.py`.

## Les agents

| Script | Agent | Description |
|---|---|---|
| `train_ppo_court.py` | `ppo_court` | essai court, sans couche |
| `train_ppo_sans_couche.py` | `ppo_sans_safety` | sans couche de sécurité |
| `train_ppo_v1.py` | `ppo_safe` | avec couche |
| `train_ppo_v2.py` | `ppo_safe_v2` | avec couche, réglages PPO stabilisés |
| `train_ppo_v3.py` | `ppo_safe_v3` | comme v2, usure payée à chaque pas |
| `train_ppo_v4.py` | `ppo_safe_v4` | avec couche, nouveaux poids de la récompense |
| `train_ppo_g2v.py` | `ppo_g2v` | comme v4, sans revente (recharge seule) |

## Installation

```bash
pip install -e . --no-deps
pip install numpy pandas pyyaml gymnasium matplotlib networkx pandapower multicopula stable-baselines3
```

## Lancer

Depuis la racine du dépôt :

```bash
python train_ppo_g2v.py   # entraîne un agent -> results/ppo_g2v.zip
python eval_rl.py         # évalue tous les agents sur 100 journées -> results/eval_rl_revente_1.0.csv
```

Pour tester une revente plus chère, mettre `discharge_price_factor: 1.2` dans `config_rl.yaml` et relancer `eval_rl.py`.
