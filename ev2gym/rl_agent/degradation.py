"""Usure de la batterie, copie *pure* de EV.get_battery_degradation() (EV2Gym 2.0).

Même calcul qu'EV2Gym, mais la fonction ne modifie rien : elle travaille sur des copies
des listes. On peut donc l'appeler à chaque pas sans fausser les statistiques d'EV2Gym.
"""
import math
import numpy as np

# Paramètres du modèle d'usure (identiques à ev2gym/models/ev.py)
E0, E1, E2 = 7.543e6, 23.75e6, 6976
Z0, Z1, Z2, Z3 = 7.348e-3, 3.667, 7.6e-4, 4.081e-3
B_CAP_AH = 2.05      # Ah, capacité d'une cellule
B_CAP_KWH = 78       # kWh, batterie de référence du modèle
D_DIST = 15000       # km parcourus par an
B_AGE = 2 * 365      # jours, âge de la batterie
G = 0.186            # kWh/km
THETA = 298.15       # K, température (25 °C)
K = 0.8263           # V
V_MIN = 3.3324       # V


def usure(historic_soc, active_steps, abs_energie, t_arrivee, t_depart, timescale, soc_final):
    """Renvoie (d_cal, d_cyc) : perte de capacité calendaire et de cyclage (fractions).

    historic_soc : SoC au début de chaque pas passé branché (ev.historic_soc)
    active_steps : 1 si le véhicule a chargé/déchargé à ce pas, sinon 0 (ev.active_steps)
    abs_energie  : énergie échangée en valeur absolue, kWh (ev.abs_total_energy_exchanged)
    t_arrivee, t_depart : pas d'arrivée et de départ
    timescale    : durée d'un pas en minutes
    soc_final    : SoC au moment du calcul (ev.get_soc())
    """
    # Copies : les listes reçues ne sont jamais modifiées
    socs = list(historic_soc) + [soc_final]
    actifs = list(active_steps) + [1]

    # --- Usure calendaire : dépend de la durée et du SoC moyen ---
    T_acc = B_AGE
    T_sim = (t_depart - t_arrivee + 1) * timescale / (60 * 24)   # jours
    avg_soc = np.mean(socs)
    v_avg = V_MIN + K * avg_soc
    alpha = (E0 * v_avg - E1) * math.exp(-E2 / THETA)
    d_cal = alpha * 0.75 * T_sim / T_acc**0.25

    # --- Usure de cyclage : dépend de l'énergie échangée et des variations de SoC ---
    socs_actifs = [soc for soc, a in zip(socs, actifs) if a == 1]
    avg_actif = np.mean(socs_actifs)
    delta_DoD = 2 * np.abs(avg_actif - np.array(socs_actifs)).mean()
    v_half_soc = V_MIN + K * 0.5
    beta = Z0 * (v_half_soc - Z1)**2 + Z2 + Z3 * delta_DoD

    Q_sim = (abs_energie / B_CAP_KWH) * B_CAP_AH
    Q_acc = 2 * (B_AGE * (D_DIST / 365) * G * B_CAP_AH) / B_CAP_KWH
    d_cyc = beta * 0.5 * Q_sim / Q_acc**0.5

    return d_cal, d_cyc


def usure_ev(ev, t_depart=None):
    """Raccourci : usure d'un véhicule EV2Gym, sans le modifier.

    t_depart : pas à utiliser comme fin de séjour (par défaut le vrai départ).
    """
    if t_depart is None:
        t_depart = ev.time_of_departure
    return usure(ev.historic_soc, ev.active_steps, ev.abs_total_energy_exchanged,
                 ev.time_of_arrival, t_depart, ev.timescale, ev.get_soc())

def usure_du_pas(env, prix_kwh_batterie=120.0, fin_de_vie=0.2):
    """Usure « dense » en euros pour le pas qui vient d'être simulé (à appeler dans la récompense).

    Pour chaque voiture, D(t) = usure si elle partait à la fin du pas t (perte de capacité,
    convertie en euros). On facture D(t) - D(t-1). La somme sur le séjour vaut exactement
    l'usure qu'EV2Gym calcule au départ (les termes s'annulent deux à deux).

    La valeur précédente est gardée sur la voiture elle-même (attribut `_usure_prec`).
    """
    t = env.current_step - 1                       # pas qui vient d'être simulé
    voitures = [ev for cs in env.charging_stations for ev in cs.evs_connected if ev is not None]
    voitures += list(env.departing_evs)            # parties à ce pas (déjà retirées des bornes)

    total = 0.0
    for ev in voitures:
        if len(ev.historic_soc) == 0:              # arrivée à la fin de ce pas : pas encore chargée
            continue
        fin = min(t, ev.time_of_departure)
        d_cal, d_cyc = usure_ev(ev, t_depart=fin)
        prix = prix_kwh_batterie * ev.battery_capacity / fin_de_vie
        D = prix * (d_cal + d_cyc)
        total += D - getattr(ev, "_usure_prec", 0.0)
        ev._usure_prec = D
    return total
