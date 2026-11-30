"""Couche de sécurité placée entre l'agent et EV2Gym.

Elle corrige les actions de l'agent avant qu'elles soient appliquées :
  1. départs : si une voiture ne peut plus atteindre son énergie cible avant de partir
     (même en chargeant à fond jusqu'au bout), on lui impose une charge minimale ;
  2. transformateur : on réduit la charge (ou la décharge) pour rester dans les limites
     du transformateur au pas courant.
Si les deux sont incompatibles, on donne la priorité au transformateur (limite physique).
On ne force jamais la charge pour absorber le surplus solaire : ce cas reste pénalisé
dans la récompense.
"""
import numpy as np
import gymnasium as gym


def vrai_depart(env, ev):
    return ev.time_of_departure


def infos_bornes(env):
    # Une entrée par borne, dans le même ordre que les actions d'EV2Gym.
    # On prend la puissance de la borne (~22,3 kW) : la voiture ne peut jamais prendre plus.
    tr_id, p_ch, p_dis, evs, css = [], [], [], [], []
    for cs in env.charging_stations:
        for ev in cs.evs_connected:
            tr_id.append(cs.connected_transformer)
            evs.append(ev)
            css.append(cs)
            p_ch.append(0.0 if ev is None else cs.get_max_power())
            p_dis.append(0.0 if ev is None else abs(cs.get_min_power()))
    return np.array(tr_id), np.array(p_ch), np.array(p_dis), evs, css


def action_minimale(env, ev, cs, echeance, marge_kwh=0.1):
    """Plus petite action qui permet encore d'atteindre l'énergie cible avant le départ."""
    dt = env.timescale / 60
    t = env.current_step
    d = echeance(env, ev)
    e_max = min(cs.get_max_power(), ev.max_ac_charge_power) * dt    # kWh max par pas
    cible = min(ev.desired_capacity, ev.max_energy_AFAP)
    manque = cible - ev.current_capacity + marge_kwh
    # la voiture charge aux pas t, ..., d : après ce pas il en reste d - t
    x_min = manque - max(d - t, 0) * e_max

    if x_min > 0:
        return min(1.0, x_min / (cs.get_max_power() * dt))
    # sinon la décharge est permise, mais seulement tant que la cible reste atteignable
    e_dis = min(abs(cs.get_min_power()), abs(ev.max_discharge_power)) * dt
    return max(-1.0, x_min / e_dis)


def projeter(env, actions, echeance=vrai_depart, departs=True, marge=0.1, info=None):
    a = np.clip(np.asarray(actions, dtype=float), -1.0, 1.0).copy()
    tr_id, p_ch, p_dis, evs, css = infos_bornes(env)

    # 1. départs
    a_min = np.full(len(a), -1.0)
    for i, (ev, cs) in enumerate(zip(evs, css)):
        if ev is not None and departs:
            a_min[i] = action_minimale(env, ev, cs, echeance)
    a = np.maximum(a, a_min)

    # 2. transformateur
    t = env.current_step
    for tr in env.transformers:
        sur_tr = tr_id == tr.id
        fixe = tr.inflexible_load[t] + tr.solar_power[t]      # le solaire est négatif dans EV2Gym
        haut = max(tr.max_power[t] - fixe - marge, 0.0)       # puissance dispo pour charger
        bas = max(-(tr.min_power[t] - fixe + marge), 0.0)     # puissance dispo pour décharger

        # limite haute : on coupe d'abord ce qui dépasse les charges minimales
        charge = sur_tr & (a > 0)
        m = np.where(charge, np.maximum(a_min, 0.0), 0.0)
        C = float(np.sum(a[charge] * p_ch[charge]))
        C_min = float(np.sum(m[charge] * p_ch[charge]))
        if C > haut:
            if C_min <= haut and C > C_min:
                f = (haut - C_min) / (C - C_min)
                a[charge] = m[charge] + (a[charge] - m[charge]) * f
            else:
                # conflit : même les minimums ne passent pas, le transformateur gagne
                a[charge] = m[charge] * (haut / C_min if C_min > 0 else 0.0)
                if info is not None:
                    info["conflits"] = info.get("conflits", 0) + 1
                    info["kWh minimum coupés"] = info.get("kWh minimum coupés", 0.0) + \
                        (C_min - haut) * env.timescale / 60

        # limite basse : réduire la décharge ne pose jamais de problème pour les départs
        decharge = sur_tr & (a < 0)
        D = float(np.sum(-a[decharge] * p_dis[decharge]))
        if D > bas:
            a[decharge] *= bas / D
    return a


class CoucheSecurite(gym.ActionWrapper):
    """Applique `projeter` à chaque action.

    v2g=False : pas de décharge, l'action [-1, 1] est ramenée sur [0, 1]
    (on étire au lieu de couper à 0, sinon la moitié des actions auraient le même effet).
    """

    def __init__(self, env, echeance=vrai_depart, departs=True, v2g=True):
        super().__init__(env)
        self.echeance = echeance
        self.departs = departs
        self.v2g = v2g
        self.nb_corrections = 0
        self.info = {}

    def reset(self, **kwargs):
        self.nb_corrections = 0
        self.info = {}
        return self.env.reset(**kwargs)

    def action(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if not self.v2g:
            action = (action + 1.0) / 2.0
        corrigee = projeter(self.env.unwrapped, action, self.echeance, self.departs, info=self.info)
        if not np.allclose(corrigee, action):
            self.nb_corrections += 1
        return corrigee


class CoucheTransformateur(CoucheSecurite):
    """Seulement la partie transformateur."""

    def __init__(self, env):
        super().__init__(env, departs=False)
