"""Couche de sécurité : entre l'agent et EV2Gym, elle corrige les actions avant qu'elles soient appliquées.

Partie 1 - transformateur : si les actions pouvaient faire sortir le site des limites du
transformateur au pas courant, elle réduit proportionnellement la charge (limite haute) ou la
décharge (limite basse). Elle ne fait jamais charger pour absorber le solaire (choix A du projet) :
ce dépassement-là reste dans la récompense, comme pour le MPC.

Partie 2 - départs : si une voiture ne pourrait plus atteindre son énergie cible avant son
échéance, même en chargeant à fond pendant tous les pas suivants, elle impose une charge minimale
dès maintenant (et interdit la décharge qui la mettrait dans ce cas).

Si les deux se contredisent (pas assez de marge au transformateur pour toutes les charges
minimales), le transformateur l'emporte : c'est une limite physique.

La couche n'utilise que ce que l'agent sait au pas courant : énergie des batteries, énergie cible,
limites du transformateur et charges + solaire de ce pas, et l'échéance de chaque voiture
(le vrai départ par défaut ; une fonction `echeance` permet de mettre q10 de la croyance à la place).
"""
import numpy as np
import gymnasium as gym


def vrai_depart(env, ev):
    """Échéance = vrai départ (version « sans croyance »)."""
    return ev.time_of_departure


def infos_bornes(env):
    """Pour chaque borne, dans l'ordre des actions d'EV2Gym : (transformateur, voiture ou None, borne).

    Puissance par unité d'action : celle de la borne (≈ 22,3 kW). EV2Gym donne à une voiture
    min(action × puissance de la borne, puissance max de la voiture) : c'est donc une borne
    supérieure de ce que la voiture prendra réellement.
    """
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
    """Plus petite action (entre -1 et 1) qui laisse la voiture capable d'atteindre sa cible.

    Une voiture branchée au pas t charge encore aux pas t, t+1, ..., d (d = échéance) puis part.
    Après ce pas, il reste donc (d - t) pas, où elle peut recevoir au plus e_max kWh chacun.
    """
    dt = env.timescale / 60
    t = env.current_step
    d = echeance(env, ev)
    e_max = min(cs.get_max_power(), ev.max_ac_charge_power) * dt          # kWh par pas, au plus
    cible = min(ev.desired_capacity, ev.max_energy_AFAP)
    manque = cible - ev.current_capacity + marge_kwh                       # kWh encore à donner
    pas_apres = max(d - t, 0)                                              # pas restants après celui-ci
    x_min = manque - pas_apres * e_max                                     # kWh à donner dès ce pas

    if x_min > 0:                                  # il faut charger au moins x_min maintenant
        return min(1.0, x_min / (cs.get_max_power() * dt))
    # sinon on peut décharger, mais pas plus de -x_min kWh
    e_dis = min(abs(cs.get_min_power()), abs(ev.max_discharge_power)) * dt
    return max(-1.0, x_min / e_dis)


def projeter(env, actions, echeance=vrai_depart, departs=True, marge=0.1, info=None):
    """Actions corrigées : charges minimales des départs, puis limites du transformateur.

    info : dictionnaire facultatif ; on y ajoute le nombre de conflits et les kWh de charge
    minimale que le transformateur a obligé à couper (diagnostic)."""
    a = np.clip(np.asarray(actions, dtype=float), -1.0, 1.0).copy()
    tr_id, p_ch, p_dis, evs, css = infos_bornes(env)
    a_min = np.full(len(a), -1.0)
    for i, (ev, cs) in enumerate(zip(evs, css)):
        if ev is not None and departs:
            a_min[i] = action_minimale(env, ev, cs, echeance)
    a = np.maximum(a, a_min)                       # partie 2 : départs

    t = env.current_step
    for tr in env.transformers:                    # partie 1 : transformateur
        sur_tr = tr_id == tr.id
        fixe = tr.inflexible_load[t] + tr.solar_power[t]   # kW (solaire négatif)
        haut = max(tr.max_power[t] - fixe - marge, 0.0)    # kW permis aux voitures en charge
        bas = max(-(tr.min_power[t] - fixe + marge), 0.0)  # kW permis aux voitures en décharge

        # Limite haute : on réduit d'abord la charge « en plus » des minimums, puis les minimums.
        charge = sur_tr & (a > 0)
        m = np.where(charge, np.maximum(a_min, 0.0), 0.0)  # partie obligatoire de chaque charge
        C = float(np.sum(a[charge] * p_ch[charge]))
        C_min = float(np.sum(m[charge] * p_ch[charge]))
        if C > haut:
            if C_min <= haut and C > C_min:
                f = (haut - C_min) / (C - C_min)
                a[charge] = m[charge] + (a[charge] - m[charge]) * f
            else:                                          # conflit : le transformateur l'emporte
                a[charge] = m[charge] * (haut / C_min if C_min > 0 else 0.0)
                if info is not None:
                    info["conflits"] = info.get("conflits", 0) + 1
                    info["kWh minimum coupés"] = info.get("kWh minimum coupés", 0.0) + \
                        (C_min - haut) * env.timescale / 60

        # Limite basse : réduire la décharge ne gêne jamais les départs.
        decharge = sur_tr & (a < 0)
        D = float(np.sum(-a[decharge] * p_dis[decharge]))
        if D > bas:
            a[decharge] *= bas / D
    return a


class CoucheSecurite(gym.ActionWrapper):
    """Enveloppe un environnement EV2Gym : chaque action passe par `projeter`.

    echeance : fonction (env, ev) -> pas d'échéance ; par défaut le vrai départ.
    departs  : False pour n'utiliser que la partie transformateur.
    """

    def __init__(self, env, echeance=vrai_depart, departs=True):
        super().__init__(env)
        self.echeance = echeance
        self.departs = departs
        self.nb_corrections = 0          # nombre de pas où la couche a modifié les actions
        self.info = {}                   # diagnostic : conflits départs / transformateur

    def reset(self, **kwargs):
        self.nb_corrections = 0
        self.info = {}
        return self.env.reset(**kwargs)

    def action(self, action):
        corrigee = projeter(self.env.unwrapped, action, self.echeance, self.departs, info=self.info)
        if not np.allclose(corrigee, np.clip(action, -1, 1)):
            self.nb_corrections += 1
        return corrigee


class CoucheTransformateur(CoucheSecurite):
    """Partie 1 seule (pour comparer)."""

    def __init__(self, env):
        super().__init__(env, departs=False)