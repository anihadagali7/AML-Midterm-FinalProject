"""Blend component predictions and (optionally) recalibrate per phase.

blend_weights(components, splits) finds non-negative weights summing to 1 that minimise the mean
phase-log-loss over the given evaluation splits (logit-space averaging).
loso(components) fits weights on three splits and scores the fourth. Splits can share trials,
so this diagnostic is optimistic and does not guarantee trial-level separation.
"""

import numpy as np
from common import EVAL_SPLITS, PHASES, load, phase_logloss, preds, split
from scipy.optimize import minimize
from scipy.special import expit, logit


def _stack(components, s, d):
    return np.column_stack([logit(np.clip(preds(c, s, d), 1e-4, 1 - 1e-4)) for c in components])


def combine(z, w, ev=None, calib=None):
    p = expit(z @ w)
    if calib is not None:  # per-phase (slope, intercept) on the logit scale
        zz = logit(np.clip(p, 1e-6, 1 - 1e-6))
        for i, ph in enumerate(PHASES):
            m = ev.phase.eq(ph).to_numpy()
            zz[m] = calib[2 * i] * zz[m] + calib[2 * i + 1]
        p = expit(zz)
    return p


def blend_weights(components, splits, d=None, calibrate=False):
    d = d or load()
    data = [(split(s, d)[1], _stack(components, s, d)) for s in splits]
    k = len(components)

    def obj(theta):
        w = np.exp(theta[:k]) / np.exp(theta[:k]).sum()
        cal = theta[k:] if calibrate else None
        return np.mean([phase_logloss(ev, combine(z, w, ev, cal)) for ev, z in data])

    x0 = np.r_[np.zeros(k), np.tile([1.0, 0.0], 3) if calibrate else []]
    th = minimize(
        obj,
        x0,
        method="Nelder-Mead" if k + 6 * calibrate < 4 else "Powell",
        options={"maxiter": 20000, "xtol": 1e-5, "ftol": 1e-8},
    ).x
    w = np.exp(th[:k]) / np.exp(th[:k]).sum()
    return w, (th[k:] if calibrate else None)


def evaluate(components, w, cal=None, d=None):
    d = d or load()
    return {
        s: phase_logloss(
            split(s, d)[1], combine(_stack(components, s, d), w, split(s, d)[1], cal)
        )
        for s in EVAL_SPLITS
    }


def loso(components, d=None, calibrate=False):
    d = d or load()
    out = {}
    for held in EVAL_SPLITS:
        w, cal = blend_weights(components, [s for s in EVAL_SPLITS if s != held], d, calibrate)
        out[held] = evaluate(components, w, cal, d)[held]
    return out


def test_prediction(components, w, cal=None, d=None):
    d = d or load()
    ev = d["test"]
    return combine(_stack(components, "test", d), w, ev, cal)


if __name__ == "__main__":
    d = load()
    comps = ["mid_file13", "knowtext_cb"]
    w, _ = blend_weights(comps, EVAL_SPLITS, d)
    print(dict(zip(comps, w.round(3))), evaluate(comps, w, d=d), loso(comps, d))
