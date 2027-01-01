"""Methods of the article, as written in its Methods section. Nothing is tuned here.

Constants, all from the article: refractive index 1.336 (1336 with lengths in mm),
vertex distance 12 mm, Norrby slope 0.7, shifts of 1 D of power and 0.7 D of refraction.

An eye table is a pandas DataFrame with the columns
    AL, K, ACD   biometry (mm, D, mm); LT (mm) if measured
    d            lens position, d = ACD + LT / 2 (mm)
    P, R         implanted power and postoperative spherical equivalent (D)
A model is a pair (inverse, forward):
    inverse(q, R) -> power returned for the eyes q and the input refraction R
    forward(q, P) -> refraction predicted for the eyes q and the power P
"""
import numpy as np, pandas as pd

N = 1336.0
VERTEX = 0.012        # m
NORRBY_SLOPE = 0.7
DP, DR = 1.0, 0.7     # shifts used to read the slope of a method


def corneal_plane(R):
    """R', the refraction brought to the corneal plane."""
    return R / (1 - VERTEX * R)


def eta_law(K, d, R):
    """Change in refraction per diopter of IOL power, from the thin-lens vergence equation."""
    return (1 - d * (K + corneal_plane(R)) / N) ** 2 * (1 - VERTEX * R) ** 2


def V(AL, K, d):
    """IOL power for emmetropia given by the vergence equation."""
    return N / (AL - d) - N / (N / K - d)


def W(R, K, d):
    """Refraction converted into IOL power by the vergence equation; W(0) = 0, slope 1 / eta_law."""
    return N / (d - N / K) - N / (d - N / (K + corneal_plane(R)))


def W_inverse(w, K, d):
    """Refraction whose conversion into power is w (exact inverse of W)."""
    Rc = N / (d - N / (N / (d - N / K) - w)) - K
    return Rc / (1 + VERTEX * Rc)


def eta_series(t, biometry=("AL", "K", "ACD")):
    """eta of a series: quadratic regression of R on the biometry, plus the power."""
    b = t[list(biometry)].to_numpy(float)
    q = [b[:, i] * b[:, j] for i in range(b.shape[1]) for j in range(i, b.shape[1])]
    X = np.column_stack([np.ones(len(t)), b, *q, t.P])
    return -np.linalg.lstsq(X, t.R.to_numpy(float), rcond=None)[0][-1]


def kappa_F(forward, q):
    """Forward response relative to the law, one value per eye, around the implanted power."""
    r = np.asarray(forward(pd.concat([q, q]), np.r_[q.P + DP / 2, q.P - DP / 2]))   # one call for both powers
    return -((r[:len(q)] - r[len(q):]) / DP) / eta_law(q.K, q.d, q.R)


def kappa_I(inverse, q):
    """Inverse response relative to the law, one value per eye, around the refraction obtained."""
    p = np.asarray(inverse(pd.concat([q, q]), np.r_[q.R + DR / 2, q.R - DR / 2]))   # one call for both refractions
    return -((p[:len(q)] - p[len(q):]) / DR) * eta_law(q.K, q.d, q.R)


def norrby(t, constrained=True, m=1.0):
    """Norrby regression, P = E - R / 0.7 with E = C1 + C2 / AL + C3 K + C4 d.

    constrained: the slope is set to 0.7 x m and one regression serves both directions.
    Unconstrained: the coefficient of R (inverse) or of P (forward) is fitted to the series."""
    A = lambda q, *x: np.column_stack([np.ones(len(q)), 1 / q.AL, q.K, q.d, *x])
    fit = lambda X, y: np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]
    if constrained:
        s = NORRBY_SLOPE * m
        c = fit(A(t), t.P + t.R / s)
        return (lambda q, R: A(q) @ c - R / s), (lambda q, P: s * (A(q) @ c - P))
    ci, cf = fit(A(t, t.R), t.P), fit(A(t, t.P), t.R)
    return (lambda q, R: A(q, R) @ ci), (lambda q, P: A(q, P) @ cf)


def in_context(make, t, constrained=True, m=1.0):
    """A regressor without an equation (the article used TabICL), P = E - W(R).

    make() returns a regressor with fit(X, y) and predict(X).
    Biometry given to the regressor: AL, K, ACD, LT if present, and V.
    constrained: the regressor learns E = P + W(R) / m from the biometry alone and never
    sees the refraction; the response is the law (m = 1) or m times its slope.
    Unconstrained: the regressor receives the refraction (inverse) or the power (forward)."""
    cols = [c for c in ("AL", "K", "ACD", "LT") if c in t.columns]
    B = lambda q, *x: np.column_stack([q[cols].to_numpy(float), V(q.AL, q.K, q.d), *x])
    fitted = {}

    def model(name, X, y):
        if name not in fitted:
            fitted[name] = make().fit(X(), np.asarray(y(), float))
        return fitted[name]

    if constrained:
        E = lambda q: model("E", lambda: B(t), lambda: t.P + W(t.R, t.K, t.d) / m).predict(B(q))
        return (lambda q, R: E(q) - W(R, q.K, q.d) / m), (lambda q, P: W_inverse(m * (E(q) - P), q.K, q.d))
    return (lambda q, R: model("I", lambda: B(t, t.R), lambda: t.P).predict(B(q, R)),
            lambda q, P: model("F", lambda: B(t, t.P), lambda: t.R).predict(B(q, P)))


def expected_bias(kappa, delta_R, eta):
    """Bias in power expected from kappa I when the refraction asked for moves by delta_R."""
    return (1 - kappa) * delta_R / eta


def signal_to_noise(delta_R, p, noise_sd):
    """r: SD of the refraction between two targets (shares p and 1 - p) over its SD within a target."""
    return abs(delta_R) * np.sqrt(p * (1 - p)) / noise_sd


def attenuation(r):
    """kappa I expected from r for a response learned from the series."""
    return r ** 2 / (1 + r ** 2)
