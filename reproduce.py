"""Nidek series: response and error of the two models, then the bias and constant experiments.

python reproduce.py            Norrby regression (NumPy only, a few seconds)
python reproduce.py tabicl     the same with TabICL (requires tabicl; GPU advised)
DATA may be a local path or a URL (Zenodo, https://doi.org/10.5281/zenodo.25160097).
"""
import sys
import numpy as np, pandas as pd
from methods import *

DATA = "nidek_eyecee_one_2132.csv"
LT_NIDEK = 4.63   # mm, mean of the two public series; lens thickness was not measured in this series

t = pd.read_csv(DATA).rename(columns={"IOL_power": "P", "postop_SE": "R"})
t["d"] = t.ACD + LT_NIDEK / 2

if sys.argv[1:] == ["tabicl"]:
    from tabicl import TabICLRegressor
    fit = lambda tr, con: in_context(TabICLRegressor, tr, constrained=con)
    name = "TabICL"
else:
    fit = lambda tr, con: norrby(tr, constrained=con)
    name = "Norrby"


def leave_one_patient_out(train, test, con):
    """Each eye of `test` is predicted by a model fitted on the eyes of `train` of the other patients."""
    out = []
    for pid, q in test.groupby("patient"):
        inv, fwd = fit(train[train.patient != pid], con)
        out.append(pd.DataFrame(dict(err_I=np.asarray(inv(q, q.R)) - q.P, err_F=q.R - np.asarray(fwd(q, q.P)),
                                     kI=kappa_I(inv, q), kF=kappa_F(fwd, q)), index=q.index))
    return pd.concat(out).loc[test.index]


q3 = lambda k: "%.2f (%.2f to %.2f)" % tuple(np.percentile(k, [50, 25, 75]))
rmse = lambda e: np.sqrt(np.mean(e ** 2))
print("eta of the series %.3f; eta of the law, mean %.3f" % (eta_series(t), eta_law(t.K, t.d, t.R).mean()))

print("\nWhole series, leave-one-patient-out")
for con in (True, False):
    r = leave_one_patient_out(t, t, con)
    print("%s %s  inverse: SD %.2f D, kappa I %s   forward: SD %.2f D, kappa F %s"
          % (name, "con R" if con else "unc R", r.err_I.std(), q3(r.kI), r.err_F.std(), q3(r.kF)))

first, second = (t[t.eye_order == o].sort_values("patient") for o in ("first", "second"))
dR = second.R.to_numpy() - first.R.to_numpy()          # same patients, same order
print("\nBias and constant, inverse direction: models fitted on the first eyes (%d patients)" % len(first))
for con in (True, False):
    r = leave_one_patient_out(first, pd.concat([first, second]), con); r1, r2 = r.loc[first.index], r.loc[second.index]
    exp = expected_bias(r2.kI.to_numpy(), dR, eta_law(second.K, second.d, second.R).to_numpy()).mean()
    e = pd.concat([r1.err_I, r2.err_I]); pat = pd.concat([first.patient, second.patient])
    c = np.array([e[pat != p].mean() for p in pat])     # constant refitted on all eyes of the other patients
    n = len(first)
    print("%s %s  kappa I %s" % (name, "con R" if con else "unc R", q3(r2.kI)))
    print("   bias: first eyes %+.2f D (RMSE %.2f), second eyes %+.2f D (RMSE %.2f), expected from kappa %+.2f D"
          % (r1.err_I.mean(), rmse(r1.err_I), r2.err_I.mean(), rmse(r2.err_I), exp))
    print("   constant refitted: first eyes %+.2f D, second eyes %+.2f D; RMSE of all eyes %.2f -> %.2f D"
          % ((e - c)[:n].mean(), (e - c)[n:].mean(), rmse(e), rmse(e - c)))
