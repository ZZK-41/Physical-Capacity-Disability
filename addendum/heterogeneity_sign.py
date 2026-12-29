"""Cochran's Q across the four capacity measures and the six events, a sign test
of the observed minus predicted absolute interaction across cells, and
covariance-adjusted versions of both tests that allow for correlations between
cells of the same cohort.
Aggregate inputs only. usage: heterogeneity_sign.py DATA_DIR OUT_DIR
Reads tables/pooled_estimates.csv, tables/observed_expected_cells.csv,
evidence/Models/original_cells.csv and evidence/Models/original_cov.npz from DATA_DIR.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2, binomtest, norm

data, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
p = pd.read_csv(data / 'tables/pooled_estimates.csv')

CAP = ['low_grip', 'slow_gait', 'semi_fail', 'chair_slow']
cells = pd.read_csv(data / 'evidence/Models/original_cells.csv')
cov = np.load(data / 'evidence/Models/original_cov.npz')['log']
cap = cells.index[cells.marker.isin(CAP)].to_numpy()
sub = cells.loc[cap].reset_index(drop=True)
V = cov[np.ix_(cap, cap)]


def dl_weights(b, v):
    """DerSimonian-Laird weights, as used for the pooled estimates."""
    w = 1 / v
    m = (w * b).sum() / w.sum()
    q = (w * (b - m) ** 2).sum()
    tau2 = max(0.0, (q - len(b) + 1) / (w.sum() - (w ** 2).sum() / w.sum()))
    weights = 1 / (v + tau2)
    return weights / weights.sum(), tau2


def cochran(g, label, selector):
    """Inverse-variance Cochran's Q for the pooled log ratios of odds ratios,
    and a covariance-adjusted Wald statistic for the same contrast.
    Propagate sampling covariance within and across groups. Add each
    group's independent between-cell variance using its normalised
    random-effects weights, as for the group confidence intervals."""
    th = g.pooled_coefficient.to_numpy(float)
    w = g.pooled_se.to_numpy(float) ** -2
    q = w @ (th - (w @ th) / w.sum()) ** 2
    df = len(g) - 1
    names = g.group.tolist()
    est, W, between = [], [], []
    for name in names:
        idx = selector[name]
        b = sub.log.values[idx]
        v = sub.log_se.values[idx] ** 2
        ww, tau2 = dl_weights(b, v)
        between.append(tau2 * (ww @ ww))
        row = np.zeros(len(sub))
        row[idx] = ww
        W.append(row)
        est.append(float(b @ ww))
    est = np.array(est)
    W = np.array(W)
    C = W @ V @ W.T + np.diag(between)
    Ci = np.linalg.pinv(C)
    one = np.ones(len(est))
    mu = (one @ Ci @ est) / (one @ Ci @ one)
    qa = float((est - mu) @ Ci @ (est - mu))
    return dict(grouping=label, k_groups=len(g), k_cells=int(g.k_cells.sum()), Q=q, df=df,
                p_value=chi2.sf(q, df), Q_covariance_adjusted=qa,
                p_covariance_adjusted=chi2.sf(qa, df))


measures = p[p.analysis == 'by measure, all events (ADL)']
measures = measures[measures.group.isin(CAP)]
events = p[p.analysis == 'capacity measures, by event (ADL)']
measure_sel = {m: list(np.where(sub.marker.values == m)[0]) for m in CAP}
event_sel = {e: list(np.where(sub.event.values == e)[0]) for e in events.group}
h = pd.DataFrame([cochran(measures, 'capacity measures', measure_sel),
                  cochran(events, 'study events', event_sel)])
h.to_csv(out / 'heterogeneity_q.csv', index=False)

c = pd.read_csv(data / 'tables/observed_expected_cells.csv')
keys = ['cohort', 'marker', 'event']
assert sorted(map(tuple, c.rename(columns={'capacity_measure': 'marker'})[keys].values)) == sorted(map(tuple, sub[keys].values))
above = int((c.AI_observed > c.AI_expected).sum())
below = int((c.AI_observed < c.AI_expected).sum())
assert above + below == len(c)
p_sign = binomtest(above, above + below, 0.5).pvalue
dcov = np.load(data / 'evidence/Models/original_cov.npz')['diff'][np.ix_(cap, cap)]
sd = np.sqrt(np.diag(dcov))
R = np.clip(dcov / np.outer(sd, sd), -1, 1)
# Describe distinct pairs within cohorts. The count variance uses the full
# matrix, including its diagonal and the zeros between independent cohorts.
cohort = sub.cohort.to_numpy()
same = cohort[:, None] == cohort[None, :]
assert np.allclose(R[~same], 0)
within = R[np.triu(same, 1)]
cov_sign = np.arcsin(R) / (2 * np.pi)
var = float(cov_sign.sum())
z = (above - len(c) / 2) / np.sqrt(var)
s = pd.DataFrame([dict(n_cells=len(c), observed_above_predicted=above,
                       observed_below_predicted=below, two_sided_p=p_sign,
                       n_within_cohort_pairs=len(within),
                       mean_correlation=float(within.mean()),
                       median_correlation=float(np.median(within)),
                       sign_count_variance=var,
                       two_sided_p_correlation_adjusted=2 * norm.sf(abs(z)))])
s.to_csv(out / 'sign_test.csv', index=False)

print(h.to_string(index=False))
print(s.to_string(index=False))
