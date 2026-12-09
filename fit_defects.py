#!/usr/bin/env python3
"""Fit the packing-defect constant from CG2TS area lists.

Reproduces the estimator of probility7.py exactly: a histogram of defect areas
in 1 A^2 bins, OLS of ln(pmf) on area over [FIT_MIN, FIT_MAX] keeping only bins
with pmf > 3e-4, then pi = -1/slope with err = se(slope)/slope^2.

The vesicle set in the report was fitted over 40-170 A^2 (sysid.py), so that is
the default here and the two sets stay comparable.
"""
import argparse
import glob
import os
import numpy as np

PROB_THRESHOLD = 3e-4
BIN_WIDTH = 1.0


def read_areas(paths):
    vals = []
    for p in paths:
        with open(p) as f:
            for line in f:
                for tok in line.split():
                    try:
                        vals.append(float(tok))
                    except ValueError:
                        pass
    return np.asarray(vals, dtype=float)


def fit(areas, fit_min, fit_max):
    sel = areas[(areas >= fit_min) & (areas <= fit_max)]
    if sel.size < 10:
        return None
    bins = np.arange(fit_min, fit_max, BIN_WIDTH)
    counts, edges = np.histogram(sel, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pmf = counts / counts.sum()
    ok = (counts > 0)
    x, y = centers[ok], np.log(pmf[ok])
    m = np.exp(y) > PROB_THRESHOLD
    x, y = x[m], y[m]
    if x.size < 3:
        return None
    # ordinary least squares, identical to sm.OLS(y, [1, x])
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = x.size - 2
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    slope, se = beta[1], np.sqrt(cov[1, 1])
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - (resid @ resid) / ss_tot
    return -1.0 / slope, se / slope ** 2, r2, x.size, sel.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+', help='directories holding areas01_*_{up,lo}_*.txt')
    ap.add_argument('--fit-min', type=float, default=40.0)
    ap.add_argument('--fit-max', type=float, default=170.0)
    ap.add_argument('--pattern', default='areas01_*_[ul][po]_*.txt')
    ap.add_argument('--label', default=None)
    a = ap.parse_args()

    print('# packing-defect constant, fit window %g-%g A^2, 1 A^2 bins'
          % (a.fit_min, a.fit_max))
    print('# %-28s %9s %7s %8s %6s %9s' % ('system', 'pi(A^2)', 'err', 'R2', 'bins', 'defects'))
    for d in a.dirs:
        paths = sorted(glob.glob(os.path.join(d, '**', a.pattern), recursive=True))
        if not paths:
            print('# %-28s NO DATA (%s)' % (d, a.pattern))
            continue
        areas = read_areas(paths)
        r = fit(areas, a.fit_min, a.fit_max)
        name = a.label or os.path.relpath(d).replace(os.sep, '/')
        if r is None:
            print('# %-28s FIT FAILED  (n=%d)' % (name, areas.size))
            continue
        pi, err, r2, nb, nd = r
        print('  %-28s %9.3f %7.3f %8.4f %6d %9d' % (name, pi, err, r2, nb, nd))


if __name__ == '__main__':
    main()
