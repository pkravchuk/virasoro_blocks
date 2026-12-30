"""Compare chiral derivative coordinates for the T1 boundary block 1221.

Run with PYTHONPATH=src python examples/benchmark_chiral_x.py. All columns of
digits compare Taylor coefficients *in X*. For each order m use the maximum
absolute error on the grid divided by the maximum absolute reference at that
order, then report -log10 of the worst ratio over m. The grid is a diagnostic,
not a bound on the half-line. Times are single-process wall times in seconds.
"""

from statistics import median
from time import perf_counter

import flint
from flint import acb, acb_mat, acb_series, arb, ctx
import mpmath as mp

from virasoro_blocks import derivs, polyderivs
from virasoro_blocks.polynomial import _acb_to_mpc, _mpf_to_acb


DPS = 170
ORDER = 80
DEEPER_ORDER = 104
POLES = (24, 48, 72)


def inputs(order):
    h1, h2 = mp.mpf("1.7352067199095615"), mp.mpf("2.64602157704223")
    # 16^(-h) times the physical block. All derivatives include the prefactor.
    return [h1, h2, h2, h1], dict(c=mp.mpf("1.117525262168309"), q_order=order,
                                  chiral_norm=16, z_shift=-h1-h2)


def to_x_matrix(coord, n):
    """Rows are the coefficients of (u(X)-u(0))^j. Revert X(z) via K."""
    with ctx.workprec(mp.mp.prec + 8*n):
        old_cap = ctx.cap
        ctx.cap = n
        try:
            z = acb_series([acb(1)/2, 1])
            k, kp = z.elliptic_k(), (1-z).elliptic_k()
            x = (k-kp)/(k+kp)
            dz = acb_series([0, *x.coeffs()[1:]]).reversion()
            z = dz + acb(1)/2
            if coord == "z":
                u = dz
            elif coord == "y":
                u = 2*dz/(1 + 2*(z*(1-z)).sqrt())
            elif coord == "q":
                u = (-acb(arb.pi())*(1-z).elliptic_k()/z.elliptic_k()).exp()
            else:
                raise ValueError(coord)
            delta = acb_series([0, *u.coeffs()[1:]])
            power = acb_series([1])
            rows = []
            for _ in range(n):
                row = power.coeffs()
                rows.append(row + [0]*(n-len(row)))
                power *= delta
            return acb_mat(rows)
        finally:
            ctx.cap = old_cap


def convert(values, transform):
    if transform is None:
        return values
    with ctx.workprec(mp.mp.prec + 64):
        table = acb_mat([[_mpf_to_acb(v) for v in row] for row in values]) * transform
        return [[_acb_to_mpc(table[i, j]) for j in range(table.ncols())]
                for i in range(table.nrows())]


def digits(actual, reference):
    errors = []
    for col, ref in zip(zip(*actual), zip(*reference)):
        error = max(abs(a-b) for a, b in zip(col, ref))
        errors.append(error / max(map(abs, ref)))
    return float(-mp.log10(max(errors)))


def compare_tail(exact, shared, grid, reference):
    """Compare the block value beyond the last node with and without padding."""
    matched = polyderivs.interpolate_delta_table(
        exact, npoles=48, shift=grid[0], shared_sample_points=False,
        pole_selection="contribution_optimal",
    )
    assert matched.prefactor.poles == shared.prefactor.poles
    k = grid.index(38)
    print(f"At h=38 (last shared node {float(max(shared.sample_points)):.3f})"
          f" direct m=0: {mp.nstr(reference[k][0], 7)}")
    for name, fit in (("shared", shared), ("degree-matched", matched)):
        values = [[r[0] for r in fit.evaluate(h)] for h in grid]
        print(f"{name} m=0: {mp.nstr(values[k][0], 7)}, "
              f"numerator degree {fit.numerators[0][0].degree}, "
              f"all-order grid digits {digits(values, reference):.1f}")


def benchmark(lam, grid):
    n = lam + 1
    ext, opts = inputs(ORDER)
    # Warm the coordinate-independent H recursion before timing any coordinate.
    derivs.chiral_z_series_evaluator(ext, 1, **opts)(grid[0])
    with mp.workdps(DPS + 50):
        def reference(order):
            weights, config = inputs(order)
            ev = derivs.chiral_x_series_evaluator(weights, n, **config)
            return [ev(h) for h in grid]

        ref = reference(ORDER)
        tail = digits(ref, reference(DEEPER_ORDER))
    print(f"Lambda={lam}, N={ORDER} vs {DEEPER_ORDER}: {tail:.1f} digits")
    print("coord  eval_s  direct_digits   " + "   ".join(f"{p}_poles_s/digits" for p in POLES))
    for coord in ("z", "y", "q", "x"):
        transform = None if coord == "x" else to_x_matrix(coord, n)
        ev = getattr(derivs, f"chiral_{coord}_series_evaluator")(ext, n, **opts)
        ev(grid[0])
        times = []
        for _ in range(3):
            start = perf_counter()
            values = [ev(h) for h in grid]
            times.append(perf_counter() - start)
        accuracy = digits(convert(values, transform), ref)
        row = f"{coord:>5} {median(times):7.3f} {accuracy:14.1f}"
        exact = getattr(polyderivs, f"F_{coord}_poly_table")(ext, lam, skeleton=True, **opts)
        exact.numeric_sampler = polyderivs.build_numeric_sampler(
            coord, chiral=True, spinning=False, projected=False, h_externals=ext,
            hbar_externals=None, ell=0, m_max=lam, n_max=0, **opts,
        )
        tail_fit = None
        for budget in POLES:
            start = perf_counter()
            fit = polyderivs.interpolate_delta_table(
                exact, npoles=budget, shift=grid[0], shared_sample_points=True,
                pole_selection="contribution_optimal",
            )
            elapsed = perf_counter() - start
            if (coord, lam, budget) == ("x", 31, 48):
                tail_fit = fit
            estimate = [[r[0] for r in fit.evaluate(h)] for h in grid]
            score = digits(convert(estimate, transform), ref)
            row += f"   {elapsed:7.3f}/{score:5.1f} ({len(fit.prefactor.poles)})"
        print(row, flush=True)
        if tail_fit is not None:
            compare_tail(exact, tail_fit, grid, ref)


if __name__ == "__main__":
    print(f"mpmath {mp.__version__}, python-flint {flint.__version__}, {DPS} decimal digits")
    with mp.workdps(DPS):
        weights = [5 + mp.mpf(i)/4 for i in range(241)]
        for cutoff in (31, 55):
            benchmark(cutoff, weights)
