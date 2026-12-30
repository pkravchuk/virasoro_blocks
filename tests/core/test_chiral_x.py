"""Virasoro disk derivatives, including the pole selection and table paths."""

import json
from fractions import Fraction

import mpmath as mp
import pytest

from virasoro_blocks import derivs
from virasoro_blocks.__main__ import main
from virasoro_blocks.api import (
    BlockRequest, NumericalPolicy, RequestValidationError, build_table_request, validate_request,
    x_of_z, z_of_x,
)
from virasoro_blocks.coordinates import x_series_around_half, z_series_around_x_symmetric
from virasoro_blocks.global_blocks import global_evaluate_block
from virasoro_blocks.point import point_block_table
from virasoro_blocks.polyderivs import (
    F_x_poly_table, F_z_poly_table, build_numeric_sampler, interpolate_delta_table,
    interpolate_delta_tables,
)
from virasoro_blocks.qgate import q_tail_report
from virasoro_blocks.recursion import F_block
from virasoro_blocks.serialization import serialized_table_from_json
from virasoro_blocks.singularity import merged_singular_evaluators


def _inputs():
    # A mixed block, with the z-dependent prefactor and a non-default normalization.
    ext = list(map(mp.mpf, (".13", ".21", ".27", ".11")))
    return ext, dict(c=mp.mpf("1.7"), q_order=12, z_shift=-ext[2]-ext[3], chiral_norm=4)


def _convert_to_x(coeffs, coordinate):
    """Solve F(u) = sum_m f_m X(u)^m for f. No theta functions or FLINT series.

    Work in the *old* variable u. Form the triangular change of basis from
    elliptic integrals (z, y) or log(q), independently of the production q(X).
    """
    def x(u):
        if coordinate == "q":
            t = -mp.log(u) / mp.pi
        else:
            z = u if coordinate == "z" else mp.mpf(".5") + u / (1 + u*u)
            t = mp.ellipk(1 - z) / mp.ellipk(z)
        return (1 - t) / (1 + t)

    u0 = {"z": mp.mpf(".5"), "y": mp.mpf(0), "q": mp.exp(-mp.pi)}[coordinate]
    n = len(coeffs)
    dx = mp.taylor(x, u0, n - 1)
    dx[0] = 0
    powers = mp.eye(n)
    for j in range(1, n):
        for i in range(j, n):
            powers[i, j] = mp.fsum(dx[k] * powers[i-k, j-1] for k in range(1, i-j+2))
    return list(mp.lu_solve(powers, mp.matrix(coeffs)))


def _check(actual, expected, digits):
    assert len(actual) == len(expected)
    for m, (a, b) in enumerate(zip(actual, expected)):
        assert abs(a-b) < mp.power(10, -digits) * max(1, abs(b)), (m, a, b)


def test_x_maps_and_crossing():
    with mp.workdps(65):
        assert x_of_z(".5") == 0 and z_of_x(0) == mp.mpf(".5")
        assert x_of_z("1/3") == x_of_z(Fraction(1, 3))
        assert x_of_z(0) == -1 and x_of_z(1) == 1
        for z in (mp.mpf(".07"), mp.mpf(".6"), mp.mpc(".3", ".2")):
            u = x_of_z(z)
            assert abs(u) < 1
            assert abs(z_of_x(u) - z) < mp.mpf("1e-60")
            assert abs(z_of_x(-u) - (1-z)) < mp.mpf("1e-60")
        forward = x_series_around_half(6)
        inverse = z_series_around_x_symmetric(6)
        assert abs(forward[1] * inverse[1] - 1) < mp.mpf("1e-60")
        assert all(abs(v) < mp.mpf("1e-60") for v in forward[2::2] + inverse[2::2])
        for endpoint in (-1, 1, 1j):
            with pytest.raises(ValueError, match="disk"):
                z_of_x(endpoint)


@pytest.mark.parametrize("coordinate", ["z", "y", "q"])
def test_x_derivatives_from_other_coordinates(coordinate):
    with mp.workdps(85):
        ext, opts = _inputs()
        h = mp.mpf("2.35")
        n = 9
        old = getattr(derivs, f"chiral_{coordinate}_series_evaluator")(ext, n, **opts)
        expected = _convert_to_x(old(h), coordinate)
        _check(derivs.chiral_x_taylor_fast(h, ext, n, **opts), expected, 62)
        symbolic = F_x_poly_table(ext, n-1, **opts).evaluate(h)
        _check([row[0] for row in symbolic], expected, 58)


def test_x_numeric_differentiation():
    with mp.workdps(50):
        ext, opts = _inputs()
        h = mp.mpf(".61")
        _check(derivs.chiral_x_taylor(h, ext, 5, **opts),
               derivs.chiral_x_taylor_fast(h, ext, 5, **opts), 34)


def test_x_q_gate_measures_the_truncation_in_x():
    """Its estimate for one weight is close to the true error, which is not that of the z derivatives."""
    with mp.workdps(60):
        ext, opts = _inputs()
        opts["q_order"], n, h = 20, 10, mp.mpf("1.3")
        true = {}
        for coordinate in ("x", "z"):
            build = getattr(derivs, f"chiral_{coordinate}_series_evaluator")
            deep = build(ext, n, **{**opts, "q_order": 44})(h)
            errors = [abs(a/b - 1) for a, b in zip(build(ext, n, **opts)(h), deep)]
            true[coordinate] = -mp.log10(max(errors))
        report = q_tail_report(h_externals=ext, n_terms=n, coordinate="x", h_probes=[h], **opts)
        assert report["status"] == "ok"
        assert abs(report["digits"] - true["x"]) < 1
        assert true["z"] - true["x"] > 1.5


def test_x_off_center():
    with mp.workdps(75):
        ext, opts = _inputs()
        z0, h = mp.mpf(".36"), mp.mpf("2.35")
        table = F_x_poly_table(ext, 4, center=z0, **opts)

        # Independent local parameterization of the point through the nome.
        u0 = x_of_z(z0)
        expected = mp.taylor(lambda u: F_block(h, mp.mfrom(q=mp.exp(-mp.pi*(1-u)/(1+u))),
                                              ext, **opts), u0, 4)
        _check([row[0] for row in table.evaluate(h)], expected, 47)
        sampler = build_numeric_sampler("x", chiral=True, spinning=False, projected=False,
                                        h_externals=ext, hbar_externals=None, ell=0, m_max=4,
                                        n_max=0, center=z0, **opts)
        grids, _ = sampler([h])
        _check([row[0] for row in grids[0]], expected, 47)


@pytest.mark.parametrize("shared", [False, True])
def test_x_interpolation_full_and_reduced(shared):
    with mp.workdps(90):
        ext, opts = _inputs()
        opts["chiral_norm"] = 16
        exact = F_x_poly_table(ext, 6, **opts)
        full = interpolate_delta_table(exact, npoles=len(exact.denominator_roots), shift=1)
        # Compare symbolic and analytic numeric residue ranking at a reduced budget.
        fit = dict(npoles=12, shift=1, shared_sample_points=shared)
        symbolic = interpolate_delta_table(exact, pole_ranking="symbolic", **fit)
        skeleton = F_x_poly_table(ext, 6, skeleton=True, **opts)
        skeleton.numeric_sampler = build_numeric_sampler(
            "x", chiral=True, spinning=False, projected=False, h_externals=ext,
            hbar_externals=None, ell=0, m_max=6, n_max=0, **opts,
        )
        reduced = interpolate_delta_table(skeleton, **fit)
        assert 0 < len(reduced.prefactor.poles) < len(exact.denominator_roots)
        _check(reduced.prefactor.poles, symbolic.prefactor.poles, 55)
        if shared:
            assert all(row[0] == reduced.sample_points for row in reduced.numerator_sample_points)
        direct = derivs.chiral_x_series_evaluator(ext, 7, **opts)
        for m, row in enumerate(reduced.numerator_sample_points):
            for h in row[0]:
                _check([reduced.evaluate(h)[m][0]], [direct(h)[m]], 52)
        for h in map(mp.mpf, ("1", "1.43", "2.89", "5.13", "11.2")):
            ref = direct(h)
            _check([r[0] for r in full.evaluate(h)], ref, 45)
            _check([r[0] for r in reduced.evaluate(h)], [r[0] for r in symbolic.evaluate(h)], 48)
            _check([r[0] for r in reduced.evaluate(h)], ref, 7)


@pytest.mark.parametrize("point", [True, False])
def test_x_cli_round_trip(point, tmp_path):
    args = (["point-table", "--exchange-h", "0"] if point else
            ["table", "--npoles", "all", "--gap", "1"])
    main(args + ["--family", "virasoro", "--central-charge", "1.7",
                 "--h-ext", ".13", ".13", ".21", ".21", "--coordinates", "x",
                 "--lambda", "5", "--order", "8", "--precision", "65", "-o", str(tmp_path)])
    doc = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert doc["coordinates"] == ["x"] and doc["basis"] == "chiral_F"
    with mp.workdps(65):
        table = serialized_table_from_json(doc)
        h = mp.mpf(0 if point else "2.35")
        ev = derivs.chiral_z_series_evaluator([".13", ".13", ".21", ".21"], 6, c="1.7", q_order=8)
        _check([r[0] for r in table.evaluate("x", h)], _convert_to_x(ev(h), "z"), 40)


def test_common_interpolation_commutes_with_coordinate_change():
    with mp.workdps(85):
        ext, opts = _inputs()
        opts["chiral_norm"] = 16
        exact = {"z": F_z_poly_table(ext, 5, **opts), "x": F_x_poly_table(ext, 5, **opts)}
        fit = interpolate_delta_tables(exact, npoles=8, shift=1, shared_sample_points=True)
        assert fit["x"].sample_points == fit["z"].sample_points
        for h in map(mp.mpf, ("1", "2.31", "7.92")):
            z_coeffs = [row[0] for row in fit["z"].evaluate(h)]
            x_coeffs = [row[0] for row in fit["x"].evaluate(h)]
            _check(x_coeffs, _convert_to_x(z_coeffs, "z"), 45)


@pytest.mark.parametrize("npoles", ["all", 14])
def test_x_off_center_at_singular_c(npoles):
    ext, n, z0 = (".13", ".21", ".27", ".11"), 5, mp.mpf(".36")
    with mp.workdps(60):
        table = build_table_request(BlockRequest(
            operation="table", family="virasoro", basis="chiral_F", coordinate="x", h_ext=ext,
            central_charge="25", gap="1.3", center=z0,
            policy=NumericalPolicy(precision=60, order=12, lambda_order=n-1, npoles=npoles),
        ))
        h, u0 = mp.mpf("2.35"), x_of_z(z0)
        expected = mp.taylor(lambda u: F_block(h, z_of_x(u), list(map(mp.mpf, ext)), c=25, q_order=12), u0, n-1)
        _check([row[0] for row in table.evaluate("x", h)], expected, 25 if npoles == "all" else 9)


@pytest.mark.parametrize("options", [
    dict(family="global"), dict(family="ns"), dict(family="ramond"),
    dict(basis="scalar_G"), dict(coordinates=("x", "zzb")),
    dict(operation="evaluate"),
])
def test_x_is_chiral_virasoro_only(options):
    with pytest.raises(RequestValidationError, match="coordinate"):
        validate_request(BlockRequest(**{"operation": "table", "coordinate": "x", **options}))


@pytest.mark.parametrize("operation,flags", [
    ("table", ["--family", "global", "--basis", "global_chiral_F", "--npoles", "5", "--precision", "50"]),
    ("table", ["--family", "ns", "--central-charge", "1.7", "--precision", "50"]),
    ("table", ["--family", "ramond", "--central-charge", "1.7", "--precision", "50"]),
    ("point-table", ["--family", "global", "--basis", "global_chiral_F", "--exchange-h", "1", "--precision", "50"]),
])
def test_x_command_line_refuses_other_blocks(operation, flags, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([operation, *flags, "--h-ext", ".1", ".1", ".1", ".1", "--coordinates", "x", "--lambda", "3",
              "-o", str(tmp_path)])
    error = capsys.readouterr().err
    assert "coordinate" in error and "x" in error


def test_x_is_refused_by_the_global_block_functions():
    """They would take X for the cross ratio itself."""
    ext = [mp.mpf(".1")] * 4
    with pytest.raises(ValueError, match="'x'"):
        global_evaluate_block(z=.36, zbar=.36, h=2, hbar=2, h_externals=ext, coord="x", m_max=1, n_max=1)
    for center in (None, ".7"):
        with pytest.raises(ValueError, match="'x'"):
            point_block_table(["x"], basis="global_chiral_F", ell=0, point_value=2, h_externals=ext, lam=2,
                              center=center)
    with pytest.raises(ValueError, match="x coordinate"):
        derivs._global_chiral_taylor_flint(2, ext, 3, z_of_u=z_of_x, u_symmetric=mp.mpf(0),
                                           chiral_norm=None, z_shift=None)
    with pytest.raises(ValueError, match="x coordinate"):
        derivs._global_chiral_series_evaluator(ext, 3, z_of_u=z_of_x, u_symmetric=mp.mpf(0),
                                               chiral_norm=None, z_shift=None)(2)


def test_x_exact_block_at_c_equal_one():
    """Zamolodchikov's block for c = 1 and external weights 1/16, where H = 1:

    F = (16 q)^h (z (1-z))^(-1/8) / theta_3(q) in the standard normalization.
    """
    ext = [Fraction(1, 16)] * 4

    def exact(u, h):
        q = mp.exp(-mp.pi * (1-u) / (1+u))
        t2, t3 = mp.jtheta(2, 0, q), mp.jtheta(3, 0, q)
        z = (t2/t3)**4
        return (16*q)**h * (z*(1-z))**(-mp.mpf(1)/8) / t3

    with mp.workdps(60):
        with merged_singular_evaluators():
            evaluate = derivs.chiral_x_series_evaluator(
                ext, 7, c=1, q_order=40, z_shift=Fraction(-1, 8), chiral_norm=1)
        for h in (mp.mpf(1)/3, mp.mpf("2.7")):
            _check(evaluate(h), mp.taylor(lambda u: exact(u, h), 0, 6), 40)


@pytest.mark.parametrize("c", ["1/2", "1", "25"])
@pytest.mark.parametrize("npoles", ["all", 14])
def test_x_table_at_singular_c(c, npoles):
    """There the poles are merged, and another sampler and pole scorer are used."""
    ext, n = (".13", ".21", ".27", ".11"), 6
    with mp.workdps(70):
        table = build_table_request(BlockRequest(
            operation="table", family="virasoro", basis="chiral_F", coordinate="x", h_ext=ext,
            central_charge=c, gap="1.3",
            policy=NumericalPolicy(precision=70, order=12, lambda_order=n-1, npoles=npoles),
        ))
        with merged_singular_evaluators():
            old = derivs.chiral_z_series_evaluator(ext, n, c=c, q_order=12)
        for h in map(mp.mpf, ("1.3", "2.35", "7.9")):
            _check([row[0] for row in table.evaluate("x", h)], _convert_to_x(old(h), "z"),
                   45 if npoles == "all" else 9)
