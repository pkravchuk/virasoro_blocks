"""The shift of the exponent of 1 - z in Virasoro chiral tables."""

import json
import re

import mpmath as mp
import pytest

from virasoro_blocks import derivs, polyderivs
from virasoro_blocks.__main__ import main
from virasoro_blocks.api import (
    BlockRequest, NumericalPolicy, RequestValidationError, build_table_request, validate_request,
)
from virasoro_blocks.coordinates import COORDINATES
from virasoro_blocks.point import point_block_table
from virasoro_blocks.polyderivs import build_numeric_sampler, interpolate_delta_table
from virasoro_blocks.qgate import gate_q_convergence, q_tail_report
from virasoro_blocks.recursion import F_block
from virasoro_blocks.regularization import _RegularizedNumericSampler
from virasoro_blocks.serialization import serialized_table_from_json
from virasoro_blocks.singularity import merged_singular_evaluators
from virasoro_blocks.table_backends import VirasoroBackendOptions, build_virasoro_table
from virasoro_blocks.writers import mathematica_filename

EXT = (".13", ".21", ".27", ".11")
SHIFT = "-.37"
CHIRAL = ("z", "y", "q", "x")


def _evaluator(coordinate, ext=EXT, n=7, **options):
    options = {"c": "1.7", "q_order": 12, **options}
    options = {k: mp.mpf(v) if k.endswith("shift") else v for k, v in options.items()}
    return getattr(derivs, f"chiral_{coordinate}_series_evaluator")(ext, n, **options)


def _times_factor(coeffs, coordinate, shift=SHIFT, center=None):
    """Multiply a Taylor series by that of (1 - z(u))^shift, from numerical differentiation."""
    spec = COORDINATES[coordinate]
    u0 = spec.u_symmetric() if center is None else spec.u_of_z(mp.mpf(center))
    factor = mp.taylor(lambda u: (1 - spec.z_of_u(u))**mp.mpf(shift), u0, len(coeffs)-1)
    return [mp.fsum(factor[k] * coeffs[m-k] for k in range(m+1)) for m in range(len(coeffs))]


def _check(actual, expected, digits):
    assert len(actual) == len(expected)
    for m, (a, b) in enumerate(zip(actual, expected)):
        assert abs(a-b) < mp.power(10, -digits) * max(1, abs(b)), (m, a, b)


@pytest.mark.parametrize("coordinate", CHIRAL)
def test_is_multiplication_by_a_power(coordinate):
    with mp.workdps(60):
        h = mp.mpf("2.35")
        for z_shift in ("0", "-.34"):
            # The order of the calls matters if a cache does not tell the shifts apart.
            plain = _evaluator(coordinate, z_shift=z_shift)(h)
            shifted = _evaluator(coordinate, z_shift=z_shift, one_minus_z_shift=SHIFT)(h)
            _check(shifted, _times_factor(plain, coordinate), 40)
            assert abs(shifted[1] - plain[1]) > mp.mpf("1e-6") * abs(plain[1])
            _check(_evaluator(coordinate, z_shift=z_shift)(h), plain, 55)
            _check(_evaluator(coordinate, z_shift=z_shift, one_minus_z_shift="0")(h), plain, 55)


@pytest.mark.parametrize("coordinate", CHIRAL)
def test_symbolic_table_and_sampler_off_center(coordinate):
    with mp.workdps(60):
        options = dict(c=mp.mpf("1.7"), q_order=12, chiral_norm=16, z_shift=mp.mpf("-.34"))
        h, z0, shift = mp.mpf("2.35"), mp.mpf(".36"), mp.mpf(SHIFT)
        ext = list(map(mp.mpf, EXT))
        build = getattr(polyderivs, f"F_{coordinate}_poly_table")
        for center in (None, z0):
            table = build(ext, 5, center=center, one_minus_z_shift=shift, **options)
            spec = COORDINATES[coordinate]
            u0 = spec.u_symmetric() if center is None else spec.u_of_z(center)
            # The block as a function of z, times the factor.
            expected = mp.taylor(lambda u: F_block(h, spec.z_of_u(u), ext, **options)
                                 * (1 - spec.z_of_u(u))**shift, u0, 5)
            _check([row[0] for row in table.evaluate(h)], expected, 30)
            sampler = build_numeric_sampler(
                coordinate, chiral=True, spinning=False, projected=False, h_externals=ext, hbar_externals=None,
                ell=0, m_max=5, n_max=0, center=center, one_minus_z_shift=shift, **options)
            _check([row[0] for row in sampler([h])[0][0]], expected, 30)


def test_block_is_the_same_for_permutations_that_preserve_the_cross_ratio():
    """In the symmetric frame, without reference to how the exponents are assigned."""
    h1, h2, h3, h4 = map(mp.mpf, EXT)
    orders = [(h1, h2, h3, h4), (h2, h1, h4, h3), (h3, h4, h1, h2), (h4, h3, h2, h1)]
    with mp.workdps(50):
        for coordinate in CHIRAL:
            blocks, plain = [], []
            for a, b, c, d in orders:
                symmetric = dict(z_shift=-(a+b+c+d)/2, one_minus_z_shift=(b+c-a-d)/2)
                blocks.append(_evaluator(coordinate, (a, b, c, d), **symmetric)(mp.mpf("1.9")))
                plain.append(_evaluator(coordinate, (a, b, c, d), z_shift=-(a+b+c+d)/2)(mp.mpf("1.9")))
            for other in blocks[1:]:
                _check(other, blocks[0], 40)
            assert abs(plain[1][1] - plain[0][1]) > mp.mpf("1e-6")


@pytest.mark.parametrize("c", ["1.7", "1/2", "25", "0.50000000000000000000000001"])
@pytest.mark.parametrize("npoles", ["all", 18])
@pytest.mark.parametrize("coordinate", ["z", "x"])
def test_tables(c, npoles, coordinate):
    """Exact and reduced tables at a generic, a singular and an almost singular central charge."""
    n = 6
    with mp.workdps(60):
        request = dict(operation="table", family="virasoro", basis="chiral_F", coordinate=coordinate, h_ext=EXT,
                       central_charge=c, z_shift="-.34", gap="1.3",
                       policy=NumericalPolicy(precision=60, order=12, lambda_order=n-1, npoles=npoles))
        plain = build_table_request(BlockRequest(**request))
        table = build_table_request(BlockRequest(one_minus_z_shift=SHIFT, **request))
        with merged_singular_evaluators():
            direct = _evaluator(coordinate, n=n, c=c, z_shift="-.34", one_minus_z_shift=SHIFT)
        for h in map(mp.mpf, ("1.3", "2.35", "7.9")):
            values = [row[0] for row in table.evaluate(coordinate, h)]
            digits = 40 if npoles == "all" else 9
            _check(values, direct(h), digits)
            _check(values, _times_factor([row[0] for row in plain.evaluate(coordinate, h)], coordinate), digits)


def test_poles_are_ranked_with_the_factor():
    """The symbolic and the numerical residues must be those of the same block."""
    with mp.workdps(70):
        ext = list(map(mp.mpf, EXT))
        # A large shift, to change the ranking.
        options = dict(c=mp.mpf("1.7"), q_order=12, chiral_norm=16, one_minus_z_shift=mp.mpf(9))
        exact = polyderivs.F_x_poly_table(ext, 6, **options)
        symbolic = interpolate_delta_table(exact, npoles=8, shift=1, pole_ranking="symbolic")
        skeleton = polyderivs.F_x_poly_table(ext, 6, skeleton=True, **options)
        skeleton.numeric_sampler = build_numeric_sampler(
            "x", chiral=True, spinning=False, projected=False, h_externals=ext, hbar_externals=None,
            ell=0, m_max=6, n_max=0, **options)
        numeric = interpolate_delta_table(skeleton, npoles=8, shift=1)
        _check(numeric.prefactor.poles, symbolic.prefactor.poles, 45)
        plain = interpolate_delta_table(
            polyderivs.F_x_poly_table(ext, 6, **{**options, "one_minus_z_shift": None}), npoles=8, shift=1)
        assert any(min(abs(p-q) for q in plain.prefactor.poles) > mp.mpf("1e-6") for p in symbolic.prefactor.poles)


@pytest.mark.parametrize("center", [None, ".4"])
@pytest.mark.parametrize("scorer", ["laurent", "pair"])
def test_singular_c_scorers_agree(scorer, center):
    with mp.workdps(50):
        ext = list(map(mp.mpf, EXT))
        options = dict(coordinate="x", chiral=True, spinning=False, projected=False, h_externals=ext,
                       hbar_externals=None, ell=0, m_max=3, n_max=0, b=None, q_order=8, chiral_norm=16,
                       center=None if center is None else mp.mpf(center))
        roots = polyderivs.F_x_poly_table(ext, 3, c=mp.mpf("25.000001"), q_order=8, skeleton=True).denominator_roots
        roots = sorted({mp.nint(mp.re(r)*4)/4 for r in roots})
        entries = [(m, 0) for m in range(4)]

        def parts(method, **shift):
            sampler = _RegularizedNumericSampler(c=mp.mpf(25), scorer_method=method, **shift, **options)
            return _flat(sampler._analytic_principal_parts(roots, entries, mp.exp(-mp.pi)))

        shift = dict(one_minus_z_shift=mp.mpf(SHIFT))
        merged, other, plain = parts("merged", **shift), parts(scorer, **shift), parts("merged")
        assert merged and len(merged) == len(other)
        assert all(abs(a-b) < mp.mpf("1e-15") * max(1, abs(a)) for a, b in zip(merged, other))
        assert any(abs(a-b) > mp.mpf("1e-6") * abs(a) for a, b in zip(merged, plain))


def _flat(value):
    if isinstance(value, dict):
        value = [value[k] for k in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _flat(v)]
    return [mp.mpmathify(value)] if isinstance(value, (int, mp.mpf, mp.mpc)) else []


def test_q_gate():
    """It estimates the error of the block with the factor, which is another one."""
    with mp.workdps(50):
        for center in (None, ".4", [".4", ".45"]):
            options = dict(c="1.7", h_externals=EXT, q_order=20, n_terms=6, coordinate="x", center=center)
            shift = dict(one_minus_z_shift=mp.mpf(SHIFT))
            plain, shifted = q_tail_report(**options), q_tail_report(**options, **shift)
            assert plain["status"] == shifted["status"] == "ok"
            assert abs(plain["digits"] - shifted["digits"]) > .05
            assert gate_q_convergence(**options, **shift)["digits"] == shifted["digits"]


@pytest.mark.parametrize("point", [True, False])
@pytest.mark.parametrize("center", [None, ".4"])
def test_command_line(point, center, tmp_path):
    args = ["point-table", "--exchange-h", "2.35"] if point else ["table", "--npoles", "all", "--gap", "1"]
    args += ["--family", "virasoro", "--basis", "chiral_F", "--central-charge", "1.7", "--h-ext", *EXT,
             "--coordinates", "x", "--lambda", "5", "--order", "8", "--precision", "50", "--format", "both"]
    if center:
        args += ["--center", f"z={center}"] if point else ["--z-center", center]

    def run(name, *more):
        main(args + ["-o", str(tmp_path/name), *more])
        return json.loads(next((tmp_path/name).glob("*.json")).read_text())

    plain, zero = run("plain"), run("zero", "--one-minus-z-shift", "0")
    shifted = run("shifted", "--one-minus-z-shift=-37/100")
    assert "one_minus_z_shift" not in plain and "one_minus_z_shift" not in zero
    assert plain["derivs"] == zero["derivs"]
    assert plain["q_truncation_digits"] == zero["q_truncation_digits"] != shifted["q_truncation_digits"]
    with mp.workdps(50):
        assert mp.mpf(shifted["one_minus_z_shift"]) == mp.mpf(SHIFT)
        tables = [serialized_table_from_json(doc).evaluate("x", mp.mpf("2.35")) for doc in (plain, shifted)]
        coeffs = [[row[0] for row in table] for table in tables]
        _check(coeffs[1], _times_factor(coeffs[0], "x", center=center), 35)
    for name, given in (("plain", False), ("zero", False), ("shifted", True)):
        (path,) = (tmp_path/name).glob("*.m")
        rule = re.search(r"oneMinusZShift -> (\S+?),?\n", path.read_text())
        assert (rule is not None) == given
        assert not given or mp.mpf(rule[1].split("`")[0]) == mp.mpf(SHIFT)
        if not point:
            assert ("-omzShift-0.37" in path.name) == given


@pytest.mark.parametrize("options", [
    dict(family="global", basis="global_chiral_F", coordinate="z"),
    dict(family="ns", basis="ns_chiral_F", coordinate="z"),
    dict(basis="scalar_G", coordinate="zzb"), dict(basis="ordered_B", coordinate="zzb"),
    dict(coordinate="zzb"), dict(basis="chiral_F", coordinate="z", operation="evaluate"),
])
def test_is_refused_for_other_blocks(options):
    with pytest.raises(RequestValidationError, match="one_minus_z_shift"):
        validate_request(BlockRequest(**{"operation": "table", "one_minus_z_shift": "1", **options}))


@pytest.mark.parametrize("flags", [
    ["--family", "virasoro", "--delta-ext", ".5", ".5", ".5", ".5", "--central-charge", "1.7", "--spin-ranges", "0"],
    ["--family", "global", "--basis", "global_scalar_G", "--delta-ext", ".5", ".5", ".5", ".5", "--spin-ranges", "0",
     "--npoles", "5"],
    ["--family", "ns", "--delta-ext", ".5", ".5", ".5", ".5", "--central-charge", "1.7", "--spin-ranges", "0"],
    ["--family", "virasoro", "--delta-ext", ".5", ".5", ".5", ".5", "--central-charge", "1.7",
     "--large-spin-lmin", "10", "--large-spin-twists", "1"],
    ["--surface", "torus", "--family", "torus-character", "--central-charge", "1.7", "--spin-ranges", "0"],
])
def test_command_line_refuses_other_blocks(flags, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["table", *flags, "--lambda", "3", "--precision", "50", "-o", str(tmp_path),
              "--one-minus-z-shift", "1"])
    # Without the usage, which names all options.
    error = capsys.readouterr().err.split("error:")[-1]
    assert "one-minus-z-shift" in error or "one_minus_z_shift" in error


def test_functions_below_the_requests_refuse_other_blocks():
    ext = [mp.mpf(".1")] * 4
    refused = pytest.raises(ValueError, match="one_minus_z_shift")
    options = dict(c=mp.mpf("1.7"), q_order=6, one_minus_z_shift=1)
    with refused:
        polyderivs.build_chiral_cache(("zzb",), ext, lambda_=2, **options)
    with refused:
        polyderivs.build_chiral_cache(("z",), ext, ext, lambda_=2, **options)
    for flags in (dict(spinning=False, projected=False), dict(spinning=True, projected=False)):
        with refused:
            build_numeric_sampler("zzb", chiral=False, h_externals=ext, hbar_externals=ext, ell=0, m_max=2, n_max=2,
                                  chiral_norm=16, **flags, **options)
    with refused:
        point_block_table(["zzb"], basis="scalar_G", ell=0, point_value=2, h_externals=ext, lam=2, **options)
    with refused:
        build_virasoro_table(
            BlockRequest(operation="table", family="virasoro", basis="scalar_G", coordinate="zzb", h_ext=tuple(ext),
                         central_charge="1.7", one_minus_z_shift=1,
                         policy=NumericalPolicy(precision=50, order=6, lambda_order=2, npoles=4)),
            spin=0, options=VirasoroBackendOptions(sample_via="symbolic"))
    for basis in ("scalar_G", "global_chiral_F"):
        with refused:
            mathematica_filename("z", c=1.7, h_ext=ext, hbar_ext=ext, spin=0, q_order=6, m_max=2, basis=basis,
                                 one_minus_z_shift=1)
