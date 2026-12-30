# Examples

The bootstrap examples below need SDPB. The [chiral derivative benchmark](#chiral-derivative-benchmark)
uses only the block engine. For the bootstrap examples see [Requirements](../README.md#requirements).  Docker with
`bootstrapcollaboration/sdpb:master` works out of the box, and
`VB_SDPB_MODE` selects Apptainer or a native build
([cluster guide](../docs/CLUSTER.md#pointing-at-your-sdpb)).  Start with the
[walkthrough in the README](../README.md#a-first-bound).

Four of the scripts bound four-point functions of identical scalars with
`Delta_phi = 1/8`.  They use derivative order `Lambda = 7`, fixed spins 0 to
10, and large-spin towers starting at spin 12. The fifth works on the torus
partition function.

| script | what it computes | runtime |
|---|---|---|
| `feasibility_scalar_gap.py [GAP] [SPINS]` | one allowed/excluded verdict for a scalar gap at `c = 32`, read from SDPB's status | 10 s |
| `feasibility_scalar_gap_certified.py [GAP] [SPINS]` | the same, and an exclusion is certified on exact blocks with 8 extra spins and 2 extra twists | 10 s (allowed, the default `GAP = 1`); 35 s for an excluded gap such as `2` |
| `scalar_gap_binary_search.py [LO] [HI] [TOL] [SPINS]` | the scalar-gap bound by bisection, reusing one block build for every probe | 2 min (8 probes) |
| `ope_max_scalar.py [DELTA_STAR] [C] [SPINS]` | an upper bound on the squared OPE coefficient of the scalar at the bottom of the spin-0 continuum, by optimization | 1 min |
| `modular_gap_bound_vs_c.py [--lambda N] [--c C ...] ...` | the modular-bootstrap bound on the gap, `Lambda = 11`, spins 0 to 20, by bisection at each `c` | 2.5 min per `c`; the default four values take about 10 min |

Runtimes are wall-clock times measured on a busy 8-core laptop with Docker
SDPB on one MPI rank.  With the defaults, the scripts print:

- `feasibility_scalar_gap.py`: `SDPB status: primal_feasible`,
  `-> ALLOWED (primal feasible)`.
- `feasibility_scalar_gap_certified.py 2.0`: `-> EXCLUDED (dual feasible,
  CERTIFIED on exact blocks +8 extra spins, +2 extra twists)`.
- `scalar_gap_binary_search.py`: `-> Delta*(0) in [0.96875, 1.0078125]` (at `c = 4`).
- `ope_max_scalar.py`: `SDPB status: optimal`, `-> max OPE^2 bound = 2.7323205`
  (at `c = 4`, `Delta* = 0.8`).  The bound is on the coefficient `p` of the
  library's scalar block, which is `16^Delta* lambda^2` in terms of the squared
  OPE coefficient `lambda^2` of the standard normalization
  ([block normalization](../docs/CLI.md#--chiral-norm-n)).  The script prints
  that conversion on the next line, `standard lambda^2 <= 0.29732789`.
- `modular_gap_bound_vs_c.py --c 8`: `c=     8: Delta_1 <= 1.5473796`.  The
  E8 lattice theory has gap 1 at `c = 8`, so no bound can fall below 1.

Output goes under `artifacts/` in the working directory:
`artifacts/experiments/<date>/...` for the four-point scripts, and
`artifacts/runs/<timestamp>-modular_gap_bound_l<Lambda>/` for the modular one
(or `--out DIR`).  Set `VB_EXPERIMENT_ROOT` or `VB_ARTIFACT_ROOT` to move it.
Each probe directory holds the manifest, the block tables, the SDPB input, and
the solver output, as described in the
[walkthrough](../README.md#3-reading-the-result).

The four-point scripts parse their arguments positionally.  `SPINS` is a
comma-separated list of even spins (`0,2,4,6,8,10`). The SDPB options are defined at
the top of each script as one dictionary keyed by SDPB flag.

## Block-table samples

[block_samples/](block_samples/) holds small committed tables for representative
sphere and torus bases, as references for the JSON and Mathematica formats. The
[CLI reference](../docs/CLI.md#json-table-schema) documents the JSON keys.

## Chiral derivative benchmark

Run `PYTHONPATH=src python examples/benchmark_chiral_x.py` from the checkout.
It uses the mixed T1 boundary block with external weights in the order
`1, 2, 2, 1`, including the kinematic prefactor and the weight `16^(-h)`.
It samples 241 exchanged weights from 5 to 65 in steps of 1/4.
Each coordinate selects poles separately with `contribution_optimal`.
All derivatives of a given table share the same interpolation nodes.

For a common comparison, the script converts each result to Taylor
coefficients in X by reverting the elliptic-integral series for X(z).
For each derivative it divides the largest absolute error on the grid
by that derivative's largest absolute reference value. The table below
gives minus the base-10 logarithm of the worst such ratio. The reference
is direct X evaluation at the same nome cutoff 80 with 50 extra digits.
These are sampled errors in a single block, before applying a functional.

| Maximum derivative | Coordinate | Direct time (s) | 24 poles (digits) | 48 poles | 72 poles |
|---:|:---:|---:|---:|---:|---:|
| 31 | z | 0.757 | 25.0 | 40.2 | 51.8 |
| 31 | y | 0.787 | 25.7 | 40.2 | 52.0 |
| 31 | q | 0.779 | 22.5 | 37.2 | 48.9 |
| 31 | X | 0.775 | 25.7 | 40.2 | 52.0 |
| 55 | z | 0.920 | 24.8 | 37.1 | 47.8 |
| 55 | y | 0.952 | 24.8 | 37.4 | 50.8 |
| 55 | q | 0.889 | 20.0 | 31.8 | 46.4 |
| 55 | X | 0.955 | 24.8 | 37.4 | 50.8 |

Direct times are medians of three passes over the grid after setup on
an Intel Core Ultra 7 265HX, with Python 3.14, mpmath 1.3.0, python-flint
0.9.0 and 170 decimal digits. Conversion time is excluded. The script
also prints the budgets in ascending order, each with the time
to build that interpolant, its accuracy and the actual retained count.
The later builds can reuse cached pole data.

At fixed cutoff the direct results agreed to about 170 digits. Increasing
the nome cutoff from 80 to 104 changed the direct X result at the level of
60.5 digits for order 31 and 44.8 digits for order 55 in the same metric.
At order 55 the 72-pole interpolation error is already below this change.

The script also compares the two interpolation modes for X at order 31
with the same 48 poles. Shared nodes give 40.2 digits on the weighted grid
and the default degree-matched nodes give 30.1. This metric can hide a sign
error where the weighted block is small. At h = 38, beyond the last shared
node (h ≈ 32.86), the direct weighted block value is +6.501103e-51.
The shared fit gives -2.853104e-50 and the degree-matched fit gives
+6.502095e-51. For the zeroth derivative, sharing nodes raises the numerator
degree from 48 to 79 while the denominator degree stays at 48.
