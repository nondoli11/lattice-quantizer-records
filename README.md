# Lattice Quantizer Records (d = 17..47)

Exact rational lattice certificates and standalone verification software for
improved lattice quantizers in 30 dimensions:

- **15 direct constructions** in dimensions `d = 17..23` (dual laminated
  sections of the Leech lattice `Lambda_24`, extending the dual-laminated
  approach used for `Lambda_15*` in `d = 15` by [APA25]) and `d = 25..32` (an
  index-2 half-split gluing in `d = 25`, a `(1/4)`-Leech coset gluing in
  `d = 27`, and six all-deep-hole coset gluings in `d = 26, 28..32`). All 15
  direct lattices improve upon all open-access published and preprint
  normalized second moment (NSM) records (and implicit optimal products) and
  fall strictly below the Torquato generic quantizer upper bound `U_d` (and
  hence also Zador's 1982 existence upper bound), established at `> 6 sigma`
  (statistical).
- **2 reference benchmarks** in `d = 24` (`Lambda_24`, confirming the exact
  value recently reported in an unrefereed deposit [McC26]) and `d = 32`
  (`(1/2) BW_32`, showing that the 32-dimensional extremal even unimodular
  Barnes-Wall lattice remains strictly above `U_32`, whereas the 256-coset
  deep-hole glued lattice `L32_E8_256_T4_B` falls well below both
  `(1/2) BW_32` and `U_32`).
- **15 optimal product bounds** in dimensions `d = 33..47` obtained via
  Agrell and Allen's Theorem 4 [AA23] using only exact analytical classical
  lattices in `d = 1..12` together with our independently verified `d = 17..32`
  lattices.

Every lattice in this repository is defined purely by exact rational and
integer algebraic certificates (zero floating-point parameters in any lattice
definition). All algebraic identities (Golay code weight distribution, Leech
unimodularity, `SL_d(Z)` unimodular equivalences, finite abelian glue subgroup
closure, integer Hermite normal form indices, rational Gram matrices,
determinants, Sylvester positive definiteness, and the `H_32 / sqrt(32)`
Hadamard isometry from `(1/2) BW_32` to the Leech-type construction from
`RM(2,5)`) are proved from first principles in exact arbitrary-precision
arithmetic. Every numerical NSM estimate tabulated below is directly
reproducible by running `python3 verify.py --full` inside this repository.

---

## Statistical Methodology and Scope of Claims

We distinguish strictly between exact algebraic statements and statistical
Monte Carlo estimates:

1. **Exact algebraic properties (zero approximation):** Every Gram matrix `G`,
   integer HNF basis, unimodular change-of-basis matrix `U in SL_d(Z)`, glue
   subgroup closure, index `|G|`, determinant `det(G)`, and exact minimum-distance
   CVP decoding is proved algebraically or cross-checked against an independent
   exact reference decoder (80-bit `long double` Schnorr-Euchner CVP in
   `d = 17..23`; full `d`-dimensional LLL + Schnorr-Euchner CVP on raw `B_L` in
   `d = 24..32`; and `H_32`-rotated `RM(2,5)` codeword decoding for
   `(1/2) BW_32`) with maximum squared-distance discrepancy `<= 2.7e-14` and
   zero mismatches.
2. **Statistical NSM estimates:** For a lattice `L subset R^d` of covolume
   `V(L) = sqrt(det(G))`, the normalized second moment is
   `G(L) = E[||X - Q_L(X)||^2] / (d * V(L)^(2/d))` for `X` uniform over a
   fundamental region of `L`. Exact Voronoi integration has not been carried
   out for the lattices introduced here (though exact integration for the
   highly symmetric Leech lattice `Lambda_24` was recently reported in an
   unrefereed deposit [McC26]). All NSM values reported here are unbiased Monte
   Carlo estimates computed over `K = 64` independent `mt19937_64` batches with
   conservative standard error `SE_cons = max(SE_iid, SE_batch)`. All
   comparisons against prior baselines and theoretical upper bounds are
   established at `> 6 sigma` (statistical) using conservative intervals
   `G_hat + 6 * SE_cons`.
3. **Bounds terminology:** Following [AA23] Table I, "C-S Lower (conj.)"
   denotes the Conway-Sloane conjectured lower bound [CS85], and "Torquato
   `U_d`" denotes the Torquato [Tor10] / Allen [All22] generic upper bound for
   arbitrary (not necessarily lattice) quantizers; [AA23] lists both columns as
   conjectured lower and upper bounds for optimal lattice quantizers.
4. **Paywalled `[KY10]` scope note:** Kudryashov and Yurkov [KY10] evaluated
   tail-biting convolutional-code lattices in `d = 12, 16, 20, 24, 32, 48, 96`.
   Their `d = 20` value (`0.06769`) is widely cited in open-access surveys
   ([LWLC22], [ZCLY25]); their paywalled table values for `d = 24, 32, 48` were
   not accessible in open-access sources. Indirect evidence indicates those
   entries do not beat `Lambda_24` in `d = 24` or our `d = 32` value `0.06510`
   ([LWLC22] cites [KY10] while retaining `Lambda_24` in `d = 24`, and no
   subsequent Agrell/Allen table lists a [KY10] record in `d = 32`), so our
   `d = 32` (and derived `d = 33..44`) novelty claims are scoped against all
   open-access and publicly tabulated literature through December 2026.

---

## Summary of Results

### 1. Dimensions d = 17..23: Dual Laminated Leech Sections

For `d = 17..23`, let `V_d subset sqrt(2) * E_8 subset Lambda_24` follow the
nested root-sublattice chain `E_7 > E_6 > D_5 > D_4 > A_3 > A_2 > A_1` inside
an octad copy of `sqrt(2) * E_8` in `Lambda_24`. The primal laminated section
is `Lambda_d = Lambda_24 cap V_d^perp`, and its dual `Lambda_d^*` is the
orthogonal projection of `Lambda_24` onto `V_d^perp`.

For `d = 17, 18, 19`, let `W_d = span(E_8) cap V_d^perp` be the
`(d - 16)`-dimensional orthogonal complement of `Lambda_16` inside `V_d^perp`.
Our scaling convention scales the **primal** `W_d`-components by an exact
rational factor `h`, which is equivalent to scaling the **dual** `W_d`-components
by `1/h`: `G_dual(h) = G_dual + (1/h^2 - 1) P_W` with exact determinant
`det(G_dual(h)) = det(Lambda_d)^(-1) * h^(-2*(d - 16))`. Along this
one-parameter `h` family, `h = 23/25` provides a statistically confirmed NSM
improvement over unscaled `h = 1` in `d = 17`, whereas in `d = 18` (`193/200`)
and `d = 19` (`49/50`) the NSM difference relative to `h = 1` is within Monte
Carlo noise (both scaled and unscaled duals beat [ZCLY25] by `> 30 sigma`).
For `d = 20..23`, unscaled `h = 1` is optimal within this one-parameter `h`
family and carries an exact integer primal inverse `M_int * G_primal = D * I_d`.

All `d = 17..23` NSM estimates below are reproduced by the standalone C++17
exact Schnorr-Euchner verifier [`verify_laminated_17_23.cpp`](verify_laminated_17_23.cpp)
with `4,096/4,096` exact integer-vector matches against 80-bit `long double`
CVP per dimension (`max |d^2_f64 - d^2_ld| <= 4.44e-15`).

| d | Lattice (`lattices/d*.json`) | Orth. Root `V_d` | Primal `h` | Exact `det(G)` | Reproducible CPU `G_hat +/- SE_cons` (`N`) | Prior SOTA | Margin (`z`-score) | Torquato `U_d` | C-S Lower (conj.) |
|---:|---|---|---:|---|---:|---:|---|---:|---:|
| 17 | [`Lambda17_dual_h23_25`](lattices/d17.json) | `E_7` | `23/25` | `625/135424` | `0.06812097 +/- 1.91e-06` (20,971,520) | `0.0682308` [ZCLY25] | `+0.000110` (`57.6 sigma`) | `0.069887` | `0.067271` |
| 18 | [`Lambda18_dual_h193_200`](lattices/d18.json) | `E_6` | `193/200` | `25000000/4162464003` | `0.06785768 +/- 2.00e-06` (16,777,216) | `0.0680000` [ZCLY25] | `+0.000142` (`71.1 sigma`) | `0.069403` | `0.066979` |
| 19 | [`Lambda19_dual_h49_50`](lattices/d19.json) | `D_5` | `49/50` | `244140625/27682574402` | `0.06758648 +/- 2.92e-06` (8,388,608) | `0.0678442` [ZCLY25] | `+0.000258` (`88.3 sigma`) | `0.068959` | `0.066709` |
| 20 | [`Lambda20_dual_exact`](lattices/d20.json) | `D_4` | `1` | `1/64` | `0.06725803 +/- 3.61e-06` (4,194,304) | `0.0676900` [KY10] | `+0.000432` (`119.6 sigma`) | `0.068548` | `0.066457` |
| 21 | [`Lambda21_dual_exact`](lattices/d21.json) | `A_3` | `1` | `1/32` | `0.06696578 +/- 5.15e-06` (2,097,152) | `0.0677709` [ZCLY25] | `+0.000805` (`156.3 sigma`) | `0.068173` | `0.066224` |
| 22 | [`Lambda22_dual_exact`](lattices/d22.json) | `A_2` | `1` | `1/12` | `0.06660441 +/- 4.59e-06` (2,097,152) | `0.0671777` [ZCLY25] | `+0.000573` (`124.8 sigma`) | `0.067826` | `0.066005` |
| 23 | [`Lambda23_dual_exact`](lattices/d23.json) | `A_1` | `1` | `1/4` | `0.06622175 +/- 6.13e-06` (1,048,576) | `0.067810` (*) | `+0.001588` (`259.2 sigma`) | `0.067506` | `0.065800` |

(*) In `d = 23`, the best implicit prior via [AA23] Theorem 4 is the optimal
product of the [ZCLY25] `d = 22` lattice with `Z` (`0.067810`, margin
`+0.001588`, `259.2 sigma`). Against the best explicitly tabulated prior
`0.069120` [LWLC22], the margin is `+0.002898` (`473.0 sigma`).

### 2. Dimensions d = 24..32: Leech Reference, Glued Leech Extensions, and BW_32 Benchmark

For `d = 25`, `L25_halfsplit_s3_5` is the index-2 half-split gluing
`(Lambda_24^(even) x (6/5) Z) U (Lambda_24^(odd) x (3/5 + (6/5) Z))` with exact
determinant `det(G) = 36/25` (the dual of an order-2 deep-hole gluing of
`Lambda_24` with `Z`). For `d = 26..32`, each lattice is an exact finite-index
coset gluing `Lambda_24 +_G (h * M_k)` of order `|G| in {9, 16, 32, 64, 256}`
with exact rational height `h = p/q` and exact rational component Gram matrix
`G_M`. In `d = 26, 28, 29, 30, 31, 32`, every nonzero Leech glue class lies at
the exact deep-hole squared distance `2`; in `d = 27`, `L27_D3star_16` is a
`(1/4)`-Leech coset gluing with `7/15` nonzero glue classes at squared distance
`2` and `8/15` at squared distance `1.75`.

Every certificate in `d = 24..32` was cross-checked on `240/240` uniform random
points between the structured MOG hexacode coset decoder and an independent
full `d`-dimensional LLL + Schnorr-Euchner CVP solver operating directly on the
reconstructed `d x d` basis `B_L` (`max |d^2_coset - d^2_SE| <= 2.66e-14`, zero
mismatches). All numbers below are reproduced by `python3 verify.py --full`
(`K = 64` independent `mt19937_64` batches).

| d | Lattice (Certificate) | `|G|` | `h` | Reproducible CPU `G_hat +/- SE_cons` (`N`) | Prior SOTA | CPU Margin vs SOTA | Torquato `U_d` | CPU Margin vs `U_d` |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 24 (ref) | [`Lambda_24`](lattices/ref_d24_Lambda24.json) | 1 | `1` | `0.06575830 +/- 6.68e-06` (1,048,576) | `0.065752384` [McC26] | ref (`+0.89 sigma`) | `0.067209` | `+0.001450` (`217.3 sigma`) |
| 25 | [`L25_halfsplit_s3_5`](lattices/d25.json) | 2 | `3/5` | `0.06577709 +/- 1.48e-06` (16,777,216) | `0.06640` [AA23] (**) | `+0.000623` (`420.9 sigma`) | `0.066940` | `+0.001163` (`785.6 sigma`) |
| 26 | [`L26_A2_9_F3x2`](lattices/d26.json) | 9 | `29/50` | `0.06576032 +/- 5.55e-06` (1,048,576) | `0.06678` [AA23] (**) | `+0.001020` (`183.8 sigma`) | `0.066685` | `+0.000925` (`166.7 sigma`) |
| 27 | [`L27_D3star_16`](lattices/d27.json) | 16 | `85/89` | `0.06569375 +/- 6.10e-06` (1,048,576) | `0.06708` [AA23] (**) | `+0.001386` (`227.1 sigma`) | `0.066446` | `+0.000752` (`123.3 sigma`) |
| 28 | [`L28_D4_16_eint`](lattices/d28.json) | 16 | `20/31` | `0.06559139 +/- 5.29e-06` (1,048,576) | `0.06722` [AA23] (**) | `+0.001629` (`307.9 sigma`) | `0.066222` | `+0.000631` (`119.3 sigma`) |
| 29 | [`L29_D5star_32`](lattices/d29.json) | 32 | `7/8` | `0.06549503 +/- 5.62e-06` (1,048,576) | `0.06737` [AA23] (**) | `+0.001875` (`333.5 sigma`) | `0.066012` | `+0.000517` (`92.0 sigma`) |
| 30 | [`L30_E6star_64`](lattices/d30.json) | 64 | `75/89` | `0.06536033 +/- 5.00e-06` (1,048,576) | `0.06738` [AA23] (**) | `+0.002020` (`403.6 sigma`) | `0.065814` | `+0.000454` (`90.8 sigma`) |
| 31 | [`L31_2E7star_E7_64`](lattices/d31.json) | 64 | `61/83` | `0.06526796 +/- 5.08e-06` (1,048,576) | `0.06736` [AA23] (**) | `+0.002092` (`411.8 sigma`) | `0.065628` | `+0.000360` (`70.9 sigma`) |
| 32 | [`L32_E8_256_T4_B`](lattices/d32.json) | 256 | `73/93` | `0.06509801 +/- 4.73e-06` (1,048,576) | `0.06710` [LMKA22] (***) | `+0.002002` (`423.6 sigma`) | `0.065452` | `+0.000354` (`75.0 sigma`) |
| 32 (ref) | [`BW32_half`](lattices/ref_d32_BW32.json) | -- | -- | `0.06555298 +/- 5.15e-06` (1,048,576) | `0.06710` [LMKA22] (***) | `+0.001547` (`300.5 sigma`) | `0.065452` | `-0.000101` (above `U_32`) |

(**) Substituting the exact Leech value `0.065752384` [McC26] into the [AA23]
Theorem 4 product priors for `d = 25..31` lowers those implicit baselines by
about `1.5e-5` (to `0.066379, 0.066764, 0.067064, 0.067203, 0.067358, 0.067369,
0.067348`); all margins in `d = 25..31` remain `> 180 sigma` on CPU.

(***) In `d = 32`, [LMKA22] Table II publishes a 32-dimensional lattice `L32`
with `G = 0.0671` (note that its reported shaping gain `0.935 dB` corresponds
to `G = 0.06719`), improving slightly on [AA23] Table I (`0.06720`). The
[LMKA22] online supplement also notes an unpublished `RM(1,5)` Construction B
estimate `G = 0.0669`; `L32_E8_256_T4_B` improves on `0.0669` by `+0.001802`
(`381.3 sigma` on CPU). See the scope note above regarding [KY10].

**32-Dimensional Extremal Even Unimodular Benchmark Note:** The certificate
[`lattices/ref_d32_BW32.json`](lattices/ref_d32_BW32.json) gives the exact
3-level Barnes-Wall construction `(1/2) BW_32 = (1/2)(RM(1,5) + 2*RM(3,5) + 4*Z^32)`,
proved algebraically isometric via `(1/sqrt(32)) H_32` to the Leech-type
construction `(1/(2*sqrt(2))) * {p*1 + 2*c + 4*w : c in RM(2,5), sum(w) even}`.
Cross-checking our 64-coset syndrome DP decoder against an independent
`H_32`-rotated `RM(2,5)` 4-block decoder yields `max |d^2_diff| = 1.78e-15` and
exact integer basis membership (`max |v * B^-1 - Z| = 0`). The CPU estimate
`0.06555298 +/- 5.15e-6` places `(1/2) BW_32` strictly above Torquato's upper
bound `U_32 = 0.065452387` (and Zador's 1982 upper bound `0.065452432`),
whereas `L32_E8_256_T4_B` improves upon `(1/2) BW_32` by `-0.000455` and falls
below `U_32` by `-0.000354`.

### 3. Dimensions d = 33..47: Exact Agrell-Allen Theorem 4 Product Cascade

By Theorem 4 of Agrell and Allen [AA23], the optimally scaled Cartesian product
`L_a x_opt L_b` of lattices in dimensions `a` and `b` has exact NSM
`G(L_a x_opt L_b) = G(L_a)^(a/(a+b)) * G(L_b)^(b/(a+b))`. Restricting strictly
to exact analytical classical lattices in `d = 1..12` (`Z`, `A_2`, `A_3*`,
`D_4`, `D_5*`, `E_6*`, `E_7*`, `E_8`, `AE_9`, `D_10+`, `A_11^3`, `K_12`) and
our reproducible CPU estimates in `d = 17..32`,
[`verify_cascade.py`](verify_cascade.py) deterministically verifies
improvements in all 15 dimensions `d = 33..47`. Every bound strictly beats both
[AA23] Table I and the implicit 2026 multi-factor product baseline built from
all prior reported lattices in `d = 1..32` (including [APA24] glued `D_6 x D_6`
in `d = 12`, [PAA26] in `d = 13, 14`, [APA25] `Lambda_15*` in `d = 15`,
[PAA23] `Lambda_16` in `d = 16`, [ZCLY25] in `d = 17..22`, [McC26] exact
`Lambda_24` in `d = 24`, and [LMKA22] `L32` in `d = 32`), even at the
conservative `+6 sigma` upper-bound box of every Monte Carlo factor.

| d | Optimal Product (`L_a x_opt L_b`) | Point `G_prod` | Conservative `+6 sigma` Box | Table I [AA23] | Margin vs [AA23] (`+6 sigma`) | Implicit 2026 Prior | Margin vs 2026 (`+6 sigma`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 33 | `L32_E8_256_T4_B x_opt Z` | `0.06558700` | `0.06561470` | `0.06732` | `+0.001705` | `0.067304` | `+0.001689` |
| 34 | `L32_E8_256_T4_B x_opt A_2` | `0.06590123` | `0.06592825` | `0.06722` | `+0.001292` | `0.067202` | `+0.001274` |
| 35 | `L32_E8_256_T4_B x_opt A_3*` | `0.06615413` | `0.06618047` | `0.06720` | `+0.001020` | `0.067187` | `+0.001006` |
| 36 | `L32_E8_256_T4_B x_opt D_4` | `0.06628587` | `0.06631153` | `0.06718` | `+0.000868` | `0.067149` | `+0.000837` |
| 37 | `L32_E8_256_T4_B x_opt D_5*` | `0.06643012` | `0.06645514` | `0.06757` | `+0.001115` | `0.067112` | `+0.000657` |
| 38 | `L32_E8_256_T4_B x_opt E_6*` | `0.06646335` | `0.06648772` | `0.06781` | `+0.001322` | `0.067024` | `+0.000536` |
| 39 | `L32_E8_256_T4_B x_opt E_7*` | `0.06646950` | `0.06649325` | `0.06799` | `+0.001497` | `0.066935` | `+0.000442` |
| 40 | `L32_E8_256_T4_B x_opt E_8` | `0.06636457` | `0.06638770` | `0.06677` | `+0.000382` | `0.066759` | `+0.000371` |
| 41 | `L32_E8_256_T4_B x_opt AE_9` | `0.06647733` | `0.06649993` | `0.06713` | `+0.000630` | `0.066769` | `+0.000269` |
| 42 | `L32_E8_256_T4_B x_opt D_10+` | `0.06641561` | `0.06643765` | `0.06736` | `+0.000922` | `0.066706` | `+0.000269` |
| 43 | `L32_E8_256_T4_B x_opt A_11^3` | `0.06642141` | `0.06644294` | `0.06753` | `+0.001087` | `0.066669` | `+0.000226` |
| 44 | `L32_E8_256_T4_B x_opt K_12` | `0.06642454` | `0.06644558` | `0.06761` | `+0.001164` | `0.066626` | `+0.000181` |
| 45 | `Lambda_24 x_opt Lambda21_dual_exact` | `0.06631905` | `0.06635488` | `0.06770` | `+0.001345` | `0.066687` | `+0.000332` |
| 46 | `Lambda_24 x_opt Lambda22_dual_exact` | `0.06616161` | `0.06619573` | `0.06770` | `+0.001504` | `0.066430` | `+0.000235` |
| 47 | `Lambda_24 x_opt Lambda23_dual_exact` | `0.06598469` | `0.06602314` | `0.06768` | `+0.001657` | `0.066751` | `+0.000728` |

---

## Independent Verification

Requirements: Python 3.8+ (standard library only) and a C++17 compiler with
OpenMP (`g++` or `clang++`). Zero external packages are required.

```bash
# 1. Integrity check of all repository files
sha256sum -c SHA256SUMS

# 2. Exact zero-float algebraic proofs (all 17 certificates) + d=33..47 cascade (~2 s)
python3 verify.py --algebra-only

# 3. Positive controls (D_4, E_8, BW_16, Lambda_24), full-basis SE-CVP and
#    H_32-isometry cross-checks, cascade check, and 19 adversarial tamper controls (~10 s)
python3 verify.py --selftest --threads 4

# 4. End-to-end verification of all 17 lattices + d=33..47 cascade (< 60 s)
python3 verify.py --quick --threads 4

# 5. Full production CPU verification reproducing all tabulated estimates
python3 verify.py --full --threads 4
```

---

## Repository Contents

- [`lattices/d17.json`](lattices/d17.json) .. [`lattices/d23.json`](lattices/d23.json):
  Exact rational Gram matrices `M_int / D`, `SL_d(Z)` unimodular equivalence
  certificates, and exact integer primal inverses (`d = 20..23`) for `d = 17..23`.
- [`lattices/ref_d24_Lambda24.json`](lattices/ref_d24_Lambda24.json):
  Exact MOG hexacode `sqrt(8)*Lambda_24` integer basis and Gram matrix (`det = 1`).
- [`lattices/d25.json`](lattices/d25.json):
  Exact rational certificate for the index-2 half-split Leech lattice
  `L25_halfsplit_s3_5` (`s = 3/5`, `det = 36/25`).
- [`lattices/d26.json`](lattices/d26.json) .. [`lattices/d32.json`](lattices/d32.json):
  Exact rational coset-gluing certificates (`G_M_exact`, integer glue subgroup
  coordinates, exact integer HNF `H_int_rows`, exact `gram_exact`, and exact
  `det_gram_exact`).
- [`lattices/ref_d32_BW32.json`](lattices/ref_d32_BW32.json):
  Exact integer basis `RM(1,5) + 2*RM(3,5) + 4*Z^32` and Gram matrix for
  `(1/2) BW_32` (`det = 1`).
- [`verify_exact_algebra.py`](verify_exact_algebra.py):
  Zero-floating-point Python 3 verifier for all 17 lattice certificates.
- [`verify_laminated_17_23.cpp`](verify_laminated_17_23.cpp):
  Standalone C++17 FP64 / 80-bit `long double` exact Schnorr-Euchner CVP
  verifier for `d = 17..23` and canonical calibration lattices (`D_4`, `E_8`, `BW_16`).
- [`verify_glued_24_32.cpp`](verify_glued_24_32.cpp):
  Standalone C++17 verifier for `d = 24..32` combining exact MOG hexacode
  coset/half-split CVP with independent full `d`-dimensional LLL + Schnorr-Euchner
  cross-checks.
- [`verify_bw32.cpp`](verify_bw32.cpp):
  Standalone C++17 verifier for `(1/2) BW_32` cross-checking 64-coset syndrome
  DP against independent `H_32`-rotated `RM(2,5)` codeword decoding.
- [`verify_cascade.py`](verify_cascade.py):
  Deterministic verifier for the `d = 33..47` Agrell-Allen Theorem 4 product
  cascade.
- [`verify.py`](verify.py):
  Unified command-line driver for `--algebra-only`, `--selftest`, `--quick`,
  and `--full`.
- [`results.json`](results.json):
  Unified machine-readable summary covering `d = 17..47` and reference
  benchmarks.
- [`SHA256SUMS`](SHA256SUMS) and [`LICENSE`](LICENSE) (MIT).

---

## References

- **[AA23]** E. Agrell and B. Allen, "On the Best Lattice Quantizers,"
  *IEEE Trans. Inform. Theory*, vol. 69, no. 12, pp. 7650-7658, Dec. 2023
  (arXiv:2202.09605).
- **[APA24]** E. Agrell, D. Pook-Kolb, and B. Allen, "Glued Lattices Are Better
  Quantizers Than K_12," *IEEE Trans. Inform. Theory*, vol. 70, no. 11,
  pp. 8414-8418, Nov. 2024.
- **[APA25]** E. Agrell, D. Pook-Kolb, and B. Allen, "Optimization and
  Identification of Lattice Quantizers," *IEEE Trans. Inform. Theory*, vol. 71,
  no. 8, pp. 6490-6501, Aug. 2025 (DOI: 10.1109/TIT.2025.3565218;
  arXiv:2401.01799).
- **[All22]** B. Allen, "Performance of Random Template Banks,"
  *Phys. Rev. D*, vol. 105, no. 10, 102003, May 2022 (Note 31).
- **[CS82]** J. H. Conway and N. J. A. Sloane, "Laminated Lattices,"
  *Annals of Mathematics*, vol. 116, no. 3, pp. 593-620, Nov. 1982.
- **[CS84]** J. H. Conway and N. J. A. Sloane, "On the Voronoi Regions of
  Certain Lattices," *SIAM J. Alg. Disc. Meth.*, vol. 5, no. 3, pp. 294-305,
  Sept. 1984.
- **[CS85]** J. H. Conway and N. J. A. Sloane, "A Lower Bound on the Average
  Error of Vector Quantizers," *IEEE Trans. Inform. Theory*, vol. IT-31, no. 1,
  pp. 106-109, Jan. 1985.
- **[CS99]** J. H. Conway and N. J. A. Sloane, *Sphere Packings, Lattices and
  Groups*, 3rd ed., Springer, New York, 1999.
- **[KY10]** B. D. Kudryashov and K. V. Yurkov, "Near-optimum low-complexity
  lattice quantization," *Proc. IEEE Int. Symp. Inform. Theory (ISIT)*,
  pp. 1032-1036, June 2010 (DOI: 10.1109/ISIT.2010.5513730).
- **[LMKA22]** S. Li, A. Mirani, M. Karlsson, and E. Agrell, "Low-Complexity
  Voronoi Shaping for the Gaussian Channel," *IEEE Trans. Commun.*, vol. 70,
  no. 2, pp. 865-873, Feb. 2022 (DOI: 10.1109/TCOMM.2021.3130286;
  arXiv:2106.03262), and online supplement (`https://codes.se/supplements`).
- **[LWLC22]** S. Lyu, Z. Wang, C. Ling, and H. Chen, "Better Lattice
  Quantizers Constructed From Complex Integers," *IEEE Trans. Commun.*,
  vol. 70, no. 12, pp. 7932-7940, Dec. 2022 (arXiv:2204.01105).
- **[McC26]** J. McCullough, "The radial moments of the Voronoi cell of the
  Leech lattice," Zenodo, Oct. 2026 (DOI: 10.5281/zenodo.23324991, unrefereed).
- **[PAA23]** D. Pook-Kolb, E. Agrell, and B. Allen, "The Voronoi Region of the
  Barnes-Wall Lattice Lambda_16," *IEEE J. Select. Areas Inform. Theory*,
  vol. 4, pp. 16-23, 2023.
- **[PAA26]** D. Pook-Kolb, E. Agrell, and B. Allen, "Parametric Lattices Are
  Better Quantizers in Dimensions 13 and 14," *IEEE Trans. Inform. Theory*,
  vol. 72, no. 11, pp. 8909-8925, Nov. 2026 (DOI: 10.1109/TIT.2026.3721285;
  arXiv:2411.19250).
- **[Tor10]** S. Torquato, "Reformulation of the Covering and Quantizer
  Problems as Ground States of Interacting Particles," *Phys. Rev. E*, vol. 82,
  no. 5, 056109, Nov. 2010.
- **[Zad82]** P. L. Zador, "Asymptotic Quantization Error of Continuous Signals
  and the Quantization Dimension," *IEEE Trans. Inform. Theory*, vol. 28,
  no. 2, pp. 139-149, Mar. 1982.
- **[ZCLY25]** L. Zhang, H. Cao, J. Li, and M. Yu, "Gradient Based Method for
  the Fusion of Lattice Quantizers," arXiv:2502.06887, Feb. 2025.
