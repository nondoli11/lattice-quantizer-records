#!/usr/bin/env python3
"""
First-principles exact algebraic verifier for ALL lattice-quantizer-records
certificates (d = 17..23, ref d = 24, d = 25..32, and ref d = 32 BW_32).

Uses only the Python 3 standard library and exact arbitrary-precision integer
and rational arithmetic (fractions.Fraction). Zero floating-point arithmetic
is used in any algebraic verification step.
"""

import argparse
import glob
import json
import os
import sys
from fractions import Fraction
from functools import reduce
from itertools import combinations
from math import gcd


def lcm(a, b):
    return abs(a * b) // gcd(a, b)


def mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def int_mat_mul(A, B):
    r, m, c = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(c)] for i in range(r)]


def frac_mat_mul(A, B):
    r, m, c = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(c)] for i in range(r)]


def exact_int_det(M):
    """Exact Bareiss fraction-free determinant of an integer square matrix."""
    n = len(M)
    if n == 0:
        return 1
    A = [[int(x) for x in row] for row in M]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            sw = next((r for r in range(k + 1, n) if A[r][k] != 0), None)
            if sw is None:
                return 0
            A[k], A[sw] = A[sw], A[k]
            sign = -sign
        piv = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                num = A[i][j] * piv - aik * A[k][j]
                assert num % prev == 0
                A[i][j] = num // prev
        prev = piv
    return sign * A[n - 1][n - 1]


def verify_int_sylvester_pd(M):
    """Verify symmetry and strict positive definiteness via exact integer Bareiss minors."""
    n = len(M)
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False, f"Matrix not symmetric at ({i},{j})"
    for k in range(1, n + 1):
        sub = [[M[i][j] for j in range(k)] for i in range(k)]
        dk = exact_int_det(sub)
        if dk <= 0:
            return False, f"Leading principal minor {k} is non-positive: {dk}"
    return True, "OK"


def exact_frac_det(M):
    """Exact Gaussian elimination determinant over Q."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        pv = A[col][col]
        det *= pv
        for r in range(col + 1, n):
            fac = A[r][col] / pv
            if fac != 0:
                for j in range(col + 1, n):
                    A[r][j] -= fac * A[col][j]
    return det


def verify_frac_sylvester_pd(M):
    """Verify symmetry and strict positive definiteness over Q via exact LDL^T pivots."""
    n = len(M)
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return False, f"Rational matrix not symmetric at ({i},{j})"
    # Exact rational symmetric Gaussian elimination (checks every leading minor > 0)
    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    for k in range(n):
        piv = A[k][k]
        if piv <= 0:
            return False, f"Non-positive Schur pivot at index {k}: {piv}"
        for i in range(k + 1, n):
            fac = A[i][k] / piv
            if fac != 0:
                for j in range(i, n):
                    val = A[i][j] - fac * A[k][j]
                    A[i][j] = val
                    A[j][i] = val
    return True, "OK"


def exact_hnf_rows(M_int):
    """Exact canonical row Hermite Normal Form over Z using arbitrary-precision integers."""
    rows = [[int(x) for x in r] for r in M_int]
    m, n = len(rows), len(rows[0])
    piv_row = 0
    for col in range(n):
        while True:
            nz = [r for r in range(piv_row, m) if rows[r][col] != 0]
            if not nz:
                break
            if len(nz) == 1:
                r0 = nz[0]
                if r0 != piv_row:
                    rows[piv_row], rows[r0] = rows[r0], rows[piv_row]
                if rows[piv_row][col] < 0:
                    rows[piv_row] = [-x for x in rows[piv_row]]
                break
            r_min = min(nz, key=lambda r: abs(rows[r][col]))
            if rows[r_min][col] < 0:
                rows[r_min] = [-x for x in rows[r_min]]
            p = rows[r_min][col]
            for r in nz:
                if r == r_min:
                    continue
                q = rows[r][col] // p
                rows[r] = [rows[r][c] - q * rows[r_min][c] for c in range(n)]
        if piv_row < m and rows[piv_row][col] != 0:
            p = rows[piv_row][col]
            for r in range(piv_row):
                q = rows[r][col] // p
                if q != 0:
                    rows[r] = [rows[r][c] - q * rows[piv_row][c] for c in range(n)]
            piv_row += 1
            if piv_row == m:
                break
    return rows[:piv_row]


def exact_int_nullspace_basis(C_rows):
    """Exact Z-basis of the integer right nullspace {z in Z^n : C_rows * z = 0}."""
    k, n = len(C_rows), len(C_rows[0])
    A = [[int(C_rows[j][i]) for j in range(k)] + [1 if i == c else 0 for c in range(n)]
         for i in range(n)]
    piv_row = 0
    for col in range(k):
        while True:
            nz = [r for r in range(piv_row, n) if A[r][col] != 0]
            if not nz:
                break
            if len(nz) == 1:
                r0 = nz[0]
                if r0 != piv_row:
                    A[piv_row], A[r0] = A[r0], A[piv_row]
                if A[piv_row][col] < 0:
                    A[piv_row] = [-x for x in A[piv_row]]
                break
            r_min = min(nz, key=lambda r: abs(A[r][col]))
            if A[r_min][col] < 0:
                A[r_min] = [-x for x in A[r_min]]
            p = A[r_min][col]
            for r in nz:
                if r == r_min:
                    continue
                q = A[r][col] // p
                A[r] = [A[r][c] - q * A[r_min][c] for c in range(k + n)]
        if piv_row < n and A[piv_row][col] != 0:
            piv_row += 1
    null_basis = [A[r][k:] for r in range(piv_row, n)]
    for v in null_basis:
        for row in C_rows:
            assert sum(int(row[i]) * v[i] for i in range(n)) == 0
    return null_basis


def frac_mat_inv(M):
    """Exact Gauss-Jordan matrix inversion over Q."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] +
         [Fraction(1 if i == j else 0) for j in range(n)]
         for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            raise ValueError("Singular matrix in exact rational inversion")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        div = A[col][col]
        A[col] = [x / div for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][j] - fac * A[col][j] for j in range(2 * n)]
    return [row[n:] for row in A]


# =========================================================================
# Part A: Standard Golay [24,12,8]_2, Leech Lambda_24, and sqrt(2)*E_8 chain
#         (for d = 17..23 dual laminated Leech sections)
# =========================================================================
def build_golay_24():
    """Construct and verify the extended binary Golay code [24, 12, 8]_2."""
    Q = {1, 3, 4, 5, 9}
    A = [[0] * 12 for _ in range(12)]
    for j in range(1, 12):
        A[0][j] = 1
    for i in range(1, 12):
        A[i][0] = 1
    for i in range(11):
        for j in range(11):
            if (j - i) % 11 in Q or i == j:
                A[i + 1][j + 1] = 1
    G = [[(1 if i == j else 0) for j in range(12)] + A[i] for i in range(12)]
    for i in range(12):
        for j in range(12):
            assert sum(G[i][c] * G[j][c] for c in range(24)) % 2 == 0

    rows_int = [sum(G[r][c] << c for c in range(24)) for r in range(12)]
    cws = [0]
    for ri in rows_int:
        cws += [c ^ ri for c in cws]
    wdist = {}
    octads = []
    for c in cws:
        w = c.bit_count()
        wdist[w] = wdist.get(w, 0) + 1
        if w == 8:
            octads.append(c)
    assert wdist == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, f"Bad Golay weight distribution: {wdist}"
    return G, cws, octads


def build_leech_and_e8():
    """Construct exact sqrt(8)*Lambda_24 and the embedded sqrt(2)*E_8 root basis."""
    G_golay, cws, octads = build_golay_24()
    gens = []
    for r in range(12):
        gens.append([2 * G_golay[r][c] for c in range(24)])
    for j in range(23):
        v = [0] * 24
        v[j] = 4
        v[23] = 4
        gens.append(v)
    v8 = [0] * 24
    v8[23] = 8
    gens.append(v8)
    gens.append([-3] + [1] * 23)

    B_int = exact_hnf_rows(gens)
    assert len(B_int) == 24
    Gram_24 = [[0] * 24 for _ in range(24)]
    for i in range(24):
        for j in range(24):
            dot = sum(B_int[i][c] * B_int[j][c] for c in range(24))
            assert dot % 8 == 0
            Gram_24[i][j] = dot // 8
        assert Gram_24[i][i] % 2 == 0
    assert exact_int_det(Gram_24) == 1
    ok_pd, msg_pd = verify_int_sylvester_pd(Gram_24)
    assert ok_pd, f"Leech Gram not PD: {msg_pd}"

    cw_set = set(cws)
    for row in B_int:
        par = [abs(x) % 2 for x in row]
        assert all(p == par[0] for p in par)
        if par[0] == 0:
            assert sum(row) % 8 == 0
            half_bits = sum((((x // 2) & 1) << c) for c, x in enumerate(row))
            assert half_bits in cw_set
        else:
            assert sum(row) % 8 == 4
            odd_bits = sum(((((x - 1) // 2) & 1) << c) for c, x in enumerate(row))
            assert odd_bits in cw_set

    oct0 = octads[0]
    supp = [i for i in range(24) if (oct0 >> i) & 1]
    assert len(supp) == 8

    e8_roots = []
    for k in range(6):
        v = [0] * 24
        v[supp[k]] = 4
        v[supp[k + 1]] = -4
        e8_roots.append(v)
    v6 = [0] * 24
    v6[supp[5]] = 4
    v6[supp[6]] = 4
    e8_roots.append(v6)
    v7 = [0] * 24
    for idx in supp:
        v7[idx] = -2
    e8_roots.append(v7)

    B_inv = frac_mat_inv(B_int)
    for rv in e8_roots:
        coords = [sum(Fraction(rv[c]) * B_inv[c][j] for c in range(24)) for j in range(24)]
        assert all(x.denominator == 1 for x in coords)

    G8 = [[sum(e8_roots[i][c] * e8_roots[j][c] for c in range(24)) // 8 for j in range(8)]
          for i in range(8)]
    expected_edges = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (6, 7)}
    for i in range(8):
        for j in range(8):
            exp_val = 4 if i == j else (-2 if (min(i, j), max(i, j)) in expected_edges else 0)
            assert G8[i][j] == exp_val
    assert exact_int_det(G8) == 256
    return B_int, e8_roots, supp


CHAIN_SPECS = {
    16: ("E8", [0, 1, 2, 3, 4, 5, 6, 7], 256),
    17: ("E7", [1, 2, 3, 4, 5, 6, 7], 256),
    18: ("E6", [2, 3, 4, 5, 6, 7], 192),
    19: ("D5", [3, 4, 5, 6, 7], 128),
    20: ("D4", [3, 4, 5, 6], 64),
    21: ("A3", [3, 4, 5], 32),
    22: ("A2", [4, 5], 12),
    23: ("A1", [4], 4),
}


def canonical_section_gram(B_int, e8_roots, d, h_frac):
    tag, idxs, expected_det_p = CHAIN_SPECS[d]
    roots_V = [e8_roots[i] for i in idxs]
    k = len(roots_V)
    assert d == 24 - k
    G_V = [[sum(roots_V[i][c] * roots_V[j][c] for c in range(24)) // 8 for j in range(k)]
           for i in range(k)]
    assert exact_int_det(G_V) == expected_det_p

    C = [[sum(rv[c] * bi[c] for c in range(24)) // 8 for bi in B_int] for rv in roots_V]
    nz = exact_int_nullspace_basis(C)
    assert len(nz) == d
    L_vecs = [[sum(z[i] * B_int[i][c] for i in range(24)) for c in range(24)] for z in nz]
    G_primal = [[sum(L_vecs[i][c] * L_vecs[j][c] for c in range(24)) // 8 for j in range(d)]
                for i in range(d)]
    det_p = exact_int_det(G_primal)
    assert det_p == expected_det_p
    ok_pd, msg_pd = verify_int_sylvester_pd(G_primal)
    assert ok_pd, msg_pd

    G_dual = frac_mat_inv(G_primal)
    if h_frac != 1:
        CW_eq = [[sum(rv[c] * e8_roots[j][c] for c in range(24)) // 8 for j in range(8)]
                 for rv in roots_V]
        w_coeffs = exact_int_nullspace_basis(CW_eq)
        assert len(w_coeffs) == d - 16
        W_vecs = [[sum(wc[j] * e8_roots[j][c] for j in range(8)) for c in range(24)]
                  for wc in w_coeffs]
        for wv in W_vecs:
            for rv in roots_V:
                assert sum(wv[c] * rv[c] for c in range(24)) == 0
        G_W = [[Fraction(sum(W_vecs[i][c] * W_vecs[j][c] for c in range(24)), 8)
                for j in range(d - 16)] for i in range(d - 16)]
        G_W_inv = frac_mat_inv(G_W)
        C_W = [[Fraction(sum(L_vecs[i][c] * W_vecs[m][c] for c in range(24)), 8)
                for m in range(d - 16)] for i in range(d)]
        A_W = frac_mat_mul(G_dual, C_W)
        G_dual_W = frac_mat_mul(frac_mat_mul(A_W, G_W_inv), mat_T(A_W))
        fac = Fraction(1, 1) / (h_frac * h_frac) - Fraction(1, 1)
        G_dual_h = [[G_dual[i][j] + fac * G_dual_W[i][j] for j in range(d)] for i in range(d)]
    else:
        G_dual_h = G_dual
    return tag, G_primal, det_p, G_dual_h


def verify_laminated_cert(cert, cert_path, B_int, e8_roots):
    d = int(cert["dimension"])
    h_frac = Fraction(cert["height_parameter"])
    tag_exp, idxs_exp, det_p_exp = CHAIN_SPECS[d]
    assert cert["leech_orthogonal_root_system"] == tag_exp
    assert cert["e8_root_indices"] == idxs_exp
    assert int(cert["primal_gram_det"]) == det_p_exp

    tag, G_primal, det_p, G_canonical = canonical_section_gram(B_int, e8_roots, d, h_frac)
    D = int(cert["gram_den"])
    assert D > 0
    M_int = [[int(x) for x in r] for r in cert["gram_num"]]
    assert len(M_int) == d and all(len(r) == d for r in M_int)

    ok_pd, msg_pd = verify_int_sylvester_pd(M_int)
    assert ok_pd, f"{cert_path}: {msg_pd}"
    assert reduce(gcd, [abs(v) for r in M_int for v in r] + [D]) == 1

    det_G = Fraction(exact_int_det(M_int), D ** d)
    det_cert = Fraction(cert["gram_det_exact"])
    det_theory = Fraction(1, det_p) / (h_frac ** (2 * (d - 16)))
    assert det_G == det_cert == det_theory

    U = [[int(x) for x in r] for r in cert["unimodular_U"]]
    assert len(U) == d and all(len(r) == d for r in U)
    det_U = exact_int_det(U)
    assert abs(det_U) == 1

    Uf = [[Fraction(x) for x in r] for r in U]
    G_mapped = frac_mat_mul(frac_mat_mul(Uf, G_canonical), mat_T(Uf))
    for i in range(d):
        for j in range(d):
            if G_mapped[i][j] != Fraction(M_int[i][j], D):
                raise AssertionError(f"{cert_path}: mismatch at ({i},{j})")

    primal_inv_checked = False
    if h_frac == 1:
        G_p_red = [[int(x) for x in r] for r in cert["primal_gram_reduced"]]
        ok_p_pd, msg_p_pd = verify_int_sylvester_pd(G_p_red)
        assert ok_p_pd, msg_p_pd
        assert exact_int_det(G_p_red) == det_p
        prod = int_mat_mul(M_int, G_p_red)
        for i in range(d):
            for j in range(d):
                assert prod[i][j] == (D if i == j else 0)
        U_inv = frac_mat_inv(Uf)
        assert all(x.denominator == 1 for r in U_inv for x in r)
        G_p_check = frac_mat_mul(
            frac_mat_mul(mat_T(U_inv), [[Fraction(x) for x in r] for r in G_primal]),
            U_inv,
        )
        for i in range(d):
            for j in range(d):
                assert G_p_check[i][j] == Fraction(G_p_red[i][j], 1)
        primal_inv_checked = True

    return {
        "dimension": d,
        "name": cert["name"],
        "family": cert["family"],
        "detail": f"{tag}, h={h_frac}, D={D}, det(U)={det_U:+d}",
        "gram_det": str(det_G),
        "primal_inv_checked": primal_inv_checked,
    }


# =========================================================================
# Part B: MOG Hexacode Golay [24,12,8]_2 & Leech Lambda_24 (for d = 24..32)
# =========================================================================
GF4_MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]


def build_mog_leech():
    """Construct and verify MOG Golay [24,12,8]_2, sqrt(8)*Lambda_24, and its even half."""
    G_hex = [[1, 0, 0, 1, 2, 3], [0, 1, 0, 2, 1, 3], [0, 0, 1, 1, 1, 1]]
    hex_cws = [
        [GF4_MUL[a][G_hex[0][j]] ^ GF4_MUL[b][G_hex[1][j]] ^ GF4_MUL[c][G_hex[2][j]] for j in range(6)]
        for a in range(4) for b in range(4) for c in range(4)
    ]
    col_bits = [[[None] * 2 for _ in range(4)] for _ in range(2)]
    for bits in range(16):
        c0, c1, c2, c3 = (bits & 1), ((bits >> 1) & 1), ((bits >> 2) & 1), ((bits >> 3) & 1)
        col_bits[c0 ^ c1 ^ c2 ^ c3][(c1 * 1) ^ (c2 * 2) ^ (c3 * 3)][c0] = (c0, c1, c2, c3)

    golay_cws = []
    wdist = {}
    for p in range(2):
        for h in hex_cws:
            for tmask in range(32):
                t = [(tmask >> j) & 1 for j in range(5)]
                t.append(p ^ t[0] ^ t[1] ^ t[2] ^ t[3] ^ t[4])
                vec = []
                for j in range(6):
                    vec.extend(col_bits[p][h[j]][t[j]])
                cw = sum(vec[i] << i for i in range(24))
                golay_cws.append(cw)
                w = cw.bit_count()
                wdist[w] = wdist.get(w, 0) + 1
    assert wdist == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}, f"Bad MOG Golay weights: {wdist}"

    piv = {}
    basis = []
    for c in golay_cws:
        x = c
        for bit in sorted(piv.keys()):
            if (x >> bit) & 1:
                x ^= piv[bit]
        if x != 0:
            piv[(x & -x).bit_length() - 1] = x
            basis.append(c)
    assert len(basis) == 12

    gens_even = [[2 * ((b >> i) & 1) for i in range(24)] for b in basis]
    for j in range(23):
        v = [0] * 24
        v[j] = 4
        v[23] = 4
        gens_even.append(v)
    v8 = [0] * 24
    v8[23] = 8
    gens_even.append(v8)
    B_even = exact_hnf_rows(gens_even)
    assert len(B_even) == 24
    det_even = 1
    for i in range(24):
        det_even *= B_even[i][i]
    assert det_even == 2 * (8 ** 12)

    h_odd = [-3] + [1] * 23
    B_mog = exact_hnf_rows(B_even + [h_odd])
    assert len(B_mog) == 24
    det_mog = 1
    for i in range(24):
        det_mog *= B_mog[i][i]
    assert det_mog == 8 ** 12

    G_mog = [[sum(B_mog[i][c] * B_mog[j][c] for c in range(24)) // 8 for j in range(24)] for i in range(24)]
    assert all(G_mog[i][i] % 2 == 0 for i in range(24))
    assert exact_int_det(G_mog) == 1
    ok_pd, msg_pd = verify_int_sylvester_pd(G_mog)
    assert ok_pd, msg_pd
    return B_mog, B_even, h_odd, G_mog


def verify_glued_or_ref_cert(cert, cert_path, B_mog, B_even, h_odd, G_mog):
    fam = cert["family"]
    d = int(cert["dimension"])
    G_cert = [[Fraction(x) for x in row] for row in cert["gram_exact"]]
    assert len(G_cert) == d and all(len(r) == d for r in G_cert)
    det_cert = Fraction(cert["det_gram_exact"])

    ok_pd, msg_pd = verify_frac_sylvester_pd(G_cert)
    assert ok_pd, f"{cert_path}: {msg_pd}"

    if fam == "leech_reference":
        assert d == 24
        assert cert["B_int_scaled_sqrt8"] == B_mog
        for i in range(24):
            for j in range(24):
                assert G_cert[i][j] == Fraction(G_mog[i][j])
        assert exact_frac_det(G_cert) == Fraction(1) == det_cert
        return {"dimension": 24, "name": cert["name"], "family": fam, "detail": "MOG even unimodular", "gram_det": "1"}

    if fam == "leech_halfsplit_glued":
        assert d == 25 and int(cert["glue_order"]) == 2
        h_num, h_den = int(cert["height_num"]), int(cert["height_den"])
        assert h_num > 0 and h_den > 0
        gens25 = [row + [0] for row in B_even] + [[0] * 24 + [2 * h_num]] + [h_odd + [h_num]]
        B25_exp = exact_hnf_rows(gens25)
        assert cert["B_int_rows"] == B25_exp, f"{cert_path}: B_int_rows mismatch vs canonical half-split HNF"
        metric_exp = [Fraction(1, 8)] * 24 + [Fraction(1, h_den * h_den)]
        metric_cert = [Fraction(x) for x in cert["coord_metric_diag"]]
        assert metric_cert == metric_exp
        for i in range(25):
            for j in range(25):
                g_ij = sum(Fraction(B25_exp[i][c] * B25_exp[j][c]) * metric_exp[c] for c in range(25))
                assert G_cert[i][j] == g_ij, f"{cert_path}: Gram mismatch at ({i},{j})"
        det_exp = Fraction(4 * h_num * h_num, h_den * h_den)
        det_calc = exact_frac_det(G_cert)
        assert det_calc == det_cert == det_exp
        return {"dimension": 25, "name": cert["name"], "family": fam,
                "detail": f"|G|=2, s={h_num}/{h_den}", "gram_det": str(det_calc)}

    if fam == "leech_coset_glued":
        k = d - 24
        assert 1 <= k <= 8
        G_size = int(cert["glue_order"])
        h_frac = Fraction(int(cert["height_num"]), int(cert["height_den"]))
        assert h_frac > 0
        denom_L = int(cert["denom_leech"])
        denom_M = int(cert["denom_M"])
        D_lcm = int(cert["D_lcm"])
        assert D_lcm == lcm(denom_L, denom_M)

        G_M = [[Fraction(x) for x in row] for row in cert["G_M_exact"]]
        assert len(G_M) == k and all(len(r) == k for r in G_M)
        ok_m_pd, msg_m_pd = verify_frac_sylvester_pd(G_M)
        assert ok_m_pd, f"{cert_path}: G_M_exact not PD: {msg_m_pd}"

        u_coeffs = [[int(x) for x in row] for row in cert["leech_u_coeffs"]]
        w_coeffs = [[int(x) for x in row] for row in cert["m_w_coeffs"]]
        assert len(u_coeffs) == G_size and len(w_coeffs) == G_size
        assert all(len(r) == 24 for r in u_coeffs) and all(len(r) == k for r in w_coeffs)

        # 1. Exact finite abelian subgroup closure mod (Z^24 x Z^k)
        scale_L = D_lcm // denom_L
        scale_M = D_lcm // denom_M
        coset_list = []
        coset_set = set()
        for g in range(G_size):
            t = tuple([(u_coeffs[g][i] * scale_L) % D_lcm for i in range(24)]
                      + [(w_coeffs[g][j] * scale_M) % D_lcm for j in range(k)])
            coset_list.append(t)
            coset_set.add(t)
        assert len(coset_set) == G_size, f"{cert_path}: duplicate glue cosets"
        assert coset_list[0] == tuple([0] * d), f"{cert_path}: identity coset missing at g=0"
        for a in coset_list:
            for b in coset_list:
                s = tuple((a[i] + b[i]) % D_lcm for i in range(d))
                assert s in coset_set, f"{cert_path}: glue cosets not closed under addition"

        # 2. Exact integer HNF and index == |G|
        rows = [[D_lcm if i == j else 0 for j in range(d)] for i in range(d)]
        for g in range(1, G_size):
            rows.append([u_coeffs[g][i] * scale_L for i in range(24)]
                        + [w_coeffs[g][j] * scale_M for j in range(k)])
        H_exp = exact_hnf_rows(rows)
        assert len(H_exp) == d
        assert cert["H_int_rows"] == H_exp, f"{cert_path}: H_int_rows mismatch"
        det_H = 1
        for i in range(d):
            det_H *= H_exp[i][i]
        assert Fraction(D_lcm ** d, det_H) == Fraction(G_size)

        # 3. Exact rational Gram matrix G_L = C_L^T diag(G_mog, h^2 G_M) C_L
        C_L = [[Fraction(H_exp[c][r], D_lcm) for c in range(d)] for r in range(d)]
        h2 = h_frac * h_frac
        A = [[Fraction(0)] * d for _ in range(d)]
        for c in range(d):
            for r in range(24):
                s = Fraction(0)
                gr = G_mog[r]
                for m in range(24):
                    v = C_L[m][c]
                    if v != 0:
                        s += gr[m] * v
                A[r][c] = s
            for r in range(k):
                s = Fraction(0)
                gmr = G_M[r]
                for m in range(k):
                    v = C_L[24 + m][c]
                    if v != 0:
                        s += gmr[m] * v
                A[24 + r][c] = h2 * s
        for i in range(d):
            for j in range(i, d):
                s = Fraction(0)
                for m in range(d):
                    v = C_L[m][i]
                    if v != 0:
                        s += v * A[m][j]
                if G_cert[i][j] != s or G_cert[j][i] != s:
                    raise AssertionError(f"{cert_path}: exact Gram mismatch at ({i},{j})")

        det_calc = exact_frac_det(G_cert)
        det_theory = (h2 ** k) * exact_frac_det(G_M) / Fraction(G_size * G_size)
        assert det_calc == det_cert == det_theory, f"{cert_path}: det mismatch"
        return {"dimension": d, "name": cert["name"], "family": fam,
                "detail": f"|G|={G_size}, h={h_frac}, D={D_lcm}", "gram_det": str(det_calc)}

    raise ValueError(f"Unknown family {fam}")


# =========================================================================
# Part C: Barnes-Wall (1/2) BW_32 via RM(1,5) + 2*RM(3,5) + 4*Z^32
# =========================================================================
def make_rm(r, m):
    n = 1 << m
    rows = []
    for deg in range(r + 1):
        for comb in combinations(range(m), deg):
            row = [1] * n
            for b in comb:
                for i in range(n):
                    row[i] &= (i >> b) & 1
            rows.append(row)
    return rows


def verify_bw32_cert(cert, cert_path):
    assert int(cert["dimension"]) == 32
    G1 = make_rm(1, 5)
    G2 = make_rm(2, 5)
    G3 = make_rm(3, 5)
    I32 = [[1 if i == j else 0 for j in range(32)] for i in range(32)]
    B_exp = exact_hnf_rows(G1 + [[2 * x for x in r] for r in G3] + [[4 * x for x in r] for r in I32])
    assert len(B_exp) == 32
    assert cert["B_int_rows"] == B_exp, f"{cert_path}: B_int_rows mismatch vs RM(1,5)+2*RM(3,5)+4*Z^32"
    det_b = 1
    for i in range(32):
        det_b *= B_exp[i][i]
    assert det_b == (1 << 32)
    assert [Fraction(x) for x in cert["coord_metric_diag"]] == [Fraction(1, 4)] * 32

    G_cert = [[Fraction(x) for x in row] for row in cert["gram_exact"]]
    for i in range(32):
        for j in range(32):
            g_ij = Fraction(sum(B_exp[i][c] * B_exp[j][c] for c in range(32)), 4)
            assert G_cert[i][j] == g_ij, f"{cert_path}: Gram mismatch at ({i},{j})"
    ok_pd, msg_pd = verify_frac_sylvester_pd(G_cert)
    assert ok_pd, f"{cert_path}: {msg_pd}"
    det_calc = exact_frac_det(G_cert)
    assert det_calc == Fraction(1) == Fraction(cert["det_gram_exact"])

    # Exact Hadamard H_32/sqrt(32) isometry proof to (1/sqrt(2)) Gamma(RM(2,5))
    for r in B_exp:
        y8 = [sum((1 if ((i & j).bit_count() % 2 == 0) else -1) * r[j] for j in range(32)) for i in range(32)]
        assert all(v % 4 == 0 for v in y8)
        q4 = [v // 4 for v in y8]
        par = q4[0] & 1
        assert all((v & 1) == par for v in q4)
        bits = [((v - par) // 2) & 1 for v in q4]
        for g2_row in G2:
            assert sum(bits[c] * g2_row[c] for c in range(32)) % 2 == 0
        s2 = sum((((v - par) // 2) - bits[idx]) // 2 for idx, v in enumerate(q4))
        assert s2 % 2 == 0

    return {"dimension": 32, "name": cert["name"], "family": cert["family"],
            "detail": "RM(1,5)+2*RM(3,5)+4*Z^32, H_32 isometry OK", "gram_det": "1"}


def verify_certificate(cert_path, ctx=None):
    with open(cert_path, "r", encoding="utf-8") as f:
        cert = json.load(f)
    fam = cert.get("family", "")
    if ctx is None:
        ctx = {}
    if fam == "dual_laminated_leech_section":
        if "leech_e8" not in ctx:
            ctx["leech_e8"] = build_leech_and_e8()
        B_int, e8_roots, _ = ctx["leech_e8"]
        return verify_laminated_cert(cert, cert_path, B_int, e8_roots)
    if fam in ("leech_reference", "leech_halfsplit_glued", "leech_coset_glued"):
        if "mog_leech" not in ctx:
            ctx["mog_leech"] = build_mog_leech()
        B_mog, B_even, h_odd, G_mog = ctx["mog_leech"]
        return verify_glued_or_ref_cert(cert, cert_path, B_mog, B_even, h_odd, G_mog)
    if fam == "barnes_wall_reference":
        return verify_bw32_cert(cert, cert_path)
    raise ValueError(f"{cert_path}: unknown certificate family '{fam}'")


def main():
    parser = argparse.ArgumentParser(
        description="First-principles exact rational verifier for all lattice-quantizer-records certificates."
    )
    parser.add_argument("paths", nargs="*", default=["lattices"],
                        help="Certificate JSON files or directories.")
    args = parser.parse_args()

    files = []
    for p in args.paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.json"))))
        else:
            files.append(p)
    if not files:
        print("ERROR: No certificate JSON files found.", file=sys.stderr)
        sys.exit(1)

    ctx = {}
    print(f"[ALGEBRA] Verifying {len(files)} exact rational certificate(s) with zero floating-point arithmetic ...")
    for fp in files:
        res = verify_certificate(fp, ctx)
        det_str = res["gram_det"]
        if len(det_str) > 36:
            det_str = det_str[:16] + "..." + det_str[-16:]
        print(f"  [PASS] d={res['dimension']:2d} {res['name']:24s} ({res['family']:28s}) | {res['detail']} | det={det_str}")

    print(f"[ALL PASS] {len(files)}/{len(files)} exact rational certificates verified from first principles.")


if __name__ == "__main__":
    main()
