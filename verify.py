#!/usr/bin/env python3
"""
Master verification driver for lattice-quantizer-records.

Combines:
  1. First-principles zero-floating-point exact algebraic verification across
     all 17 exact rational certificates (d = 17..23, ref d = 24, d = 25..32,
     ref d = 32 BW_32) via verify_exact_algebra.py.
  2. Independent C++17 FP64 / 80-bit long double CVP verification via:
       - verify_laminated_17_23.cpp (d = 17..23 exact SE-CVP + D4/E8/BW16 selftest)
       - verify_glued_24_32.cpp     (d = 24..32 exact MOG Leech / coset / half-split
                                     CVP + independent full d-dim LLL+SE cross-check)
       - verify_bw32.cpp            (ref d = 32 (1/2) BW_32 exact 64-coset syndrome DP
                                     + independent H_32-rotated Gamma(RM(2,5)) check)
  3. Deterministic Agrell-Allen Theorem 4 product cascade verification for
     d = 33..47 via verify_cascade.py.
  4. Positive and adversarial negative self-test controls (--selftest).
"""

import argparse
import copy
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
import verify_exact_algebra as vea  # noqa: E402
import verify_cascade as vc  # noqa: E402

# Quick schedule (< 45s total on 4 CPU threads) certifying every record at >= 10 sigma
QUICK_SCHEDULE_17_23 = {
    17: (1048576, 2026120801),
    18: (524288,  2026120802),
    19: (262144,  2026120803),
    20: (131072,  2026120804),
    21: (65536,   2026120805),
    22: (65536,   2026120806),
    23: (32768,   2026120807),
}

QUICK_SCHEDULE_24_32 = {
    24: (65536,  16, 2026120824),
    25: (262144, 16, 2026120825),
    26: (65536,  16, 2026120826),
    27: (65536,  16, 2026120827),
    28: (65536,  16, 2026120828),
    29: (65536,  16, 2026120829),
    30: (65536,  16, 2026120830),
    31: (65536,  16, 2026120831),
    32: (32768,  16, 2026120832),
}

FULL_SCHEDULE_17_23 = {
    17: (20971520, 2026120817),
    18: (16777216, 2026120818),
    19: (8388608,  2026120819),
    20: (4194304,  2026120820),
    21: (2097152,  2026120821),
    22: (2097152,  2026120822),
    23: (1048576,  2026120823),
}

FULL_SCHEDULE_24_32 = {
    24: (1048576,  240, 2026120824),
    25: (16777216, 240, 2026120825),
    26: (1048576,  240, 2026120826),
    27: (1048576,  240, 2026120827),
    28: (1048576,  240, 2026120828),
    29: (1048576,  240, 2026120829),
    30: (1048576,  240, 2026120830),
    31: (1048576,  240, 2026120831),
    32: (1048576,  240, 2026120832),
}


def compile_cpp(src_name, exe_name, build_dir, cxx="g++"):
    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(REPO_DIR, src_name)
    exe = os.path.join(build_dir, exe_name)
    cmd = [cxx, "-O3", "-std=c++17", "-fopenmp", "-Wall", "-Wextra", src, "-o", exe]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"ERROR: Failed to compile {src_name}", file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        sys.exit(1)
    return exe


def compile_all_verifiers(build_dir, cxx="g++"):
    exe_lam = compile_cpp("verify_laminated_17_23.cpp", "verify_laminated_17_23", build_dir, cxx)
    exe_glu = compile_cpp("verify_glued_24_32.cpp", "verify_glued_24_32", build_dir, cxx)
    exe_bw  = compile_cpp("verify_bw32.cpp", "verify_bw32", build_dir, cxx)
    return exe_lam, exe_glu, exe_bw


def collect_certificates(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.json"))))
        else:
            files.append(p)
    if not files:
        print("ERROR: No certificate JSON files found.", file=sys.stderr)
        sys.exit(1)
    return files


def run_algebra_all(cert_files):
    ctx = {}
    results = []
    for fp in cert_files:
        results.append(vea.verify_certificate(fp, ctx))
    return ctx, results


def run_negative_controls(exe_lam, exe_glu, exe_bw, build_dir, ctx, threads):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    def write_tmp(name, obj):
        p = os.path.join(build_dir, f"neg_{name}.json")
        with open(p, "w", encoding="utf-8", newline="\n") as out:
            json.dump(obj, out)
        return p

    def expect_alg_reject(label, obj):
        p = write_tmp(label, obj)
        try:
            vea.verify_certificate(p, ctx)
        except (AssertionError, ValueError, KeyError):
            print(f"  [NEG-PASS] algebra rejected: {label}")
            return
        raise RuntimeError(f"Negative control FAILED: algebra accepted '{label}'")

    def expect_cmd_reject(label, cmd):
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            print(f"  [NEG-PASS] C++ verifier rejected: {label}")
            return
        raise RuntimeError(f"Negative control FAILED: C++ verifier accepted '{label}'")

    # A. Laminated d=20 negative controls
    with open(os.path.join(REPO_DIR, "lattices", "d20.json"), "r", encoding="utf-8") as f:
        c20 = json.load(f)

    t = copy.deepcopy(c20); t["gram_num"][0][0] += 1
    expect_alg_reject("d20_corrupted_gram_entry", t)

    t = copy.deepcopy(c20); t["gram_num"][0][1] += 1
    expect_alg_reject("d20_nonsymmetric_gram", t)
    p = write_tmp("d20_nonsym_cpp", t)
    expect_cmd_reject("d20_nonsymmetric_gram_cpp",
                      [exe_lam, "--json", p, "--samples", "1024", "--batches", "16",
                       "--threads", str(threads), "--audit-n", "16", "--no-theta"])

    t = copy.deepcopy(c20); t["gram_num"][0][0] = -1
    expect_alg_reject("d20_non_pd_gram", t)
    p = write_tmp("d20_nonpd_cpp", t)
    expect_cmd_reject("d20_non_pd_gram_cpp",
                      [exe_lam, "--json", p, "--samples", "1024", "--batches", "16",
                       "--threads", str(threads), "--audit-n", "16", "--no-theta"])

    t = copy.deepcopy(c20); t["unimodular_U"][0] = [2 * x for x in t["unimodular_U"][0]]
    expect_alg_reject("d20_non_unimodular_U", t)

    t = copy.deepcopy(c20); t["gram_det_exact"] = "1/63"
    expect_alg_reject("d20_tampered_det_metadata", t)

    t = copy.deepcopy(c20); t["primal_gram_reduced"][0][0] += 1
    expect_alg_reject("d20_tampered_primal_inverse", t)

    # B. Glued d=28 negative controls (non-closed glue, tampered HNF, tampered det, broken coset)
    with open(os.path.join(REPO_DIR, "lattices", "d28.json"), "r", encoding="utf-8") as f:
        c28 = json.load(f)

    t = copy.deepcopy(c28); t["m_w_coeffs"][1][0] += 1
    expect_alg_reject("d28_nonclosed_glue_subgroup", t)
    p = write_tmp("d28_broken_coset_cpp", t)
    expect_cmd_reject("d28_broken_coset_xchk_cpp",
                      [exe_glu, "--json", p, "--xchk", "16", "--samples", "0", "--threads", str(threads)])

    t = copy.deepcopy(c28); t["det_gram_exact"] = "1/10"
    expect_alg_reject("d28_tampered_det", t)
    p = write_tmp("d28_tampered_det_cpp", t)
    expect_cmd_reject("d28_tampered_det_cpp",
                      [exe_glu, "--json", p, "--xchk", "0", "--samples", "0", "--threads", str(threads)])

    t = copy.deepcopy(c28); t["H_int_rows"][0][0] += 1
    expect_alg_reject("d28_tampered_HNF", t)
    p = write_tmp("d28_tampered_HNF_cpp", t)
    expect_cmd_reject("d28_tampered_HNF_cpp",
                      [exe_glu, "--json", p, "--xchk", "0", "--samples", "0", "--threads", str(threads)])

    # C. Half-split d=25 & BW_32 negative controls
    with open(os.path.join(REPO_DIR, "lattices", "d25.json"), "r", encoding="utf-8") as f:
        c25 = json.load(f)
    t = copy.deepcopy(c25); t["B_int_rows"][0][24] += 1
    expect_alg_reject("d25_tampered_halfsplit_basis", t)
    p = write_tmp("d25_tampered_cpp", t)
    expect_cmd_reject("d25_tampered_halfsplit_cpp",
                      [exe_glu, "--json", p, "--xchk", "0", "--samples", "0", "--threads", str(threads)])

    with open(os.path.join(REPO_DIR, "lattices", "ref_d32_BW32.json"), "r", encoding="utf-8") as f:
        cbw = json.load(f)
    t = copy.deepcopy(cbw); t["B_int_rows"][0][0] += 1
    expect_alg_reject("bw32_tampered_basis", t)
    p = write_tmp("bw32_tampered_cpp", t)
    expect_cmd_reject("bw32_tampered_basis_cpp",
                      [exe_bw, "--json", p, "--xchk", "0", "--samples", "0", "--threads", str(threads)])

    # D. Suboptimal lattice (cubic Z^17, exact G = 1/12) must fail SOTA certification
    z17 = {
        "dimension": 17,
        "name": "Cubic_Z17_negative_control",
        "gram_den": 1,
        "gram_num": [[1 if i == j else 0 for j in range(17)] for i in range(17)],
        "prior_sota": {"G": 0.0682308},
    }
    p_z17 = write_tmp("cubic_z17", z17)
    out_z17 = os.path.join(build_dir, "neg_cubic_z17_out.json")
    proc = subprocess.run(
        [exe_lam, "--json", p_z17, "--samples", "65536", "--batches", "64",
         "--threads", str(threads), "--audit-n", "256", "--no-theta", "--json-out", out_z17],
        capture_output=True, text=True, env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Z^17 negative control crashed: {proc.stderr}")
    with open(out_z17, "r", encoding="utf-8") as f:
        rz = json.load(f)
    if rz["certified_below_sota_6sigma"]:
        raise RuntimeError("Negative control FAILED: Z^17 was falsely certified below SOTA")
    if abs(rz["G_hat"] - (1.0 / 12.0)) > 4.5 * rz["SE_cons"]:
        raise RuntimeError(f"Negative control FAILED: Z^17 G_hat={rz['G_hat']} far from 1/12")
    print(f"  [NEG-PASS] suboptimal cubic Z^17 rejected vs d=17 SOTA "
          f"(G_hat={rz['G_hat']:.8f} vs 1/12={1.0/12.0:.8f}, z_vs_sota={rz['z_vs_sota']:.1f})")


def run_selftest(cert_files, build_dir, threads, cxx):
    t0 = time.time()
    print("=== POSITIVE CONTROL 1: EXACT FIRST-PRINCIPLES ZERO-FLOAT ALGEBRA (ALL 17 CERTIFICATES) ===")
    ctx, alg_results = run_algebra_all(cert_files)
    for r in alg_results:
        print(f"  [POS-PASS] d={r['dimension']:2d} {r['name']:24s} ({r['family']:28s}) | {r['detail']}")

    print("=== POSITIVE CONTROL 2: C++17 CALIBRATION ON KNOWN LATTICES (D_4, E_8, BW_16, Lambda_24) ===")
    exe_lam, exe_glu, exe_bw = compile_all_verifiers(build_dir, cxx=cxx)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    proc = subprocess.run([exe_lam, "--selftest", "--threads", str(threads)],
                          capture_output=True, text=True, env=env)
    print(proc.stdout.rstrip())
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        sys.exit(1)

    # Known-lattice Leech Lambda_24 calibration vs Conway & Sloane (0.065771 +/- 7.4e-5)
    out24 = os.path.join(build_dir, "selftest_d24.json")
    proc = subprocess.run(
        [exe_glu, "--json", os.path.join(REPO_DIR, "lattices", "ref_d24_Lambda24.json"),
         "--xchk", "32", "--samples", "65536", "--batches", "64",
         "--threads", str(threads), "--seed", "2026120824", "--json-out", out24],
        capture_output=True, text=True, env=env,
    )
    print("  " + proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        sys.exit(1)
    with open(out24, "r", encoding="utf-8") as f:
        r24 = json.load(f)
    if abs(r24["G_hat"] - 0.06575153) > 4.5 * r24["SE_cons"]:
        raise RuntimeError(f"Lambda_24 calibration mismatch: {r24['G_hat']}")

    print("=== POSITIVE CONTROL 3: FULL-BASIS SE-CVP & H_32 ISOMETRY CROSS-CHECKS (d = 25..32, BW_32) ===")
    for d in range(25, 33):
        fp = os.path.join(REPO_DIR, "lattices", f"d{d}.json")
        proc = subprocess.run(
            [exe_glu, "--json", fp, "--xchk", "32", "--samples", "0", "--threads", str(threads)],
            capture_output=True, text=True, env=env,
        )
        print("  " + proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            sys.exit(1)
    proc = subprocess.run(
        [exe_bw, "--json", os.path.join(REPO_DIR, "lattices", "ref_d32_BW32.json"),
         "--xchk", "32", "--samples", "0", "--threads", str(threads)],
        capture_output=True, text=True, env=env,
    )
    print("  " + proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        sys.exit(1)

    print("=== POSITIVE CONTROL 4: DETERMINISTIC AGRELL-ALLEN THEOREM 4 PRODUCT CASCADE (d = 33..47) ===")
    vc.verify_cascade(REPO_DIR, verbose=True)

    print("=== NEGATIVE CONTROLS: TAMPER DETECTION AND SUBOPTIMAL LATTICE REJECTION ===")
    run_negative_controls(exe_lam, exe_glu, exe_bw, build_dir, ctx, threads)
    print(f"[SELFTEST COMPLETE] All positive and negative controls passed in {time.time() - t0:.2f}s.")


def run_mc_verification(cert_files, build_dir, threads, cxx, quick=False):
    t0 = time.time()
    print("[STAGE 1/4] Exact zero-float algebraic verification across all 17 certificates ...")
    _, alg_results = run_algebra_all(cert_files)
    print(f"  [OK] {len(alg_results)}/{len(alg_results)} exact rational certificates verified.")

    print("[STAGE 2/4] Compiling all three independent C++17 FP64/long-double verifiers ...")
    exe_lam, exe_glu, exe_bw = compile_all_verifiers(build_dir, cxx=cxx)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    print("[STAGE 3/4] Running independent C++17 CVP verification on all 17 lattices ...")
    for fp in cert_files:
        with open(fp, "r", encoding="utf-8") as f:
            cert = json.load(f)
        d = int(cert["dimension"])
        fam = cert["family"]
        tag = os.path.splitext(os.path.basename(fp))[0]
        out_json = os.path.join(build_dir, f"verify_{tag}.json")

        if fam == "dual_laminated_leech_section":
            sched = QUICK_SCHEDULE_17_23 if quick else FULL_SCHEDULE_17_23
            n_samples, seed = sched.get(d, (65536, 2026120800 + d))
            audit_n = 256 if quick else 4096
            cmd = [
                exe_lam, "--json", fp,
                "--samples", str(n_samples), "--batches", "64",
                "--threads", str(threads), "--seed", str(seed),
                "--audit-n", str(audit_n), "--no-theta", "--json-out", out_json,
            ]
            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                sys.exit(proc.returncode)
            with open(out_json, "r", encoding="utf-8") as rf:
                res = json.load(rf)
            if not res["certified_below_sota_6sigma"]:
                print(f"ERROR: d={d} did not certify below prior SOTA at 6 sigma.", file=sys.stderr)
                sys.exit(1)

        elif fam in ("leech_reference", "leech_halfsplit_glued", "leech_coset_glued"):
            sched = QUICK_SCHEDULE_24_32 if quick else FULL_SCHEDULE_24_32
            n_samples, xchk_n, seed = sched[d]
            cmd = [
                exe_glu, "--json", fp,
                "--xchk", str(xchk_n), "--samples", str(n_samples),
                "--batches", "64", "--threads", str(threads),
                "--seed", str(seed), "--json-out", out_json,
            ]
            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                sys.exit(proc.returncode)
            with open(out_json, "r", encoding="utf-8") as rf:
                res = json.load(rf)
            if fam != "leech_reference":
                if not res["certified_below_sota_6sigma"]:
                    print(f"ERROR: d={d} did not certify below prior SOTA at 6 sigma.", file=sys.stderr)
                    sys.exit(1)
                if not res["certified_below_upper_6sigma"]:
                    print(f"ERROR: d={d} did not certify below Torquato upper bound at 6 sigma.", file=sys.stderr)
                    sys.exit(1)

        elif fam == "barnes_wall_reference":
            n_samples = 65536 if quick else 1048576
            xchk_n = 16 if quick else 64
            cmd = [
                exe_bw, "--json", fp,
                "--xchk", str(xchk_n), "--samples", str(n_samples),
                "--batches", "64", "--threads", str(threads),
                "--seed", "2026120832", "--json-out", out_json,
            ]
            proc = subprocess.run(cmd, env=env)
            if proc.returncode != 0:
                sys.exit(proc.returncode)
            with open(out_json, "r", encoding="utf-8") as rf:
                res = json.load(rf)
            if abs(res["G_hat"] - 0.06554942) > 4.5 * res["SE_cons"]:
                print(f"ERROR: BW32 benchmark G_hat={res['G_hat']} inconsistent with reference.", file=sys.stderr)
                sys.exit(1)
        else:
            raise ValueError(f"Unsupported family: {fam}")

    print("[STAGE 4/4] Verifying Agrell-Allen Theorem 4 product cascade (d = 33..47) ...")
    vc.verify_cascade(REPO_DIR, verbose=True)
    mode_lbl = "QUICK" if quick else "FULL"
    print(f"[ALL PASS - {mode_lbl}] Complete end-to-end verification succeeded in {time.time() - t0:.2f}s.")


def main():
    parser = argparse.ArgumentParser(
        description="Unified verification suite for lattice-quantizer-records (d = 17..47)."
    )
    parser.add_argument("paths", nargs="*", default=[os.path.join(REPO_DIR, "lattices")])
    parser.add_argument("--selftest", action="store_true",
                        help="Run positive controls, full-basis SE cross-checks, cascade check, and adversarial negative controls.")
    parser.add_argument("--algebra-only", action="store_true",
                        help="Run only exact zero-float algebraic verification + cascade check.")
    parser.add_argument("--quick", action="store_true",
                        help="Run fast full end-to-end verification of all 17 lattices + d=33..47 cascade (< 60s).")
    parser.add_argument("--full", action="store_true",
                        help="Run full high-sample production verification of all 17 lattices + d=33..47 cascade.")
    parser.add_argument("--threads", type=int, default=4,
                        help="Number of OpenMP threads for C++ verifiers (default: 4).")
    parser.add_argument("--build-dir", type=str, default="",
                        help="Optional directory for C++ compilation artifacts.")
    parser.add_argument("--cxx", type=str, default="g++",
                        help="C++17 compiler command (default: g++).")
    args = parser.parse_args()

    cert_files = collect_certificates(args.paths)

    if args.algebra_only:
        _, alg_results = run_algebra_all(cert_files)
        for r in alg_results:
            print(f"[PASS] d={r['dimension']:2d} {r['name']:24s} ({r['family']}) | {r['detail']}")
        vc.verify_cascade(REPO_DIR, verbose=True)
        return

    tmp_ctx = None
    if args.build_dir:
        build_dir = args.build_dir
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="lqr_verify_")
        build_dir = tmp_ctx.name

    try:
        if args.selftest:
            run_selftest(cert_files, build_dir, args.threads, args.cxx)
        elif args.full:
            run_mc_verification(cert_files, build_dir, args.threads, args.cxx, quick=False)
        else:
            run_mc_verification(cert_files, build_dir, args.threads, args.cxx, quick=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
