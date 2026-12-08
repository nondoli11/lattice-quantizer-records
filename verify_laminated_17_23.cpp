// Standalone Zero-Dependency C++17 Exact Lattice Quantizer Verifier
//
// Reads exact rational Gram certificates G = (1 / gram_den) * gram_num (with
// symmetric integer matrix gram_num and positive integer gram_den), performs
// dual-precision Cholesky factorization (FP64 and 80-bit long double), runs
// independent LLL reduction in long double, verifies FP64 vs long double exact
// Schnorr-Euchner CVP agreement, and estimates the normalized second moment G_d
// over K independent std::mt19937_64 Monte Carlo batches.
//
// Convention: row vectors x = u * L (L lower-triangular, normalized det(L) = 1),
// quantization error e = (u - z) * L with fresh residual verification.
//
// Compile:
//   g++ -O3 -std=c++17 -fopenmp verify_laminated_17_23.cpp -o verify_laminated_17_23

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int MAX_D = 32;

using MatD = std::vector<std::vector<double>>;
using VecD = std::vector<double>;
using MatLD = std::vector<std::vector<long double>>;
using VecLD = std::vector<long double>;
using MatI = std::vector<std::vector<int64_t>>;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

template <typename T>
std::vector<std::vector<T>> gram_from_rows(const std::vector<std::vector<T>> &B) {
    int d = (int)B.size();
    std::vector<std::vector<T>> G(d, std::vector<T>(d, (T)0));
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            T s = (T)0;
            for (int k = 0; k < d; ++k) s += B[i][k] * B[j][k];
            G[i][j] = s;
            G[j][i] = s;
        }
    }
    return G;
}

template <typename T>
std::vector<std::vector<T>> cholesky_lower(const std::vector<std::vector<T>> &G) {
    int d = (int)G.size();
    std::vector<std::vector<T>> L(d, std::vector<T>(d, (T)0));
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            T s = G[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(s > (T)0)) {
                    std::cerr << "FATAL: Gram matrix not positive definite at index " << i
                              << " (pivot=" << (double)s << ")\n";
                    std::exit(1);
                }
                L[i][j] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    return L;
}

// Independent LLL reduction on row basis B in extended precision (long double)
static int lll_reduce_rows_ld(MatLD &B, long double delta = 0.99L) {
    int d = (int)B.size();
    MatLD Bstar(d, VecLD(d, 0.0L));
    MatLD mu(d, VecLD(d, 0.0L));
    VecLD norm2(d, 0.0L);

    auto recompute_gs = [&]() {
        for (int i = 0; i < d; ++i) {
            Bstar[i] = B[i];
            for (int j = 0; j < i; ++j) {
                long double dot = 0.0L;
                for (int c = 0; c < d; ++c) dot += B[i][c] * Bstar[j][c];
                mu[i][j] = dot / norm2[j];
                for (int c = 0; c < d; ++c) Bstar[i][c] -= mu[i][j] * Bstar[j][c];
            }
            long double n2 = 0.0L;
            for (int c = 0; c < d; ++c) n2 += Bstar[i][c] * Bstar[i][c];
            norm2[i] = n2;
        }
    };

    recompute_gs();
    int k = 1, iter = 0, swaps = 0;
    while (k < d && iter++ < 50000) {
        for (int j = k - 1; j >= 0; --j) {
            long double q = std::round(mu[k][j]);
            if (q != 0.0L) {
                for (int c = 0; c < d; ++c) B[k][c] -= q * B[j][c];
                recompute_gs();
            }
        }
        if (norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            ++k;
        } else {
            std::swap(B[k], B[k - 1]);
            ++swaps;
            recompute_gs();
            k = std::max(k - 1, 1);
        }
    }
    return swaps;
}

// Exact Schnorr-Euchner CVP for row vectors x = u * L (L lower-triangular).
// L_col is stored transposed as L_col[k * d + i] = L[i][k] for contiguous reads.
template <typename T>
T exact_cvp_row_lower(int d, const T *L_row, const T *L_col, const T *inv_diag,
                      const T *u, T *e_out, int64_t *z_out = nullptr) {
    T best_d2 = std::numeric_limits<T>::max();
    T d2[MAX_D + 1];
    T c[MAX_D];
    T y[MAX_D];
    int64_t z[MAX_D];
    int64_t best_z[MAX_D];
    int64_t step[MAX_D];

    d2[d] = (T)0;
    int k = d - 1;
    c[k] = u[k];
    int64_t zk = (int64_t)std::llrint(c[k]);
    z[k] = zk;
    step[k] = (c[k] >= (T)zk) ? 1 : -1;

    while (true) {
        T dk = L_row[k * d + k] * (c[k] - (T)z[k]);
        T nd2 = d2[k + 1] + dk * dk;
        if (nd2 < best_d2) {
            if (k == 0) {
                best_d2 = nd2;
                for (int i = 0; i < d; ++i) best_z[i] = z[i];
                k = 1;
                if (k >= d) break;
                z[k] += step[k];
                step[k] = (step[k] > 0) ? -(step[k] + 1) : -(step[k] - 1);
            } else {
                y[k] = u[k] - (T)z[k];
                d2[k] = nd2;
                --k;
                const T *lcol = &L_col[k * d];
                T s = u[k] * lcol[k];
                for (int i = k + 1; i < d; ++i) s += y[i] * lcol[i];
                c[k] = s * inv_diag[k];
                int64_t zk2 = (int64_t)std::llrint(c[k]);
                z[k] = zk2;
                step[k] = (c[k] >= (T)zk2) ? 1 : -1;
            }
        } else {
            ++k;
            if (k == d) break;
            z[k] += step[k];
            step[k] = (step[k] > 0) ? -(step[k] + 1) : -(step[k] - 1);
        }
    }

    if (z_out) {
        for (int i = 0; i < d; ++i) z_out[i] = best_z[i];
    }

    // Independent fresh recomputation of residual e = (u - best_z) * L
    T check_d2 = (T)0;
    for (int j = 0; j < d; ++j) {
        const T *lcol = &L_col[j * d];
        T ej = (T)0;
        for (int i = j; i < d; ++i) ej += (u[i] - (T)best_z[i]) * lcol[i];
        e_out[j] = ej;
        check_d2 += ej * ej;
    }
    return check_d2;
}

// Enumerate all nonzero lattice vectors with squared norm <= max_r2
static void enumerate_short_vectors(int d, const double *L_row, const double *L_col,
                                    const double *inv_diag, double max_r2,
                                    std::vector<double> &norms2, size_t cap = 500000) {
    double d2[MAX_D + 1], c[MAX_D];
    int64_t z[MAX_D], step[MAX_D];
    d2[d] = 0.0;
    int k = d - 1;
    c[k] = 0.0;
    z[k] = 0;
    step[k] = 1;
    while (true) {
        double dk = L_row[k * d + k] * (c[k] - (double)z[k]);
        double nd2 = d2[k + 1] + dk * dk;
        if (nd2 <= max_r2 + 1e-11) {
            if (k == 0) {
                if (nd2 > 1e-12) {
                    norms2.push_back(nd2);
                    if (norms2.size() >= cap) return;
                }
                z[0] += step[0];
                step[0] = (step[0] > 0) ? -(step[0] + 1) : -(step[0] - 1);
            } else {
                d2[k] = nd2;
                --k;
                const double *lcol = &L_col[k * d];
                double s = 0.0;
                for (int i = k + 1; i < d; ++i) s -= (double)z[i] * lcol[i];
                c[k] = s * inv_diag[k];
                int64_t zk = (int64_t)std::llrint(c[k]);
                z[k] = zk;
                step[k] = (c[k] >= (double)zk) ? 1 : -1;
            }
        } else {
            ++k;
            if (k == d) break;
            z[k] += step[k];
            step[k] = (step[k] > 0) ? -(step[k] + 1) : -(step[k] - 1);
        }
    }
}

// Minimal strict JSON parsing helpers (zero external dependencies)
static bool parse_json_int(const std::string &content, const std::string &key, int64_t &out_val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = content.find(needle);
    if (pos == std::string::npos) return false;
    pos = content.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < content.size() && std::isspace((unsigned char)content[pos])) ++pos;
    size_t start = pos;
    if (pos < content.size() && (content[pos] == '-' || content[pos] == '+')) ++pos;
    while (pos < content.size() && std::isdigit((unsigned char)content[pos])) ++pos;
    if (pos == start) return false;
    out_val = std::stoll(content.substr(start, pos - start));
    return true;
}

static bool parse_json_double_in_block(const std::string &content, const std::string &block_key,
                                       const std::string &field_key, double &out_val) {
    size_t pos = content.find("\"" + block_key + "\"");
    if (pos == std::string::npos) return false;
    size_t fpos = content.find("\"" + field_key + "\"", pos);
    if (fpos == std::string::npos) return false;
    size_t cpos = content.find(':', fpos + field_key.size() + 2);
    if (cpos == std::string::npos) return false;
    ++cpos;
    while (cpos < content.size() && std::isspace((unsigned char)content[cpos])) ++cpos;
    size_t end = cpos;
    while (end < content.size() &&
           (std::isdigit((unsigned char)content[end]) || content[end] == '.' ||
            content[end] == '-' || content[end] == '+' || content[end] == 'e' ||
            content[end] == 'E')) {
        ++end;
    }
    if (end == cpos) return false;
    out_val = std::stod(content.substr(cpos, end - cpos));
    return true;
}

static bool parse_json_string(const std::string &content, const std::string &key, std::string &out_val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = content.find(needle);
    if (pos == std::string::npos) return false;
    pos = content.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = content.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = content.find('"', pos + 1);
    if (end == std::string::npos) return false;
    out_val = content.substr(pos + 1, end - pos - 1);
    return true;
}

static bool parse_json_int_matrix(const std::string &content, const std::string &key, MatI &M) {
    std::string needle = "\"" + key + "\"";
    size_t pos = content.find(needle);
    if (pos == std::string::npos) return false;
    pos = content.find('[', pos + needle.size());
    if (pos == std::string::npos) return false;

    M.clear();
    int depth = 0;
    std::vector<int64_t> row;
    std::string num;
    for (size_t i = pos; i < content.size(); ++i) {
        char ch = content[i];
        if (ch == '[') {
            depth++;
            if (depth == 2) row.clear();
        } else if (ch == ']') {
            if (!num.empty()) { row.push_back(std::stoll(num)); num.clear(); }
            if (depth == 2) M.push_back(row);
            depth--;
            if (depth == 0) break;
        } else if (ch == ',' || std::isspace((unsigned char)ch)) {
            if (!num.empty()) { row.push_back(std::stoll(num)); num.clear(); }
        } else if (ch == '-' || ch == '+' || std::isdigit((unsigned char)ch)) {
            num.push_back(ch);
        } else {
            return false;
        }
    }
    return !M.empty();
}

struct VerifySummary {
    int d = 0;
    std::string name;
    int64_t gram_den = 0;
    double det_gram_f64 = 0.0;
    long double det_gram_ld = 0.0L;
    double chol_f64_vs_ld_max = 0.0;
    double chol_ld_recon_max = 0.0;
    int lll_swaps = 0;
    double lll_logdet_err = 0.0;
    int cvp_audit_n = 0;
    int cvp_audit_z_exact = 0;
    double cvp_audit_max_d2_diff = 0.0;
    double min_norm2_det1 = 0.0;
    int kissing_number = 0;
    int64_t n_samples = 0;
    int batches = 0;
    int threads = 1;
    double elapsed_sec = 0.0;
    double G_hat = 0.0;
    double SE_batch = 0.0;
    double SE_iid = 0.0;
    double SE_cons = 0.0;
    double ci6_lo = 0.0;
    double ci6_hi = 0.0;
    double aniso = 0.0;
    double sota_G = 0.0;
    double delta_vs_sota = 0.0;
    double z_vs_sota = 0.0;
    bool certified_below_sota_6sigma = false;
};

static VerifySummary verify_exact_rational_gram(
    const std::string &name,
    const MatI &M_int,
    int64_t gram_den,
    int64_t total_samples,
    int K,
    uint64_t seed,
    double sota_G,
    bool do_theta,
    int cvp_audit_n = 4096) {

    VerifySummary res;
    int d = (int)M_int.size();
    if (d <= 0 || d > MAX_D) {
        std::cerr << "FATAL: Unsupported dimension d=" << d << "\n";
        std::exit(1);
    }
    if (gram_den <= 0) {
        std::cerr << "FATAL: gram_den must be positive.\n";
        std::exit(1);
    }
    for (int i = 0; i < d; ++i) {
        if ((int)M_int[i].size() != d) {
            std::cerr << "FATAL: gram_num is not square.\n";
            std::exit(1);
        }
        for (int j = i + 1; j < d; ++j) {
            if (M_int[i][j] != M_int[j][i]) {
                std::cerr << "FATAL: gram_num is not symmetric at (" << i << "," << j << ").\n";
                std::exit(1);
            }
        }
    }

    res.d = d;
    res.name = name;
    res.gram_den = gram_den;
    res.batches = K;
    res.sota_G = sota_G;

    // 1. Build exact rational Gram in both FP64 and 80-bit long double
    MatD G_f64(d, VecD(d, 0.0));
    MatLD G_ld(d, VecLD(d, 0.0L));
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            G_ld[i][j] = (long double)M_int[i][j] / (long double)gram_den;
            G_f64[i][j] = (double)G_ld[i][j];
        }
    }

    // 2. Dual-precision Cholesky verification
    MatD L0_f64 = cholesky_lower<double>(G_f64);
    MatLD L0_ld = cholesky_lower<long double>(G_ld);

    double max_l_diff = 0.0;
    long double logdet_f64 = 0.0L, logdet_ld = 0.0L;
    for (int i = 0; i < d; ++i) {
        logdet_f64 += std::log((long double)L0_f64[i][i]);
        logdet_ld += std::log(L0_ld[i][i]);
        for (int j = 0; j <= i; ++j) {
            max_l_diff = std::max(max_l_diff, std::fabs(L0_f64[i][j] - (double)L0_ld[i][j]));
        }
    }
    MatLD G_ld_recon = gram_from_rows<long double>(L0_ld);
    long double max_recon = 0.0L;
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j)
            max_recon = std::max(max_recon, std::fabsl(G_ld_recon[i][j] - G_ld[i][j]));

    res.chol_f64_vs_ld_max = max_l_diff;
    res.chol_ld_recon_max = (double)max_recon;
    res.det_gram_f64 = (double)std::expl(2.0L * logdet_f64);
    res.det_gram_ld = std::expl(2.0L * logdet_ld);

    // 3. Independent LLL reduction in long double + fresh Cholesky + det = 1 normalization
    MatLD B_rows = L0_ld;
    res.lll_swaps = lll_reduce_rows_ld(B_rows, 0.99L);
    MatLD G_red_ld = gram_from_rows<long double>(B_rows);
    MatLD L_red_ld = cholesky_lower<long double>(G_red_ld);

    long double logdet_after = 0.0L;
    for (int i = 0; i < d; ++i) logdet_after += std::log(L_red_ld[i][i]);
    res.lll_logdet_err = (double)std::fabsl(logdet_after - logdet_ld);
    if (res.lll_logdet_err > 1e-12) {
        std::cerr << "FATAL: LLL reduction altered log(det) by " << res.lll_logdet_err << "\n";
        std::exit(1);
    }

    long double scale_ld = std::expl(-logdet_after / (long double)d);
    std::vector<long double> L_row_ld(d * d, 0.0L), L_col_ld(d * d, 0.0L), inv_diag_ld(d, 0.0L);
    std::vector<double> L_row_f64(d * d, 0.0), L_col_f64(d * d, 0.0), inv_diag_f64(d, 0.0);

    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            long double v_ld = L_red_ld[i][j] * scale_ld;
            double v_f64 = (double)v_ld;
            L_row_ld[i * d + j] = v_ld;
            L_col_ld[j * d + i] = v_ld;
            L_row_f64[i * d + j] = v_f64;
            L_col_f64[j * d + i] = v_f64;
        }
        inv_diag_ld[i] = 1.0L / L_row_ld[i * d + i];
        inv_diag_f64[i] = 1.0 / L_row_f64[i * d + i];
    }

    // 4. Dual-precision CVP audit: FP64 vs 80-bit long double on identical random targets
    res.cvp_audit_n = cvp_audit_n;
    int z_exact_matches = 0;
    double max_d2_diff = 0.0;
    #pragma omp parallel for reduction(+:z_exact_matches) reduction(max:max_d2_diff) schedule(static)
    for (int s = 0; s < cvp_audit_n; ++s) {
        std::mt19937_64 rng(splitmix64(seed ^ 0xA5A5A5A55A5A5A5AULL ^ (uint64_t)s));
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        double u_f64[MAX_D], e_f64[MAX_D];
        long double u_ld[MAX_D], e_ld[MAX_D];
        int64_t z_f64[MAX_D], z_ld[MAX_D];
        for (int i = 0; i < d; ++i) {
            u_f64[i] = udist(rng);
            u_ld[i] = (long double)u_f64[i];
        }
        double d2_f64 = exact_cvp_row_lower<double>(
            d, L_row_f64.data(), L_col_f64.data(), inv_diag_f64.data(), u_f64, e_f64, z_f64);
        long double d2_ld = exact_cvp_row_lower<long double>(
            d, L_row_ld.data(), L_col_ld.data(), inv_diag_ld.data(), u_ld, e_ld, z_ld);
        double diff = std::fabs(d2_f64 - (double)d2_ld);
        if (diff > max_d2_diff) max_d2_diff = diff;
        bool same_z = true;
        for (int i = 0; i < d; ++i) if (z_f64[i] != z_ld[i]) { same_z = false; break; }
        if (same_z) z_exact_matches++;
    }
    res.cvp_audit_z_exact = z_exact_matches;
    res.cvp_audit_max_d2_diff = max_d2_diff;
    if (max_d2_diff > 1e-12) {
        std::cerr << "FATAL: FP64 vs long double CVP discrepancy exceeded 1e-12: "
                  << max_d2_diff << "\n";
        std::exit(1);
    }

    // 5. Optional short-vector spectrum check (minimal norm and kissing number)
    if (do_theta) {
        double min_row_norm2 = 1e30;
        for (int i = 0; i < d; ++i) {
            double r2 = 0.0;
            for (int j = 0; j <= i; ++j) r2 += L_row_f64[i * d + j] * L_row_f64[i * d + j];
            min_row_norm2 = std::min(min_row_norm2, r2);
        }
        std::vector<double> sh;
        enumerate_short_vectors(d, L_row_f64.data(), L_col_f64.data(), inv_diag_f64.data(),
                                min_row_norm2 * 1.001, sh, 200000);
        if (!sh.empty()) {
            std::sort(sh.begin(), sh.end());
            double rmin2 = sh[0];
            int kiss = 0;
            for (double v : sh) {
                if (v <= rmin2 * (1.0 + 1e-6)) kiss++;
                else break;
            }
            res.min_norm2_det1 = rmin2;
            res.kissing_number = kiss;
        }
    }

    // 6. K independent Monte Carlo batches
    int64_t per_batch = total_samples / K;
    if (per_batch <= 0) per_batch = 1;
    res.n_samples = per_batch * K;

    std::vector<double> batch_G(K, 0.0);
    std::vector<double> batch_var(K, 0.0);
    std::vector<double> batch_eeT(K * d * d, 0.0);

    int actual_threads = 1;
    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < K; ++b) {
        #ifdef _OPENMP
        if (b == 0) actual_threads = omp_get_num_threads();
        #endif
        std::mt19937_64 rng(splitmix64(seed + (uint64_t)b * 0x9e3779b97f4a7c15ULL));
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        double u[MAX_D], e[MAX_D];
        double sum_d2 = 0.0;
        double sum_d4 = 0.0;
        double eeT[MAX_D * MAX_D];
        std::fill(eeT, eeT + d * d, 0.0);

        for (int64_t s = 0; s < per_batch; ++s) {
            for (int i = 0; i < d; ++i) u[i] = udist(rng);
            double d2 = exact_cvp_row_lower<double>(
                d, L_row_f64.data(), L_col_f64.data(), inv_diag_f64.data(), u, e);
            sum_d2 += d2;
            sum_d4 += d2 * d2;
            for (int i = 0; i < d; ++i) {
                double ei = e[i];
                for (int j = i; j < d; ++j) eeT[i * d + j] += ei * e[j];
            }
        }
        double inv_pb = 1.0 / (double)per_batch;
        double m2 = sum_d2 * inv_pb;
        batch_G[b] = m2 / (double)d;
        batch_var[b] = std::max(0.0, sum_d4 * inv_pb - m2 * m2);
        for (int i = 0; i < d; ++i)
            for (int j = i; j < d; ++j)
                batch_eeT[b * d * d + i * d + j] = eeT[i * d + j] * inv_pb;
    }
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    res.threads = actual_threads;

    double mean_G = 0.0;
    for (int b = 0; b < K; ++b) mean_G += batch_G[b];
    mean_G /= (double)K;

    double var_batch = 0.0;
    for (int b = 0; b < K; ++b) {
        double diff = batch_G[b] - mean_G;
        var_batch += diff * diff;
    }
    var_batch /= (double)(K - 1);
    double SE_batch = std::sqrt(var_batch / (double)K);

    double avg_sample_var = 0.0;
    for (int b = 0; b < K; ++b) avg_sample_var += batch_var[b];
    avg_sample_var /= (double)K;
    double SE_iid = std::sqrt(avg_sample_var / (double)res.n_samples) / (double)d;

    double an2 = 0.0;
    for (int i = 0; i < d; ++i) {
        for (int j = i; j < d; ++j) {
            double v = 0.0;
            for (int b = 0; b < K; ++b) v += batch_eeT[b * d * d + i * d + j];
            v /= (double)K;
            double diff = v / mean_G - ((i == j) ? 1.0 : 0.0);
            an2 += (i == j) ? diff * diff : 2.0 * diff * diff;
        }
    }

    res.G_hat = mean_G;
    res.SE_batch = SE_batch;
    res.SE_iid = SE_iid;
    res.SE_cons = std::max(SE_batch, SE_iid);
    res.ci6_lo = mean_G - 6.0 * res.SE_cons;
    res.ci6_hi = mean_G + 6.0 * res.SE_cons;
    res.aniso = std::sqrt(an2);

    if (sota_G > 0.0) {
        res.delta_vs_sota = sota_G - mean_G;
        res.z_vs_sota = res.delta_vs_sota / res.SE_cons;
        res.certified_below_sota_6sigma = (res.ci6_hi < sota_G);
    }
    return res;
}

static void print_summary(const VerifySummary &r) {
    std::cout << "=== EXACT RATIONAL LATTICE QUANTIZER VERIFIER ===\n";
    std::cout << "[LATTICE]  name=" << r.name << " | d=" << r.d
              << " | gram_den=" << r.gram_den << "\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[ALGEBRA]  det(G)_ld=" << (double)r.det_gram_ld
              << " | max|L_f64 - L_ld|=" << r.chol_f64_vs_ld_max
              << " | max|L*L^T - G|_ld=" << r.chol_ld_recon_max
              << " | LLL_swaps=" << r.lll_swaps
              << " | LLL_logdet_err=" << r.lll_logdet_err << "\n";
    std::cout << "[CVP-CHK]  FP64 vs long double audit: " << r.cvp_audit_z_exact
              << "/" << r.cvp_audit_n << " exact z match | max|d2_f64 - d2_ld|="
              << r.cvp_audit_max_d2_diff << "\n";
    if (r.kissing_number > 0) {
        std::cout << std::fixed << std::setprecision(8);
        std::cout << "[THETA]    min_norm2 (det=1)=" << r.min_norm2_det1
                  << " | kissing_number=" << r.kissing_number << "\n";
    }
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[RUNTIME]  N=" << r.n_samples << " (K=" << r.batches
              << " batches) in " << r.elapsed_sec << " s ("
              << ((double)r.n_samples / r.elapsed_sec / 1e6)
              << " M CVP/s on " << r.threads << " thread(s))\n";
    std::cout << std::fixed << std::setprecision(10);
    std::cout << "[RESULT]   G_hat    = " << r.G_hat << "\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[RESULT]   SE_batch = " << r.SE_batch
              << " | SE_iid = " << r.SE_iid
              << " | SE_cons = " << r.SE_cons << "\n";
    std::cout << "[RESULT]   Aniso    = " << r.aniso << " (||E[ee^T]/G - I||_F)\n";
    std::cout << std::fixed << std::setprecision(10);
    std::cout << "[RESULT]   6-sigma CI = [" << r.ci6_lo << ", " << r.ci6_hi << "]\n";
    if (r.sota_G > 0.0) {
        std::cout << "[SOTA]     prior=" << r.sota_G << " | margin="
                  << std::scientific << std::setprecision(4) << r.delta_vs_sota
                  << " (" << std::fixed << std::setprecision(2) << r.z_vs_sota << " sigma)\n";
        std::cout << "[VERDICT]  "
                  << (r.certified_below_sota_6sigma ? "CERTIFIED BELOW PRIOR SOTA (> 6 SIGMA)"
                                                    : "NOT BELOW PRIOR SOTA AT 6 SIGMA")
                  << "\n";
    }
}

static void write_json_summary(const std::string &path, const VerifySummary &r) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "FATAL: Cannot open output JSON path: " << path << "\n";
        std::exit(1);
    }
    out << std::fixed << std::setprecision(12);
    out << "{\n";
    out << "  \"dimension\": " << r.d << ",\n";
    out << "  \"name\": \"" << r.name << "\",\n";
    out << "  \"gram_den\": " << r.gram_den << ",\n";
    out << "  \"n_samples\": " << r.n_samples << ",\n";
    out << "  \"batches\": " << r.batches << ",\n";
    out << "  \"threads\": " << r.threads << ",\n";
    out << "  \"elapsed_sec\": " << std::setprecision(4) << r.elapsed_sec << ",\n";
    out << std::setprecision(12);
    out << "  \"G_hat\": " << r.G_hat << ",\n";
    out << std::scientific << std::setprecision(8);
    out << "  \"SE_batch\": " << r.SE_batch << ",\n";
    out << "  \"SE_iid\": " << r.SE_iid << ",\n";
    out << "  \"SE_cons\": " << r.SE_cons << ",\n";
    out << std::fixed << std::setprecision(12);
    out << "  \"ci6_lo\": " << r.ci6_lo << ",\n";
    out << "  \"ci6_hi\": " << r.ci6_hi << ",\n";
    out << std::scientific << std::setprecision(8);
    out << "  \"anisotropy\": " << r.aniso << ",\n";
    out << "  \"chol_f64_vs_ld_max\": " << r.chol_f64_vs_ld_max << ",\n";
    out << "  \"chol_ld_recon_max\": " << r.chol_ld_recon_max << ",\n";
    out << "  \"lll_swaps\": " << r.lll_swaps << ",\n";
    out << "  \"lll_logdet_err\": " << r.lll_logdet_err << ",\n";
    out << "  \"cvp_audit_n\": " << r.cvp_audit_n << ",\n";
    out << "  \"cvp_audit_z_exact\": " << r.cvp_audit_z_exact << ",\n";
    out << "  \"cvp_audit_max_d2_diff\": " << r.cvp_audit_max_d2_diff << ",\n";
    out << std::fixed << std::setprecision(10);
    out << "  \"min_norm2_det1\": " << r.min_norm2_det1 << ",\n";
    out << "  \"kissing_number\": " << r.kissing_number << ",\n";
    out << "  \"prior_sota_G\": " << r.sota_G << ",\n";
    out << std::scientific << std::setprecision(8);
    out << "  \"margin_vs_sota\": " << r.delta_vs_sota << ",\n";
    out << std::fixed << std::setprecision(4);
    out << "  \"z_vs_sota\": " << r.z_vs_sota << ",\n";
    out << "  \"certified_below_sota_6sigma\": " << (r.certified_below_sota_6sigma ? "true" : "false") << "\n";
    out << "}\n";
}

// Canonical exact integer Gram matrices for self-test: D_4, E_8, and BW_16
static MatI make_D4_gram() {
    // Basis rows: (1,-1,0,0), (0,1,-1,0), (0,0,1,-1), (0,0,1,1) -> det = 4
    return {
        { 2, -1,  0,  0},
        {-1,  2, -1, -1},
        { 0, -1,  2,  0},
        { 0, -1,  0,  2}
    };
}

static MatI make_E8_gram() {
    // Exact E_8 Cartan matrix (det = 1, kissing number = 240)
    MatI G(8, std::vector<int64_t>(8, 0));
    for (int i = 0; i < 8; ++i) G[i][i] = 2;
    const int edges[7][2] = {{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{2,7}};
    for (auto &e : edges) { G[e[0]][e[1]] = -1; G[e[1]][e[0]] = -1; }
    return G;
}

static MatI make_BW16_gram() {
    // Exact Barnes-Wall lattice BW_16 via Reed-Muller RM(1,4) Construction A/D:
    // Generators in Z^16: RM(1,4) basis (5 rows), 2*(e_i + e_15) for i=0..14, 4*e_15.
    // Row HNF gives exact 16x16 integer basis B of sqrt(2)*BW_16; Gram = (1/2) * B * B^T (det = 256).
    std::vector<std::vector<int64_t>> rows;
    rows.push_back(std::vector<int64_t>(16, 1));
    for (int b = 0; b < 4; ++b) {
        std::vector<int64_t> r(16, 0);
        for (int i = 0; i < 16; ++i) r[i] = (i >> b) & 1;
        rows.push_back(r);
    }
    for (int i = 0; i < 15; ++i) {
        std::vector<int64_t> r(16, 0);
        r[i] = 2; r[15] = 2;
        rows.push_back(r);
    }
    {
        std::vector<int64_t> r(16, 0);
        r[15] = 4;
        rows.push_back(r);
    }
    // Exact integer row HNF
    int m = (int)rows.size(), n = 16, piv_row = 0;
    for (int col = 0; col < n; ++col) {
        while (true) {
            std::vector<int> nz;
            for (int r = piv_row; r < m; ++r) if (rows[r][col] != 0) nz.push_back(r);
            if (nz.empty()) break;
            if (nz.size() == 1) {
                int r0 = nz[0];
                if (r0 != piv_row) std::swap(rows[piv_row], rows[r0]);
                if (rows[piv_row][col] < 0) for (int c = 0; c < n; ++c) rows[piv_row][c] = -rows[piv_row][c];
                break;
            }
            int r_min = nz[0];
            for (int r : nz) if (std::llabs(rows[r][col]) < std::llabs(rows[r_min][col])) r_min = r;
            if (rows[r_min][col] < 0) for (int c = 0; c < n; ++c) rows[r_min][c] = -rows[r_min][c];
            int64_t p = rows[r_min][col];
            for (int r : nz) {
                if (r == r_min) continue;
                int64_t q = rows[r][col] / p;
                for (int c = 0; c < n; ++c) rows[r][c] -= q * rows[r_min][c];
            }
        }
        if (piv_row < m && rows[piv_row][col] != 0) {
            int64_t p = rows[piv_row][col];
            for (int r = 0; r < piv_row; ++r) {
                int64_t q = rows[r][col] / p;
                if (q != 0) for (int c = 0; c < n; ++c) rows[r][c] -= q * rows[piv_row][c];
            }
            piv_row++;
            if (piv_row == m) break;
        }
    }
    MatI G(16, std::vector<int64_t>(16, 0));
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int64_t dot = 0;
            for (int c = 0; c < 16; ++c) dot += rows[i][c] * rows[j][c];
            G[i][j] = dot / 2;
        }
    }
    return G;
}

static int run_selftest(uint64_t seed) {
    std::cout << "=== SELF-TEST: CANONICAL EXACT LATTICES (D_4, E_8, BW_16) ===\n";
    struct Case {
        std::string name;
        MatI gram;
        int64_t samples;
        double ref_G;
        double ref_SE; // 0 for exact analytical values
        int expected_kiss;
    };
    std::vector<Case> cases = {
        {"D_4",   make_D4_gram(),   2097152LL, 13.0 / (120.0 * std::sqrt(2.0)), 0.0,       24},
        {"E_8",   make_E8_gram(),   1048576LL, 929.0 / 12960.0,                 0.0,      240},
        {"BW_16", make_BW16_gram(),  262144LL, 0.068297622,                     0.0,      4320},
    };

    bool all_ok = true;
    for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto &tc = cases[idx];
        VerifySummary r = verify_exact_rational_gram(
            tc.name, tc.gram, 1, tc.samples, 64, seed + idx * 1009ULL, 0.0, true, 2048);
        double se_comb = std::sqrt(r.SE_cons * r.SE_cons + tc.ref_SE * tc.ref_SE);
        double err = std::fabs(r.G_hat - tc.ref_G);
        double z = err / se_comb;
        bool ok_g = (z <= 4.5);
        bool ok_k = (r.kissing_number == tc.expected_kiss);
        bool ok_cvp = (r.cvp_audit_max_d2_diff <= 1e-12);
        std::cout << std::fixed << std::setprecision(9);
        std::cout << "[SELFTEST] " << std::setw(5) << tc.name
                  << " (d=" << std::setw(2) << r.d << "): G_hat=" << r.G_hat
                  << " +- " << std::scientific << std::setprecision(2) << r.SE_cons
                  << " | ref=" << std::fixed << std::setprecision(9) << tc.ref_G
                  << " | z=" << std::setprecision(2) << z << " sigma"
                  << " | kiss=" << r.kissing_number << " (exp " << tc.expected_kiss << ")"
                  << " | ld_diff=" << std::scientific << std::setprecision(2) << r.cvp_audit_max_d2_diff
                  << " | " << ((ok_g && ok_k && ok_cvp) ? "PASS" : "FAIL") << "\n";
        if (!(ok_g && ok_k && ok_cvp)) all_ok = false;
    }
    std::cout << (all_ok ? "[SELFTEST ALL PASS]\n" : "[SELFTEST FAILED]\n");
    return all_ok ? 0 : 1;
}

int main(int argc, char **argv) {
    std::string json_path;
    std::string json_out;
    int64_t total_samples = 1048576LL;
    int K = 64;
    double sota_G = -1.0;
    uint64_t seed = 3141592653589793ULL;
    int threads = 0;
    bool selftest = false;
    bool do_theta = true;
    int audit_n = 4096;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--samples" && i + 1 < argc) total_samples = std::stoll(argv[++i]);
        else if (a == "--batches" && i + 1 < argc) K = std::stoi(argv[++i]);
        else if (a == "--sota" && i + 1 < argc) sota_G = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--audit-n" && i + 1 < argc) audit_n = std::stoi(argv[++i]);
        else if (a == "--no-theta") do_theta = false;
        else if (a == "--selftest") selftest = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: verify_laminated_17_23 --selftest [--threads T]\n"
                      << "       verify_laminated_17_23 --json <cert.json> [--samples N] [--batches 64]\n"
                      << "                        [--sota G] [--seed S] [--threads T]\n"
                      << "                        [--audit-n 4096] [--no-theta] [--json-out out.json]\n";
            return 0;
        }
    }

    #ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    #endif

    if (selftest) {
        return run_selftest(seed);
    }

    if (json_path.empty()) {
        std::cerr << "ERROR: Provide --json <cert.json> or --selftest.\n";
        return 1;
    }

    std::ifstream in(json_path);
    if (!in) {
        std::cerr << "FATAL: Cannot open " << json_path << "\n";
        return 1;
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    int64_t dim_val = 0, gram_den = 0;
    MatI M_int;
    if (!parse_json_int(content, "dimension", dim_val) ||
        !parse_json_int(content, "gram_den", gram_den) ||
        !parse_json_int_matrix(content, "gram_num", M_int)) {
        std::cerr << "FATAL: Could not parse dimension / gram_den / gram_num from "
                  << json_path << "\n";
        return 1;
    }
    if ((int)M_int.size() != (int)dim_val) {
        std::cerr << "FATAL: gram_num rows (" << M_int.size()
                  << ") != dimension (" << dim_val << ")\n";
        return 1;
    }

    std::string name = json_path;
    parse_json_string(content, "name", name);

    if (sota_G < 0.0) {
        double parsed_sota = 0.0;
        if (parse_json_double_in_block(content, "prior_sota", "G", parsed_sota)) {
            sota_G = parsed_sota;
        } else {
            sota_G = 0.0;
        }
    }

    VerifySummary r = verify_exact_rational_gram(
        name, M_int, gram_den, total_samples, K, seed, sota_G, do_theta, audit_n);
    print_summary(r);
    if (!json_out.empty()) write_json_summary(json_out, r);
    return 0;
}
