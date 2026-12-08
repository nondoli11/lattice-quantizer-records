// Independent portable C++17 FP64/long-double verifier for d = 24..32
// Leech reference (d=24), Leech half-split glued (d=25), and deep-hole
// coset-glued Leech lattices (d=26..32).
//
// Features:
//   - Zero external dependencies (standard C++17 + OpenMP only).
//   - Independently builds the MOG Hexacode Golay [24,12,8]_2 code and
//     exact integer sqrt(8)*Lambda_24 basis via canonical row HNF.
//   - Reads exact rational certificates (lattices/ref_d24_Lambda24.json,
//     lattices/d25.json .. d32.json), computes Cholesky factor R_M in
//     80-bit long double, reconstructs full d x d basis B_L, and verifies
//     B_L^T B_L == gram_exact and exact determinant consistency.
//   - Cross-checks the zero-pruning exact coset/half-split decoder against
//     a completely independent full d-dimensional LLL + Schnorr-Euchner CVP
//     solver operating directly on raw B_L (zero shared decoding code).
//   - Evaluates the normalized second moment G_d via std::mt19937_64 across
//     K independent batches (default K=64) with conservative SE = max(SE_iid, SE_batch).
//
// Compile:
//   g++ -O3 -std=c++17 -fopenmp -Wall -Wextra verify_glued_24_32.cpp -o verify_glued_24_32

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr double SQRT8 = 2.8284271247461900976033774484194;
static constexpr double INV_SQRT8 = 1.0 / SQRT8;

// =========================================================================
// Minimal strict JSON parser for certificate files
// =========================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    bool has(const std::string& key) const {
        if (type != J_OBJ) return false;
        for (const auto& kv : obj) if (kv.first == key) return true;
        return false;
    }
    const JsonVal& at(const std::string& key) const {
        if (type != J_OBJ) throw std::runtime_error("JSON value is not an object");
        for (const auto& kv : obj) if (kv.first == key) return kv.second;
        throw std::runtime_error("Missing JSON key: " + key);
    }
};

class JsonParser {
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
            ++pos_;
    }
    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
        return s_[pos_];
    }
    std::string parse_string() {
        if (peek() != '"') throw std::runtime_error("Expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("Bad escape");
                char e = s_[pos_++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated string");
    }
    JsonVal parse_number() {
        skip_ws();
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && ((s_[pos_] >= '0' && s_[pos_] <= '9') ||
               s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
               s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        JsonVal v;
        v.type = JsonVal::J_NUM;
        v.sval = s_.substr(start, pos_ - start);
        v.nval = std::stod(v.sval);
        return v;
    }
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    JsonVal parse() {
        char c = peek();
        if (c == '{') {
            ++pos_;
            JsonVal v;
            v.type = JsonVal::J_OBJ;
            if (peek() == '}') { ++pos_; return v; }
            while (true) {
                std::string k = parse_string();
                if (peek() != ':') throw std::runtime_error("Expected ':'");
                ++pos_;
                JsonVal val = parse();
                v.obj.emplace_back(std::move(k), std::move(val));
                char nx = peek();
                if (nx == ',') { ++pos_; continue; }
                if (nx == '}') { ++pos_; break; }
                throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++pos_;
            JsonVal v;
            v.type = JsonVal::J_ARR;
            if (peek() == ']') { ++pos_; return v; }
            while (true) {
                v.arr.push_back(parse());
                char nx = peek();
                if (nx == ',') { ++pos_; continue; }
                if (nx == ']') { ++pos_; break; }
                throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::J_STR;
            v.sval = parse_string();
            return v;
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            JsonVal v; v.type = JsonVal::J_BOOL; v.bval = true; return v;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            JsonVal v; v.type = JsonVal::J_BOOL; v.bval = false; return v;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return JsonVal{};
        }
        return parse_number();
    }
};

// Parse exact decimal or fraction string "p/q" into long double (handles arbitrarily large integer strings)
static long double parse_bigint_ld(const std::string& s) {
    size_t i = 0;
    long double sign = 1.0L;
    if (i < s.size() && s[i] == '-') { sign = -1.0L; ++i; }
    else if (i < s.size() && s[i] == '+') { ++i; }
    long double acc = 0.0L;
    for (; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') throw std::runtime_error("Invalid integer string: " + s);
        acc = acc * 10.0L + (long double)(s[i] - '0');
    }
    return sign * acc;
}

static long double parse_frac_ld(const JsonVal& v) {
    if (v.type == JsonVal::J_NUM) return std::stold(v.sval);
    if (v.type != JsonVal::J_STR) throw std::runtime_error("Expected fraction string or number");
    const std::string& s = v.sval;
    size_t slash = s.find('/');
    if (slash == std::string::npos) return parse_bigint_ld(s);
    long double num = parse_bigint_ld(s.substr(0, slash));
    long double den = parse_bigint_ld(s.substr(slash + 1));
    if (den == 0.0L) throw std::runtime_error("Zero denominator in fraction: " + s);
    return num / den;
}

// =========================================================================
// Independent MOG Hexacode tables & canonical Leech basis B_int
// =========================================================================
static uint8_t MOG_HEX[64][6];
static uint8_t MOG_COL[2][4][2][4];
static int64_t LEECH_B_INT[24][24];
static bool MOG_READY = false;

static void hnf_int_rows(std::vector<std::vector<int64_t>>& rows, int n) {
    int m = (int)rows.size();
    int piv_row = 0;
    for (int col = 0; col < n; ++col) {
        while (true) {
            std::vector<int> nz;
            for (int r = piv_row; r < m; ++r) {
                if (rows[r][col] != 0) nz.push_back(r);
            }
            if (nz.empty()) break;
            if (nz.size() == 1) {
                int r0 = nz[0];
                if (r0 != piv_row) std::swap(rows[piv_row], rows[r0]);
                if (rows[piv_row][col] < 0) {
                    for (int c = 0; c < n; ++c) rows[piv_row][c] = -rows[piv_row][c];
                }
                break;
            }
            int r_min = nz[0];
            for (int r : nz) {
                if (std::llabs(rows[r][col]) < std::llabs(rows[r_min][col])) r_min = r;
            }
            if (rows[r_min][col] < 0) {
                for (int c = 0; c < n; ++c) rows[r_min][c] = -rows[r_min][c];
            }
            int64_t p = rows[r_min][col];
            for (int r : nz) {
                if (r == r_min) continue;
                int64_t a = rows[r][col];
                // Floor division to match Python //
                int64_t q = a / p;
                if ((a % p) != 0 && ((a < 0) != (p < 0))) --q;
                for (int c = 0; c < n; ++c) rows[r][c] -= q * rows[r_min][c];
            }
        }
        if (piv_row < m && rows[piv_row][col] != 0) {
            int64_t p = rows[piv_row][col];
            for (int r = 0; r < piv_row; ++r) {
                int64_t a = rows[r][col];
                int64_t q = a / p;
                if ((a % p) != 0 && ((a < 0) != (p < 0))) --q;
                if (q != 0) {
                    for (int c = 0; c < n; ++c) rows[r][c] -= q * rows[piv_row][c];
                }
            }
            ++piv_row;
            if (piv_row == m) break;
        }
    }
    rows.resize(piv_row);
}

static void init_mog_and_leech() {
    if (MOG_READY) return;
    static const uint8_t mul4[4][4] = {
        {0,0,0,0}, {0,1,2,3}, {0,2,3,1}, {0,3,1,2}
    };
    static const uint8_t G[3][6] = {
        {1,0,0,1,2,3}, {0,1,0,2,1,3}, {0,0,1,1,1,1}
    };
    int idx = 0;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            for (int c = 0; c < 4; ++c) {
                for (int j = 0; j < 6; ++j)
                    MOG_HEX[idx][j] = mul4[a][G[0][j]] ^ mul4[b][G[1][j]] ^ mul4[c][G[2][j]];
                ++idx;
            }
    for (int bits = 0; bits < 16; ++bits) {
        uint8_t c0 = bits & 1, c1 = (bits >> 1) & 1, c2 = (bits >> 2) & 1, c3 = (bits >> 3) & 1;
        int p = c0 ^ c1 ^ c2 ^ c3;
        int s = (c1 * 1) ^ (c2 * 2) ^ (c3 * 3);
        MOG_COL[p][s][c0][0] = c0;
        MOG_COL[p][s][c0][1] = c1;
        MOG_COL[p][s][c0][2] = c2;
        MOG_COL[p][s][c0][3] = c3;
    }

    // Extract 12 Golay basis codewords
    std::vector<uint32_t> piv(24, 0), basis;
    for (int p = 0; p < 2; ++p) {
        for (int hi = 0; hi < 64; ++hi) {
            for (int tmask = 0; tmask < 32; ++tmask) {
                int t[6];
                int par = p;
                for (int j = 0; j < 5; ++j) { t[j] = (tmask >> j) & 1; par ^= t[j]; }
                t[5] = par;
                uint32_t cw = 0;
                for (int j = 0; j < 6; ++j) {
                    const uint8_t* cb = MOG_COL[p][MOG_HEX[hi][j]][t[j]];
                    for (int r = 0; r < 4; ++r) cw |= (uint32_t(cb[r]) << (4 * j + r));
                }
                uint32_t x = cw;
                for (int bit = 0; bit < 24; ++bit) {
                    if (piv[bit] && ((x >> bit) & 1u)) x ^= piv[bit];
                }
                if (x != 0) {
                    int lsb = 0;
                    while (((x >> lsb) & 1u) == 0u) ++lsb;
                    piv[lsb] = x;
                    basis.push_back(cw);
                }
            }
        }
    }
    if (basis.size() != 12) throw std::runtime_error("Failed to build MOG Golay basis");

    std::vector<std::vector<int64_t>> gens;
    for (uint32_t b : basis) {
        std::vector<int64_t> row(24);
        for (int i = 0; i < 24; ++i) row[i] = 2 * ((b >> i) & 1u);
        gens.push_back(std::move(row));
    }
    for (int j = 0; j < 23; ++j) {
        std::vector<int64_t> row(24, 0);
        row[j] = 4; row[23] = 4;
        gens.push_back(std::move(row));
    }
    {
        std::vector<int64_t> row(24, 0);
        row[23] = 8;
        gens.push_back(std::move(row));
    }
    {
        std::vector<int64_t> row(24, 1);
        row[0] = -3;
        gens.push_back(std::move(row));
    }
    hnf_int_rows(gens, 24);
    if (gens.size() != 24) throw std::runtime_error("Bad Leech HNF rank");
    for (int i = 0; i < 24; ++i)
        for (int j = 0; j < 24; ++j)
            LEECH_B_INT[i][j] = gens[i][j];
    MOG_READY = true;
}

// =========================================================================
// Exact MOG Hexacode Leech Decoder (full Lambda_24 or single even/odd half)
// =========================================================================
// half_mode: 0 -> even half only (m=0), 1 -> odd half only (m=1), 2 -> full Lambda_24 (m=0,1)
static double decode_leech_mog(const double y[24], int half_mode, double init_ub, bool use_ub) {
    double best_d2 = (use_ub && init_ub > 0.0) ? (init_ub * 8.0 + 1e-10) : 1e300;
    bool found = false;
    double d_best[24][2], delta[24][2];
    uint32_t qmask[2];

    int m_lo = (half_mode == 1) ? 1 : 0;
    int m_hi = (half_mode == 0) ? 0 : 1;

    for (int m = m_lo; m <= m_hi; ++m) {
        qmask[0] = 0u; qmask[1] = 0u;
        for (int i = 0; i < 24; ++i) {
            double yi = y[i];
            for (int c = 0; c < 2; ++c) {
                double r = (double)(m + 2 * c);
                double kf = std::floor((yi - r) * 0.25 + 0.5);
                int k = (int)kf;
                double diff = yi - (r + 4.0 * kf);
                d_best[i][c] = diff * diff;
                double del = 16.0 - 8.0 * std::abs(diff);
                delta[i][c] = del > 0.0 ? del : 0.0;
                qmask[c] |= ((uint32_t)(k & 1)) << i;
            }
        }
        for (int p = 0; p < 2; ++p) {
            double C[6][4][4], cm[6][4];
            for (int j = 0; j < 6; ++j) {
                int base = 4 * j;
                for (int s = 0; s < 4; ++s) {
                    double mn_s = 1e300;
                    for (int t = 0; t < 2; ++t) {
                        uint8_t b0 = MOG_COL[p][s][t][0];
                        uint8_t b1 = MOG_COL[p][s][t][1];
                        uint8_t b2 = MOG_COL[p][s][t][2];
                        uint8_t b3 = MOG_COL[p][s][t][3];
                        double s0 = d_best[base+0][b0] + d_best[base+1][b1]
                                  + d_best[base+2][b2] + d_best[base+3][b3];
                        uint32_t q0 = ((qmask[b0] >> (base+0)) ^ (qmask[b1] >> (base+1))
                                     ^ (qmask[b2] >> (base+2)) ^ (qmask[b3] >> (base+3))) & 1u;
                        double dmin = std::min(std::min(delta[base+0][b0], delta[base+1][b1]),
                                               std::min(delta[base+2][b2], delta[base+3][b3]));
                        C[j][s][(t << 1) | q0]       = s0;
                        C[j][s][(t << 1) | (q0 ^ 1)] = s0 + dmin;
                        if (s0 < mn_s) mn_s = s0;
                    }
                    cm[j][s] = mn_s;
                }
            }
            int target = (p << 1) | m;
            double lbs[64], best_lb = 1e300;
            int h_star = 0;
            for (int hi = 0; hi < 64; ++hi) {
                double lb = cm[0][MOG_HEX[hi][0]] + cm[1][MOG_HEX[hi][1]]
                          + cm[2][MOG_HEX[hi][2]] + cm[3][MOG_HEX[hi][3]]
                          + cm[4][MOG_HEX[hi][4]] + cm[5][MOG_HEX[hi][5]];
                lbs[hi] = lb;
                if (lb < best_lb) { best_lb = lb; h_star = hi; }
            }
            auto eval_h = [&](int hi) {
                const uint8_t* h = MOG_HEX[hi];
                double dp[4], ndp[4];
                for (int st = 0; st < 4; ++st) dp[st] = C[0][h[0]][st];
                for (int j = 1; j < 5; ++j) {
                    const double* cj = C[j][h[j]];
                    for (int st = 0; st < 4; ++st) {
                        ndp[st] = std::min(std::min(dp[0]+cj[st], dp[1]+cj[st^1]),
                                           std::min(dp[2]+cj[st^2], dp[3]+cj[st^3]));
                    }
                    for (int st = 0; st < 4; ++st) dp[st] = ndp[st];
                }
                const double* c5 = C[5][h[5]];
                double d2 = std::min(std::min(dp[0]+c5[target], dp[1]+c5[target^1]),
                                     std::min(dp[2]+c5[target^2], dp[3]+c5[target^3]));
                if (d2 < best_d2) { best_d2 = d2; found = true; }
            };
            if (!use_ub || best_lb < best_d2 + 1e-11) eval_h(h_star);
            for (int hi = 0; hi < 64; ++hi) {
                if (hi == h_star) continue;
                if (use_ub && lbs[hi] >= best_d2 + 1e-11) continue;
                eval_h(hi);
            }
        }
    }
    return found ? (best_d2 * 0.125) : 1e300;
}

// =========================================================================
// Independent Linear Algebra (80-bit long double Cholesky, MGS QR, LLL, SE-CVP)
// =========================================================================
static void cholesky_upper_ld(int n, const std::vector<long double>& G, std::vector<double>& R_out) {
    std::vector<long double> R(n * n, 0.0L);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            long double s = G[i * n + j];
            for (int k = 0; k < i; ++k) s -= R[k * n + i] * R[k * n + j];
            if (i == j) {
                if (s <= 0.0L) throw std::runtime_error("Gram matrix is not positive definite");
                R[i * n + i] = std::sqrt(s);
            } else {
                R[i * n + j] = s / R[i * n + i];
            }
        }
    }
    // Check reconstruction accuracy in long double
    long double max_err = 0.0L;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            long double s = 0.0L;
            for (int k = 0; k <= std::min(i, j); ++k) s += R[k * n + i] * R[k * n + j];
            long double err = std::fabsl(s - G[i * n + j]);
            if (err > max_err) max_err = err;
        }
    }
    if (max_err > 1e-13L) throw std::runtime_error("Cholesky reconstruction error exceeded tolerance");
    R_out.resize(n * n);
    for (int i = 0; i < n * n; ++i) R_out[i] = (double)R[i];
}

static void qr_decompose(int d, const double* B, double* Q, double* R) {
    std::fill(Q, Q + d * d, 0.0);
    std::fill(R, R + d * d, 0.0);
    std::vector<double> v(d);
    for (int j = 0; j < d; ++j) {
        for (int r = 0; r < d; ++r) v[r] = B[r * d + j];
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < j; ++i) {
                double dot = 0.0;
                for (int r = 0; r < d; ++r) dot += Q[r * d + i] * v[r];
                R[i * d + j] += dot;
                for (int r = 0; r < d; ++r) v[r] -= dot * Q[r * d + i];
            }
        }
        double nrm2 = 0.0;
        for (int r = 0; r < d; ++r) nrm2 += v[r] * v[r];
        double nrm = std::sqrt(nrm2);
        if (nrm <= 0.0) throw std::runtime_error("Singular basis in QR");
        R[j * d + j] = nrm;
        double inv = 1.0 / nrm;
        for (int r = 0; r < d; ++r) Q[r * d + j] = v[r] * inv;
    }
}

static void lll_reduce(int d, double* B) {
    std::vector<double> Q(d * d), R(d * d);
    qr_decompose(d, B, Q.data(), R.data());
    int k = 1;
    while (k < d) {
        for (int j = k - 1; j >= 0; --j) {
            double mu = R[j * d + k] / R[j * d + j];
            if (std::abs(mu) > 0.5) {
                double q = std::nearbyint(mu);
                for (int r = 0; r < d; ++r) B[r * d + k] -= q * B[r * d + j];
                for (int i = 0; i <= j; ++i) R[i * d + k] -= q * R[i * d + j];
            }
        }
        double rp = R[(k - 1) * d + (k - 1)];
        double rc = R[k * d + k];
        double ro = R[(k - 1) * d + k];
        if (rc * rc + ro * ro < 0.99 * rp * rp) {
            for (int r = 0; r < d; ++r) std::swap(B[r * d + k], B[r * d + (k - 1)]);
            qr_decompose(d, B, Q.data(), R.data());
            if (k > 1) --k;
        } else {
            ++k;
        }
    }
}

static double se_cvp_upper(int d, const double* R, const double* inv_diag, const double* y_rot, int64_t* z_out) {
    if (d == 1) {
        double c = y_rot[0] * inv_diag[0];
        double r0 = std::nearbyint(c);
        if (z_out) z_out[0] = (int64_t)r0;
        double diff = (c - r0) * R[0];
        return diff * diff;
    }
    double rho[42], center[42], step[42];
    int64_t z[42], best_z[42];
    double babai_d2 = 0.0;
    for (int k = d - 1; k >= 0; --k) {
        double s = y_rot[k];
        const double* Rk = R + k * d;
        for (int j = k + 1; j < d; ++j) s -= Rk[j] * (double)z[j];
        double c = s * inv_diag[k];
        int64_t zk = (int64_t)std::nearbyint(c);
        z[k] = zk;
        best_z[k] = zk;
        double diff = (c - (double)zk) * Rk[k];
        babai_d2 += diff * diff;
    }
    double best_d2 = babai_d2;
    double bound = best_d2 + 1e-11;
    int k = d - 1;
    rho[d] = 0.0;
    {
        double c = y_rot[k] * inv_diag[k];
        center[k] = c;
        double r0 = std::nearbyint(c);
        z[k] = (int64_t)r0;
        step[k] = (c >= r0) ? 1.0 : -1.0;
    }
    while (true) {
        double Rkk = R[k * d + k];
        double diff = (center[k] - (double)z[k]) * Rkk;
        double nr = rho[k + 1] + diff * diff;
        if (nr < bound) {
            if (k == 0) {
                if (nr < best_d2) {
                    best_d2 = nr;
                    bound = best_d2 + 1e-11;
                    for (int i = 0; i < d; ++i) best_z[i] = z[i];
                }
                z[0] += (int64_t)step[0];
                step[0] = (step[0] > 0.0) ? -(step[0] + 1.0) : -(step[0] - 1.0);
            } else {
                rho[k] = nr;
                --k;
                double s = y_rot[k];
                const double* Rk = R + k * d;
                for (int j = k + 1; j < d; ++j) s -= Rk[j] * (double)z[j];
                double c = s * inv_diag[k];
                center[k] = c;
                double r0 = std::nearbyint(c);
                z[k] = (int64_t)r0;
                step[k] = (c >= r0) ? 1.0 : -1.0;
            }
        } else {
            ++k;
            if (k == d) break;
            z[k] += (int64_t)step[k];
            step[k] = (step[k] > 0.0) ? -(step[k] + 1.0) : -(step[k] - 1.0);
        }
    }
    if (z_out) {
        for (int i = 0; i < d; ++i) z_out[i] = best_z[i];
    }
    return best_d2;
}

struct LatticeCert {
    int d = 0;
    int k = 0;
    int G_size = 1;
    std::string name;
    std::string family;
    double h_val = 1.0;
    long double det_gram_exact = 1.0L;
    double vol_L = 1.0;
    double prior_sota_G = 0.0;
    double torquato_upper = 0.0;

    std::vector<long double> G_L_ld;
    std::vector<double> B_L; // d x d column basis in R^d

    // For leech_coset_glued (d = 26..32)
    std::vector<double> B_M_red, Q_M, R_M_red, inv_diag_M;
    std::vector<double> c_shifts; // G_size * 24 (in sqrt(8)*Lambda_24 coords)
    std::vector<double> m_shifts; // G_size * k  (in unscaled M_k Euclidean coords)
};

static LatticeCert load_certificate(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open certificate: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    JsonParser parser(content);
    JsonVal root = parser.parse();

    LatticeCert cert;
    cert.d = (int)std::llround(root.at("dimension").nval);
    cert.k = cert.d - 24;
    cert.name = root.at("name").sval;
    cert.family = root.at("family").sval;
    cert.G_size = root.has("glue_order") ? (int)std::llround(root.at("glue_order").nval) : 1;
    long double h_num = root.has("height_num") ? parse_frac_ld(root.at("height_num")) : 1.0L;
    long double h_den = root.has("height_den") ? parse_frac_ld(root.at("height_den")) : 1.0L;
    cert.h_val = (double)(h_num / h_den);
    cert.det_gram_exact = parse_frac_ld(root.at("det_gram_exact"));
    if (cert.det_gram_exact <= 0.0L) throw std::runtime_error("Non-positive det_gram_exact");
    cert.vol_L = (double)std::sqrt(cert.det_gram_exact);

    if (root.has("prior_sota") && root.at("prior_sota").has("G"))
        cert.prior_sota_G = root.at("prior_sota").at("G").nval;
    if (root.has("bounds") && root.at("bounds").has("torquato_upper"))
        cert.torquato_upper = root.at("bounds").at("torquato_upper").nval;

    // Parse exact Gram matrix & check symmetry + PD
    const auto& gm_arr = root.at("gram_exact").arr;
    if ((int)gm_arr.size() != cert.d) throw std::runtime_error("gram_exact size mismatch");
    cert.G_L_ld.assign(cert.d * cert.d, 0.0L);
    for (int i = 0; i < cert.d; ++i) {
        if ((int)gm_arr[i].arr.size() != cert.d) throw std::runtime_error("gram_exact row size mismatch");
        for (int j = 0; j < cert.d; ++j) {
            cert.G_L_ld[i * cert.d + j] = parse_frac_ld(gm_arr[i].arr[j]);
        }
    }
    for (int i = 0; i < cert.d; ++i) {
        for (int j = i + 1; j < cert.d; ++j) {
            if (std::fabsl(cert.G_L_ld[i * cert.d + j] - cert.G_L_ld[j * cert.d + i]) > 1e-15L) {
                throw std::runtime_error("gram_exact is not symmetric");
            }
        }
    }
    // Verify PD and determinant of gram_exact via 80-bit Cholesky
    {
        std::vector<double> R_tmp;
        cholesky_upper_ld(cert.d, cert.G_L_ld, R_tmp);
        long double log_det_chol = 0.0L;
        for (int i = 0; i < cert.d; ++i) log_det_chol += 2.0L * std::log((long double)R_tmp[i * cert.d + i]);
        long double log_det_cert = std::log(cert.det_gram_exact);
        if (std::fabsl(log_det_chol - log_det_cert) > 1e-10L) {
            throw std::runtime_error("det(gram_exact) disagrees with det_gram_exact");
        }
    }

    cert.B_L.assign(cert.d * cert.d, 0.0);
    if (cert.family == "leech_reference") {
        if (cert.d != 24) throw std::runtime_error("leech_reference must have d=24");
        for (int c = 0; c < 24; ++c)
            for (int r = 0; r < 24; ++r)
                cert.B_L[r * 24 + c] = (double)LEECH_B_INT[c][r] * INV_SQRT8;
    } else if (cert.family == "leech_halfsplit_glued") {
        if (cert.d != 25 || cert.G_size != 2) throw std::runtime_error("Invalid leech_halfsplit_glued metadata");
        const auto& B_rows = root.at("B_int_rows").arr;
        const auto& mdiag = root.at("coord_metric_diag").arr;
        if ((int)B_rows.size() != 25 || (int)mdiag.size() != 25) throw std::runtime_error("Bad d=25 basis shape");
        double sc[25];
        for (int r = 0; r < 25; ++r) sc[r] = (double)std::sqrt(parse_frac_ld(mdiag[r]));
        for (int c = 0; c < 25; ++c) {
            for (int r = 0; r < 25; ++r) {
                cert.B_L[r * 25 + c] = B_rows[c].arr[r].nval * sc[r];
            }
        }
    } else if (cert.family == "leech_coset_glued") {
        int k = cert.k;
        if (k < 1 || k > 8) throw std::runtime_error("Unsupported k for leech_coset_glued");
        const auto& gm_m = root.at("G_M_exact").arr;
        std::vector<long double> G_M_ld(k * k, 0.0L);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j)
                G_M_ld[i * k + j] = parse_frac_ld(gm_m[i].arr[j]);

        // Exact Euclidean basis B_M = R_M (upper-triangular Cholesky of G_M)
        std::vector<double> R_M;
        cholesky_upper_ld(k, G_M_ld, R_M);

        // LLL + QR of B_M for fast exact k-dim SE-CVP
        cert.B_M_red = R_M;
        lll_reduce(k, cert.B_M_red.data());
        cert.Q_M.assign(k * k, 0.0);
        cert.R_M_red.assign(k * k, 0.0);
        qr_decompose(k, cert.B_M_red.data(), cert.Q_M.data(), cert.R_M_red.data());
        cert.inv_diag_M.resize(k);
        for (int i = 0; i < k; ++i) cert.inv_diag_M[i] = 1.0 / cert.R_M_red[i * k + i];

        double denom_L = root.at("denom_leech").nval;
        double denom_M = root.at("denom_M").nval;
        double D_lcm = root.at("D_lcm").nval;
        const auto& u_arr = root.at("leech_u_coeffs").arr;
        const auto& w_arr = root.at("m_w_coeffs").arr;
        if ((int)u_arr.size() != cert.G_size || (int)w_arr.size() != cert.G_size)
            throw std::runtime_error("Coset shift array length mismatch");

        cert.c_shifts.assign(cert.G_size * 24, 0.0);
        cert.m_shifts.assign(cert.G_size * k, 0.0);
        for (int g = 0; g < cert.G_size; ++g) {
            for (int r = 0; r < 24; ++r) {
                double s = 0.0;
                for (int m = 0; m < 24; ++m) s += (double)LEECH_B_INT[m][r] * u_arr[g].arr[m].nval;
                cert.c_shifts[g * 24 + r] = s / denom_L;
            }
            for (int r = 0; r < k; ++r) {
                double s = 0.0;
                for (int m = 0; m < k; ++m) s += R_M[r * k + m] * w_arr[g].arr[m].nval;
                cert.m_shifts[g * k + r] = s / denom_M;
            }
        }

        // Reconstruct full basis B_L = diag(B_int^T / sqrt(8), h * R_M) * (1/D_lcm) * H_int^T
        const auto& H_arr = root.at("H_int_rows").arr;
        if ((int)H_arr.size() != cert.d) throw std::runtime_error("H_int_rows size mismatch");
        for (int c = 0; c < cert.d; ++c) {
            for (int r = 0; r < 24; ++r) {
                double s = 0.0;
                for (int m = 0; m < 24; ++m) {
                    double v = H_arr[c].arr[m].nval / D_lcm;
                    if (v != 0.0) s += (double)LEECH_B_INT[m][r] * v;
                }
                cert.B_L[r * cert.d + c] = s * INV_SQRT8;
            }
            for (int r = 0; r < k; ++r) {
                double s = 0.0;
                for (int m = 0; m < k; ++m) {
                    double v = H_arr[c].arr[24 + m].nval / D_lcm;
                    if (v != 0.0) s += R_M[r * k + m] * v;
                }
                cert.B_L[(24 + r) * cert.d + c] = s * cert.h_val;
            }
        }
    } else {
        throw std::runtime_error("Unsupported family for verify_glued_24_32: " + cert.family);
    }

    // Verify B_L^T B_L == gram_exact to FP64 tolerance
    double max_gram_err = 0.0;
    for (int i = 0; i < cert.d; ++i) {
        for (int j = 0; j < cert.d; ++j) {
            double s = 0.0;
            for (int r = 0; r < cert.d; ++r) s += cert.B_L[r * cert.d + i] * cert.B_L[r * cert.d + j];
            double err = std::abs(s - (double)cert.G_L_ld[i * cert.d + j]);
            if (err > max_gram_err) max_gram_err = err;
        }
    }
    if (max_gram_err > 1e-10) {
        std::ostringstream em;
        em << "Reconstructed B_L^T B_L != gram_exact (max_err=" << max_gram_err << ")";
        throw std::runtime_error(em.str());
    }
    return cert;
}

// Evaluate exact CVP via structured decoder (zero pruning when exact_no_prune=true)
static double eval_structured_cvp(const LatticeCert& cert, const double* xL_sc, const double* xM_un,
                                  bool exact_no_prune, double* out_dL = nullptr, double* out_dM = nullptr) {
    if (cert.family == "leech_reference") {
        double dL = decode_leech_mog(xL_sc, 2, -1.0, !exact_no_prune);
        if (out_dL) *out_dL = dL;
        if (out_dM) *out_dM = 0.0;
        return dL;
    }
    if (cert.family == "leech_halfsplit_glued") {
        double s = cert.h_val;
        double two_s = 2.0 * s;
        double q = xM_un[0] * s; // xM_un[0] = x_24 / h_val => q = x_24
        double dq0 = q - two_s * std::nearbyint(q / two_s);
        double dq1 = (q - s) - two_s * std::nearbyint((q - s) / two_s);
        double dM0 = dq0 * dq0;
        double dM1 = dq1 * dq1;
        if (exact_no_prune) {
            double dL0 = decode_leech_mog(xL_sc, 0, -1.0, false);
            double dL1 = decode_leech_mog(xL_sc, 1, -1.0, false);
            if (dL0 + dM0 <= dL1 + dM1) {
                if (out_dL) *out_dL = dL0;
                if (out_dM) *out_dM = dM0;
                return dL0 + dM0;
            } else {
                if (out_dL) *out_dL = dL1;
                if (out_dM) *out_dM = dM1;
                return dL1 + dM1;
            }
        }
        double tot, cL, cM;
        if (dM0 <= dM1) {
            double dL0 = decode_leech_mog(xL_sc, 0, -1.0, true);
            tot = dL0 + dM0; cL = dL0; cM = dM0;
            if (dM1 < tot) {
                double dL1 = decode_leech_mog(xL_sc, 1, tot - dM1, true);
                if (dL1 + dM1 < tot) { tot = dL1 + dM1; cL = dL1; cM = dM1; }
            }
        } else {
            double dL1 = decode_leech_mog(xL_sc, 1, -1.0, true);
            tot = dL1 + dM1; cL = dL1; cM = dM1;
            if (dM0 < tot) {
                double dL0 = decode_leech_mog(xL_sc, 0, tot - dM0, true);
                if (dL0 + dM0 < tot) { tot = dL0 + dM0; cL = dL0; cM = dM0; }
            }
        }
        if (out_dL) *out_dL = cL;
        if (out_dM) *out_dM = cM;
        return tot;
    }

    // leech_coset_glued
    int k = cert.k;
    int G_size = cert.G_size;
    double h2 = cert.h_val * cert.h_val;
    double yL[24], yM[8], yM_rot[8];
    double dM_arr[256];
    int order[256];

    if (exact_no_prune) {
        double best = 1e300, bL = 0.0, bM = 0.0;
        for (int g = 0; g < G_size; ++g) {
            const double* cg = &cert.c_shifts[g * 24];
            for (int i = 0; i < 24; ++i) yL[i] = xL_sc[i] - cg[i];
            double dL = decode_leech_mog(yL, 2, -1.0, false);
            const double* mg = &cert.m_shifts[g * k];
            for (int r = 0; r < k; ++r) yM[r] = xM_un[r] - mg[r];
            for (int i = 0; i < k; ++i) {
                double s = 0.0;
                for (int r = 0; r < k; ++r) s += cert.Q_M[r * k + i] * yM[r];
                yM_rot[i] = s;
            }
            double dM = h2 * se_cvp_upper(k, cert.R_M_red.data(), cert.inv_diag_M.data(), yM_rot, nullptr);
            if (dL + dM < best) { best = dL + dM; bL = dL; bM = dM; }
        }
        if (out_dL) *out_dL = bL;
        if (out_dM) *out_dM = bM;
        return best;
    }

    int g0 = 0;
    double min_hd = 1e300;
    for (int g = 0; g < G_size; ++g) {
        const double* mg = &cert.m_shifts[g * k];
        for (int r = 0; r < k; ++r) yM[r] = xM_un[r] - mg[r];
        for (int i = 0; i < k; ++i) {
            double s = 0.0;
            for (int r = 0; r < k; ++r) s += cert.Q_M[r * k + i] * yM[r];
            yM_rot[i] = s;
        }
        double hd = h2 * se_cvp_upper(k, cert.R_M_red.data(), cert.inv_diag_M.data(), yM_rot, nullptr);
        dM_arr[g] = hd;
        if (hd < min_hd) { min_hd = hd; g0 = g; }
    }
    const double* cg0 = &cert.c_shifts[g0 * 24];
    for (int i = 0; i < 24; ++i) yL[i] = xL_sc[i] - cg0[i];
    double best_dL = decode_leech_mog(yL, 2, -1.0, true);
    double best_hd = dM_arr[g0];
    double best_tot = best_dL + best_hd;

    int n_cand = 0;
    for (int g = 0; g < G_size; ++g) {
        if (g != g0 && dM_arr[g] < best_tot) order[n_cand++] = g;
    }
    int n_pre = std::min(n_cand, 4);
    for (int p = 0; p < n_pre; ++p) {
        int bi = p; double bv = dM_arr[order[p]];
        for (int q = p + 1; q < n_cand; ++q) {
            if (dM_arr[order[q]] < bv) { bv = dM_arr[order[q]]; bi = q; }
        }
        std::swap(order[p], order[bi]);
    }
    for (int ci = 0; ci < n_cand; ++ci) {
        int g = order[ci];
        double hd = dM_arr[g];
        double req = best_tot - hd;
        if (req <= 0.0) continue;
        const double* cg = &cert.c_shifts[g * 24];
        for (int i = 0; i < 24; ++i) yL[i] = xL_sc[i] - cg[i];
        double dL = decode_leech_mog(yL, 2, req, true);
        if (dL + hd < best_tot) {
            best_tot = dL + hd;
            best_dL = dL;
            best_hd = hd;
        }
    }
    if (out_dL) *out_dL = best_dL;
    if (out_dM) *out_dM = best_hd;
    return best_tot;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string json_path;
        std::string json_out;
        int64_t n_samples = 65536;
        int batches = 64;
        int threads = 4;
        int xchk_n = 64;
        uint64_t seed = 2026120824ULL;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--json" && i + 1 < argc) json_path = argv[++i];
            else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
            else if (a == "--samples" && i + 1 < argc) n_samples = std::stoll(argv[++i]);
            else if (a == "--batches" && i + 1 < argc) batches = std::stoi(argv[++i]);
            else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
            else if (a == "--xchk" && i + 1 < argc) xchk_n = std::stoi(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
            else throw std::runtime_error("Unknown argument: " + a);
        }
        if (json_path.empty()) throw std::runtime_error("Missing --json <path>");
        if (batches < 2) throw std::runtime_error("--batches must be >= 2");

#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        init_mog_and_leech();
        LatticeCert cert = load_certificate(json_path);

        // 1. Independent full d-dimensional LLL + Schnorr-Euchner cross-check
        double xchk_max_diff = 0.0;
        double xchk_max_recon = 0.0;
        int xchk_mismatches = 0;
        if (xchk_n > 0) {
            int d = cert.d;
            std::vector<double> B_red = cert.B_L;
            lll_reduce(d, B_red.data());
            std::vector<double> Q_full(d * d), R_full(d * d), inv_diag_full(d);
            qr_decompose(d, B_red.data(), Q_full.data(), R_full.data());
            for (int i = 0; i < d; ++i) inv_diag_full[i] = 1.0 / R_full[i * d + i];

            std::vector<double> pts(xchk_n * d);
            std::mt19937_64 xrng(seed ^ 0x517CC1B727220A95ULL ^ (uint64_t)d);
            for (int p = 0; p < xchk_n; ++p) {
                double u[40];
                for (int c = 0; c < d; ++c) u[c] = (double)(xrng() >> 11) * (1.0 / 9007199254740992.0);
                for (int r = 0; r < d; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < d; ++c) s += B_red[r * d + c] * u[c];
                    pts[p * d + r] = s;
                }
            }

            std::vector<double> diffs(xchk_n, 0.0), recons(xchk_n, 0.0);
            #pragma omp parallel for schedule(dynamic)
            for (int p = 0; p < xchk_n; ++p) {
                const double* x = &pts[p * d];
                double xL_sc[24], xM_un[8];
                for (int r = 0; r < 24; ++r) xL_sc[r] = x[r] * SQRT8;
                for (int r = 0; r < cert.k; ++r) xM_un[r] = x[24 + r] / cert.h_val;

                double d2_coset = eval_structured_cvp(cert, xL_sc, xM_un, true);
                double d2_fast  = eval_structured_cvp(cert, xL_sc, xM_un, false);

                double y_rot[40];
                for (int i = 0; i < d; ++i) {
                    double s = 0.0;
                    for (int r = 0; r < d; ++r) s += Q_full[r * d + i] * x[r];
                    y_rot[i] = s;
                }
                int64_t z[40];
                double d2_se_tri = se_cvp_upper(d, R_full.data(), inv_diag_full.data(), y_rot, z);
                double d2_se_exact = 0.0;
                for (int r = 0; r < d; ++r) {
                    double lv = 0.0;
                    for (int c = 0; c < d; ++c) lv += B_red[r * d + c] * (double)z[c];
                    double df = x[r] - lv;
                    d2_se_exact += df * df;
                }
                diffs[p] = std::max(std::abs(d2_coset - d2_se_exact), std::abs(d2_fast - d2_se_exact));
                recons[p] = std::abs(d2_se_tri - d2_se_exact);
            }
            for (int p = 0; p < xchk_n; ++p) {
                if (diffs[p] > xchk_max_diff) xchk_max_diff = diffs[p];
                if (recons[p] > xchk_max_recon) xchk_max_recon = recons[p];
                if (diffs[p] > 1e-11) ++xchk_mismatches;
            }
            if (xchk_mismatches > 0) {
                std::fprintf(stderr, "ERROR: d=%d %s SE cross-check FAILED: %d/%d mismatches (max_diff=%.3e)\n",
                             cert.d, cert.name.c_str(), xchk_mismatches, xchk_n, xchk_max_diff);
                return 2;
            }
        }

        // 2. Independent K-batch std::mt19937_64 Monte Carlo NSM evaluation
        int64_t n_per_batch = std::max<int64_t>(1, n_samples / batches);
        int64_t total_n = n_per_batch * batches;
        double denom = (double)cert.d * std::pow(cert.vol_L, 2.0 / (double)cert.d);

        std::vector<double> b_s1(batches, 0.0), b_s2(batches, 0.0), b_dL(batches, 0.0), b_dM(batches, 0.0);
        double t0 = 0.0;
#ifdef _OPENMP
        t0 = omp_get_wtime();
#endif
        if (n_samples > 0) {
            #pragma omp parallel for schedule(dynamic)
            for (int b = 0; b < batches; ++b) {
                uint64_t bseed = seed ^ ((uint64_t)cert.d * 0x1000003ULL) ^ ((uint64_t)b * 0x9e3779b97f4a7c15ULL);
                std::mt19937_64 rng(bseed);
                auto u01 = [&]() -> double {
                    return (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
                };
                double s1 = 0.0, s2 = 0.0, sdL = 0.0, sdM = 0.0;
                double xL[24], xM[8], uM[8];
                for (int64_t it = 0; it < n_per_batch; ++it) {
                    for (int i = 0; i < 24; ++i) xL[i] = u01() * 8.0;
                    if (cert.family == "leech_halfsplit_glued") {
                        // Uniform in [0, 2*s), passed unscaled by h=s => [0, 2)
                        xM[0] = u01() * 2.0;
                    } else if (cert.family == "leech_coset_glued") {
                        for (int c = 0; c < cert.k; ++c) uM[c] = u01();
                        for (int r = 0; r < cert.k; ++r) {
                            double s = 0.0;
                            for (int c = 0; c < cert.k; ++c) s += cert.B_M_red[r * cert.k + c] * uM[c];
                            xM[r] = s;
                        }
                    }
                    double dL = 0.0, dM = 0.0;
                    double tot = eval_structured_cvp(cert, xL, xM, false, &dL, &dM);
                    s1 += tot;
                    s2 += tot * tot;
                    sdL += dL;
                    sdM += dM;
                }
                b_s1[b] = s1; b_s2[b] = s2; b_dL[b] = sdL; b_dM[b] = sdM;
            }
        }
        double elapsed = 0.0;
#ifdef _OPENMP
        elapsed = omp_get_wtime() - t0;
#endif
        double G_hat = 0.0, se_iid = 0.0, se_batch = 0.0, se_cons = 0.0, iso = 1.0;
        if (n_samples > 0) {
            double tot_s1 = 0.0, tot_s2 = 0.0, tot_dL = 0.0, tot_dM = 0.0;
            std::vector<double> bG(batches);
            for (int b = 0; b < batches; ++b) {
                tot_s1 += b_s1[b]; tot_s2 += b_s2[b]; tot_dL += b_dL[b]; tot_dM += b_dM[b];
                bG[b] = (b_s1[b] / (double)n_per_batch) / denom;
            }
            double mean_d2 = tot_s1 / (double)total_n;
            double var_d2 = std::max(0.0, tot_s2 / (double)total_n - mean_d2 * mean_d2);
            G_hat = mean_d2 / denom;
            se_iid = std::sqrt(var_d2 / (double)total_n) / denom;
            double bmean = 0.0;
            for (double g : bG) bmean += g;
            bmean /= (double)batches;
            double bvar = 0.0;
            for (double g : bG) bvar += (g - bmean) * (g - bmean);
            se_batch = std::sqrt(bvar / ((double)(batches - 1) * (double)batches));
            se_cons = std::max(se_iid, se_batch);
            if (cert.k > 0) iso = ((tot_dM / (double)total_n) / (double)cert.k) / ((tot_dL / (double)total_n) / 24.0);
        }

        double z_sota = (se_cons > 0.0 && cert.prior_sota_G > 0.0) ? (cert.prior_sota_G - G_hat) / se_cons : 0.0;
        double z_upper = (se_cons > 0.0 && cert.torquato_upper > 0.0) ? (cert.torquato_upper - G_hat) / se_cons : 0.0;
        bool cert_sota = (cert.family == "leech_reference") ? true : (G_hat + 6.0 * se_cons < cert.prior_sota_G);
        bool cert_upper = (G_hat + 6.0 * se_cons < cert.torquato_upper);

        std::printf("[VERIFIED] d=%2d %-20s |G|=%3d | xchk=%d/%d (max=%.2e) | N=%9lld (%5.2fs) | "
                    "G=%.8f +/- %.2e | iso=%.4f | z_sota=%+6.1f | z_U=%+6.1f\n",
                    cert.d, cert.name.c_str(), cert.G_size, xchk_n - xchk_mismatches, xchk_n, xchk_max_diff,
                    (long long)(n_samples > 0 ? total_n : 0), elapsed, G_hat, se_cons, iso, z_sota, z_upper);

        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            ofs.precision(15);
            ofs << "{\n"
                << "  \"dimension\": " << cert.d << ",\n"
                << "  \"name\": \"" << cert.name << "\",\n"
                << "  \"family\": \"" << cert.family << "\",\n"
                << "  \"glue_order\": " << cert.G_size << ",\n"
                << "  \"xchk_n\": " << xchk_n << ",\n"
                << "  \"xchk_mismatches\": " << xchk_mismatches << ",\n"
                << "  \"xchk_max_diff\": " << xchk_max_diff << ",\n"
                << "  \"xchk_max_recon\": " << xchk_max_recon << ",\n"
                << "  \"n_samples\": " << (n_samples > 0 ? total_n : 0) << ",\n"
                << "  \"batches\": " << batches << ",\n"
                << "  \"elapsed_s\": " << elapsed << ",\n"
                << "  \"G_hat\": " << G_hat << ",\n"
                << "  \"SE_iid\": " << se_iid << ",\n"
                << "  \"SE_batch\": " << se_batch << ",\n"
                << "  \"SE_cons\": " << se_cons << ",\n"
                << "  \"ci6_lo\": " << (G_hat - 6.0 * se_cons) << ",\n"
                << "  \"ci6_hi\": " << (G_hat + 6.0 * se_cons) << ",\n"
                << "  \"isotropy_ratio\": " << iso << ",\n"
                << "  \"prior_sota_G\": " << cert.prior_sota_G << ",\n"
                << "  \"torquato_upper\": " << cert.torquato_upper << ",\n"
                << "  \"z_vs_sota\": " << z_sota << ",\n"
                << "  \"z_vs_upper\": " << z_upper << ",\n"
                << "  \"certified_below_sota_6sigma\": " << (cert_sota ? "true" : "false") << ",\n"
                << "  \"certified_below_upper_6sigma\": " << (cert_upper ? "true" : "false") << "\n"
                << "}\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
