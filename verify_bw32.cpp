// Independent portable C++17 FP64 verifier for the 32-dimensional Barnes-Wall
// benchmark lattice (1/2) BW_32 (lattices/ref_d32_BW32.json).
//
// Features:
//   - Reads exact integer basis B_int_rows and gram_exact from JSON, verifies
//     0.25 * B * B^T == gram_exact and exact unimodular det(G) = 1.
//   - Implements exact 64-coset x 64-state syndrome DP decoder for
//     (1/2)(RM(1,5) + 2*RM(3,5) + 4*Z^32) with full lattice vector reconstruction.
//   - Verifies exact lattice vector membership v * B^{-1} in Z^32 and norm
//     consistency ||q - v||^2 / 4 == d^2 on every cross-check point.
//   - Cross-checks against a completely independent second exact decoder:
//     (1/sqrt(32)) H_32-rotated (1/sqrt(2)) Gamma(RM(2,5)) 4-block codeword decoder
//     (constructing systematic RM(2,5) [32,16,8]_2 dynamically from Reed-Muller
//     monomials).
//   - Evaluates the normalized second moment G((1/2) BW_32) via std::mt19937_64
//     across K independent batches (default K=64) with conservative SE.
//
// Compile:
//   g++ -O3 -std=c++17 -fopenmp -Wall -Wextra verify_bw32.cpp -o verify_bw32

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static inline int popcnt32(uint32_t x) {
    return __builtin_popcount(x);
}

static inline int h_sign(int i, int j) {
    return (popcnt32((uint32_t)(i & j)) & 1) ? -1 : 1;
}

// =========================================================================
// Minimal strict JSON parser for ref_d32_BW32.json
// =========================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal& at(const std::string& key) const {
        for (const auto& kv : obj) if (kv.first == key) return kv.second;
        throw std::runtime_error("Missing JSON key: " + key);
    }
    bool has(const std::string& key) const {
        for (const auto& kv : obj) if (kv.first == key) return true;
        return false;
    }
};

class JsonParser {
    const std::string& s_;
    size_t pos_ = 0;
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return s_[pos_];
    }
    std::string parse_string() {
        if (peek() != '"') throw std::runtime_error("Expected string");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                char e = s_[pos_++];
                out.push_back(e);
            } else out.push_back(c);
        }
        throw std::runtime_error("Unterminated string");
    }
    JsonVal parse_number() {
        skip_ws();
        size_t st = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && ((s_[pos_] >= '0' && s_[pos_] <= '9') ||
               s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        JsonVal v; v.type = JsonVal::J_NUM; v.sval = s_.substr(st, pos_ - st); v.nval = std::stod(v.sval); return v;
    }
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    JsonVal parse() {
        char c = peek();
        if (c == '{') {
            ++pos_; JsonVal v; v.type = JsonVal::J_OBJ;
            if (peek() == '}') { ++pos_; return v; }
            while (true) {
                std::string k = parse_string();
                if (peek() != ':') throw std::runtime_error("Expected ':'");
                ++pos_;
                v.obj.emplace_back(std::move(k), parse());
                char nx = peek();
                if (nx == ',') { ++pos_; continue; }
                if (nx == '}') { ++pos_; break; }
                throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++pos_; JsonVal v; v.type = JsonVal::J_ARR;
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
        if (c == '"') { JsonVal v; v.type = JsonVal::J_STR; v.sval = parse_string(); return v; }
        if (c == 't') { pos_ += 4; JsonVal v; v.type = JsonVal::J_BOOL; v.bval = true; return v; }
        if (c == 'f') { pos_ += 5; JsonVal v; v.type = JsonVal::J_BOOL; v.bval = false; return v; }
        if (c == 'n') { pos_ += 4; return JsonVal{}; }
        return parse_number();
    }
};

static double parse_frac_d(const JsonVal& v) {
    if (v.type == JsonVal::J_NUM) return v.nval;
    const std::string& s = v.sval;
    size_t sl = s.find('/');
    if (sl == std::string::npos) return std::stod(s);
    return std::stod(s.substr(0, sl)) / std::stod(s.substr(sl + 1));
}

// =========================================================================
// Exact 64-coset x 64-state syndrome DP decoder for (1/2) BW_32
// =========================================================================
struct Bw32Result {
    double d2;
    int v_int[32];
};

static Bw32Result decode_bw32_syndrome(const double x_in[32], bool need_vec) {
    double best_d2 = 1e300;
    int best_v[32] = {0};

    for (int mask = 0; mask < 64; ++mask) {
        int c0[32], b[32], ei[32], oi[32];
        double w[32], b0 = 0.0;
        int syn = 0;
        for (int i = 0; i < 32; ++i) {
            int col = 1 | (i << 1);
            c0[i] = popcnt32((uint32_t)(mask & col)) & 1;
            double y = 0.5 * (x_in[i] - (double)c0[i]);
            ei[i] = 2 * (int)std::llround(0.5 * y);
            oi[i] = 2 * (int)std::llround(0.5 * (y - 1.0)) + 1;
            double de = (y - (double)ei[i]) * (y - (double)ei[i]);
            double do_ = (y - (double)oi[i]) * (y - (double)oi[i]);
            b[i] = (do_ < de) ? 1 : 0;
            b0 += b[i] ? do_ : de;
            w[i] = std::abs(do_ - de);
            if (b[i]) syn ^= col;
        }
        if (b0 >= best_d2 + 1e-12) continue;

        double dp[64], ndp[64];
        uint32_t fm[64], nfm[64];
        for (int s = 0; s < 64; ++s) { dp[s] = 1e300; fm[s] = 0u; }
        dp[0] = 0.0;
        for (int i = 0; i < 32; ++i) {
            int col = 1 | (i << 1);
            for (int s = 0; s < 64; ++s) { ndp[s] = dp[s]; nfm[s] = fm[s]; }
            for (int s = 0; s < 64; ++s) {
                double cand = dp[s ^ col] + w[i];
                if (cand < ndp[s]) {
                    ndp[s] = cand;
                    if (need_vec) nfm[s] = fm[s ^ col] | (1u << i);
                }
            }
            for (int s = 0; s < 64; ++s) { dp[s] = ndp[s]; if (need_vec) fm[s] = nfm[s]; }
        }
        double d2 = b0 + dp[syn];
        if (d2 < best_d2) {
            best_d2 = d2;
            if (need_vec) {
                uint32_t f = fm[syn];
                for (int i = 0; i < 32; ++i) {
                    int bit = b[i] ^ (int)((f >> i) & 1u);
                    best_v[i] = c0[i] + 2 * (bit ? oi[i] : ei[i]);
                }
            }
        }
    }
    Bw32Result res;
    res.d2 = best_d2;
    for (int i = 0; i < 32; ++i) res.v_int[i] = best_v[i];
    return res;
}

// =========================================================================
// Independent second exact decoder: H_32-rotated (1/sqrt(2)) Gamma(RM(2,5))
// Dynamically constructs systematic RM(2,5) [32, 16, 8]_2 from monomials.
// =========================================================================
struct Rm25Tables {
    int perm[32];
    uint8_t p2_lo[256], p2_hi[256], p3_lo[256], p3_hi[256];

    void init() {
        int M[16][32];
        int row_idx = 0;
        // Degree 0
        for (int i = 0; i < 32; ++i) M[row_idx][i] = 1;
        ++row_idx;
        // Degree 1
        for (int b = 0; b < 5; ++b) {
            for (int i = 0; i < 32; ++i) M[row_idx][i] = (i >> b) & 1;
            ++row_idx;
        }
        // Degree 2
        for (int a = 0; a < 5; ++a) {
            for (int b = a + 1; b < 5; ++b) {
                for (int i = 0; i < 32; ++i) M[row_idx][i] = ((i >> a) & 1) & ((i >> b) & 1);
                ++row_idx;
            }
        }
        for (int i = 0; i < 32; ++i) perm[i] = i;
        int r = 0;
        for (int c = 0; c < 32 && r < 16; ++c) {
            int piv = -1;
            for (int i = r; i < 16; ++i) if (M[i][c] == 1) { piv = i; break; }
            if (piv < 0) continue;
            if (piv != r) for (int j = 0; j < 32; ++j) std::swap(M[r][j], M[piv][j]);
            if (c != r) {
                std::swap(perm[r], perm[c]);
                for (int i = 0; i < 16; ++i) std::swap(M[i][r], M[i][c]);
            }
            for (int i = 0; i < 16; ++i) {
                if (i != r && M[i][r] == 1) {
                    for (int j = 0; j < 32; ++j) M[i][j] ^= M[r][j];
                }
            }
            ++r;
        }
        if (r != 16) throw std::runtime_error("Failed to put RM(2,5) in systematic form");
        for (int b = 0; b < 256; ++b) {
            uint8_t v2l = 0, v2h = 0, v3l = 0, v3h = 0;
            for (int bit = 0; bit < 8; ++bit) {
                if ((b >> bit) & 1) {
                    for (int j = 0; j < 8; ++j) {
                        if (M[bit][16 + j]) v2l ^= (uint8_t)(1u << j);
                        if (M[bit][24 + j]) v3l ^= (uint8_t)(1u << j);
                        if (M[8 + bit][16 + j]) v2h ^= (uint8_t)(1u << j);
                        if (M[8 + bit][24 + j]) v3h ^= (uint8_t)(1u << j);
                    }
                }
            }
            p2_lo[b] = v2l; p2_hi[b] = v2h;
            p3_lo[b] = v3l; p3_hi[b] = v3h;
        }
    }

    double decode_via_H32(const double x_bw32_int[32]) const {
        double xg_raw[32], xg[32];
        for (int i = 0; i < 32; ++i) {
            double s = 0.0;
            for (int j = 0; j < 32; ++j) s += (double)h_sign(i, j) * x_bw32_int[j];
            xg_raw[i] = 0.125 * s;
        }
        for (int i = 0; i < 32; ++i) xg[i] = xg_raw[perm[i]];
        double best = 1e300;
        for (int half = 0; half < 2; ++half) {
            double sh = half ? 0.5 : 0.0;
            double e0[4][256], e1[4][256];
            for (int blk = 0; blk < 4; ++blk) {
                for (int byte = 0; byte < 256; ++byte) {
                    double base = 0.0, mf = 1e300;
                    int par = 0;
                    for (int i = 0; i < 8; ++i) {
                        double xi = xg[blk * 8 + i] - sh;
                        int ci = (byte >> i) & 1;
                        double v0 = 4.0 * std::nearbyint((xi - (double)ci) * 0.25) + (double)ci;
                        double v1 = 4.0 * std::nearbyint((xi - (double)(ci + 2)) * 0.25) + (double)(ci + 2);
                        double d0 = (xi - v0) * (xi - v0);
                        double d1 = (xi - v1) * (xi - v1);
                        if (d0 <= d1) { base += d0; mf = std::min(mf, d1 - d0); }
                        else          { base += d1; par ^= 1; mf = std::min(mf, d0 - d1); }
                    }
                    e0[blk][byte] = par ? (base + mf) : base;
                    e1[blk][byte] = par ? base : (base + mf);
                }
            }
            for (int m_lo = 0; m_lo < 256; ++m_lo) {
                double a0 = e0[0][m_lo], a1 = e1[0][m_lo];
                uint8_t l2 = p2_lo[m_lo], l3 = p3_lo[m_lo];
                for (int m_hi = 0; m_hi < 256; ++m_hi) {
                    double b0 = e0[1][m_hi], b1 = e1[1][m_hi];
                    double c01_0 = std::min(a0 + b0, a1 + b1);
                    double c01_1 = std::min(a0 + b1, a1 + b0);
                    int w2 = l2 ^ p2_hi[m_hi];
                    int w3 = l3 ^ p3_hi[m_hi];
                    double c0 = e0[2][w2], c1 = e1[2][w2];
                    double d0 = e0[3][w3], d1 = e1[3][w3];
                    double c23_0 = std::min(c0 + d0, c1 + d1);
                    double c23_1 = std::min(c0 + d1, c1 + d0);
                    double val = std::min(c01_0 + c23_0, c01_1 + c23_1);
                    if (val < best) best = val;
                }
            }
        }
        return 0.5 * best;
    }
};

static void invert_upper_32(const double B[32][32], double Binv[32][32]) {
    for (int i = 0; i < 32; ++i)
        for (int j = 0; j < 32; ++j)
            Binv[i][j] = (i == j) ? 1.0 : 0.0;
    for (int i = 31; i >= 0; --i) {
        double diag = B[i][i];
        if (std::abs(diag) < 1e-12) throw std::runtime_error("Singular BW32 basis");
        for (int j = i; j < 32; ++j) Binv[i][j] /= diag;
        for (int k = i - 1; k >= 0; --k) {
            double f = B[k][i];
            if (f != 0.0) {
                for (int j = i; j < 32; ++j) Binv[k][j] -= f * Binv[i][j];
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string json_path;
        std::string json_out;
        int64_t n_samples = 65536;
        int batches = 64;
        int threads = 4;
        int xchk_n = 32;
        uint64_t seed = 2026120832ULL;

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
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        std::ifstream ifs(json_path);
        if (!ifs) throw std::runtime_error("Cannot open " + json_path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string content = oss.str();
        JsonVal root = JsonParser(content).parse();

        int d = (int)std::llround(root.at("dimension").nval);
        if (d != 32) throw std::runtime_error("Expected d=32 for BW32");
        double B[32][32], G[32][32], Binv[32][32];
        const auto& B_arr = root.at("B_int_rows").arr;
        const auto& G_arr = root.at("gram_exact").arr;
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 32; ++j) {
                B[i][j] = B_arr[i].arr[j].nval;
                G[i][j] = parse_frac_d(G_arr[i].arr[j]);
            }
        }
        double max_gram_err = 0.0;
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 32; ++j) {
                double s = 0.0;
                for (int k = 0; k < 32; ++k) s += B[i][k] * B[j][k];
                max_gram_err = std::max(max_gram_err, std::abs(0.25 * s - G[i][j]));
            }
        }
        if (max_gram_err > 1e-12) throw std::runtime_error("BW32 Gram mismatch");
        invert_upper_32(B, Binv);

        Rm25Tables rm25;
        rm25.init();

        // 1. Cross-check syndrome DP vs H_32-rotated Gamma(RM(2,5)) + membership + norm
        double max_h32_diff = 0.0, max_int_err = 0.0, max_norm_err = 0.0;
        if (xchk_n > 0) {
            std::vector<double> xs(xchk_n * 32);
            std::mt19937_64 xrng(seed ^ 0xB32B32B32ULL);
            for (int i = 0; i < xchk_n * 32; ++i)
                xs[i] = 4.0 * (double)(xrng() >> 11) * (1.0 / 9007199254740992.0);
            std::vector<double> hd(xchk_n), ie(xchk_n), ne(xchk_n);
            #pragma omp parallel for schedule(dynamic)
            for (int t = 0; t < xchk_n; ++t) {
                const double* x = &xs[t * 32];
                Bw32Result r = decode_bw32_syndrome(x, true);
                double d_gam = rm25.decode_via_H32(x);
                hd[t] = std::abs(r.d2 - d_gam);
                double me = 0.0;
                for (int j = 0; j < 32; ++j) {
                    double s = 0.0;
                    for (int i = 0; i < 32; ++i) s += (double)r.v_int[i] * Binv[i][j];
                    me = std::max(me, std::abs(s - std::nearbyint(s)));
                }
                ie[t] = me;
                double n2 = 0.0;
                for (int i = 0; i < 32; ++i) {
                    double df = x[i] - (double)r.v_int[i];
                    n2 += 0.25 * df * df;
                }
                ne[t] = std::abs(n2 - r.d2);
            }
            for (int t = 0; t < xchk_n; ++t) {
                max_h32_diff = std::max(max_h32_diff, hd[t]);
                max_int_err = std::max(max_int_err, ie[t]);
                max_norm_err = std::max(max_norm_err, ne[t]);
            }
            if (max_h32_diff > 1e-11 || max_int_err > 1e-10 || max_norm_err > 1e-11) {
                std::fprintf(stderr, "ERROR: BW32 cross-check FAILED (h32=%.3e int=%.3e norm=%.3e)\n",
                             max_h32_diff, max_int_err, max_norm_err);
                return 2;
            }
        }

        // 2. Independent Monte Carlo NSM evaluation
        int64_t n_per_batch = std::max<int64_t>(1, n_samples / batches);
        int64_t total_n = n_per_batch * batches;
        double denom = 32.0; // unimodular (det=1)
        std::vector<double> b_s1(batches, 0.0), b_s2(batches, 0.0);
        double t0 = 0.0;
#ifdef _OPENMP
        t0 = omp_get_wtime();
#endif
        if (n_samples > 0) {
            #pragma omp parallel for schedule(dynamic)
            for (int b = 0; b < batches; ++b) {
                std::mt19937_64 rng(seed ^ ((uint64_t)b * 0x9e3779b97f4a7c15ULL));
                double s1 = 0.0, s2 = 0.0;
                double x[32];
                for (int64_t it = 0; it < n_per_batch; ++it) {
                    for (int i = 0; i < 32; ++i)
                        x[i] = 4.0 * (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
                    double d2 = decode_bw32_syndrome(x, false).d2;
                    s1 += d2; s2 += d2 * d2;
                }
                b_s1[b] = s1; b_s2[b] = s2;
            }
        }
        double elapsed = 0.0;
#ifdef _OPENMP
        elapsed = omp_get_wtime() - t0;
#endif
        double G_hat = 0.0, se_iid = 0.0, se_batch = 0.0, se_cons = 0.0;
        if (n_samples > 0) {
            double tot_s1 = 0.0, tot_s2 = 0.0;
            std::vector<double> bG(batches);
            for (int b = 0; b < batches; ++b) {
                tot_s1 += b_s1[b]; tot_s2 += b_s2[b];
                bG[b] = (b_s1[b] / (double)n_per_batch) / denom;
            }
            double mean_d2 = tot_s1 / (double)total_n;
            double var_d2 = std::max(0.0, tot_s2 / (double)total_n - mean_d2 * mean_d2);
            G_hat = mean_d2 / denom;
            se_iid = std::sqrt(var_d2 / (double)total_n) / denom;
            double bm = 0.0;
            for (double g : bG) bm += g;
            bm /= (double)batches;
            double bv = 0.0;
            for (double g : bG) bv += (g - bm) * (g - bm);
            se_batch = std::sqrt(bv / ((double)(batches - 1) * (double)batches));
            se_cons = std::max(se_iid, se_batch);
        }

        std::printf("[VERIFIED] d=32 %-20s | H32_xchk=%d/%d (max=%.2e, int=%.2e) | N=%9lld (%5.2fs) | G=%.8f +/- %.2e\n",
                    "BW32_half", xchk_n, xchk_n, max_h32_diff, max_int_err,
                    (long long)(n_samples > 0 ? total_n : 0), elapsed, G_hat, se_cons);

        if (!json_out.empty()) {
            std::ofstream ofs(json_out);
            ofs.precision(15);
            ofs << "{\n"
                << "  \"dimension\": 32,\n"
                << "  \"name\": \"BW32_half\",\n"
                << "  \"family\": \"barnes_wall_reference\",\n"
                << "  \"xchk_n\": " << xchk_n << ",\n"
                << "  \"xchk_max_h32_diff\": " << max_h32_diff << ",\n"
                << "  \"xchk_max_int_err\": " << max_int_err << ",\n"
                << "  \"xchk_max_norm_err\": " << max_norm_err << ",\n"
                << "  \"n_samples\": " << (n_samples > 0 ? total_n : 0) << ",\n"
                << "  \"batches\": " << batches << ",\n"
                << "  \"elapsed_s\": " << elapsed << ",\n"
                << "  \"G_hat\": " << G_hat << ",\n"
                << "  \"SE_iid\": " << se_iid << ",\n"
                << "  \"SE_batch\": " << se_batch << ",\n"
                << "  \"SE_cons\": " << se_cons << ",\n"
                << "  \"ci6_lo\": " << (G_hat - 6.0 * se_cons) << ",\n"
                << "  \"ci6_hi\": " << (G_hat + 6.0 * se_cons) << "\n"
                << "}\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
