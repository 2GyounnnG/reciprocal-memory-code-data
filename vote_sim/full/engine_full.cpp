#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <limits>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
using Rng = std::mt19937_64;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr double field_error = 5e-9;

double draw(Rng& rng) { return (rng() >> 11) * 0x1.0p-53; }

struct Response {
    double lambda;
    const double* design;
    double operator()(double x) const {
        if (!design) return 0.5 * (1 + std::tanh(lambda * (x - 0.5)));
        if (design[5]) x = 1-x;
        const double z = (x-design[3])/design[4];
        if (design[2] && std::abs(z) < 1) x += design[2] * std::exp(1-1/(1-z*z));
        const double q = (1-design[0])*design[1] +
            design[0]*0.5*(1+std::tanh(lambda*(x-0.5)));
        return design[5] ? 1-q : q;
    }
};

const auto mode_parameters = [] {
    std::array<double, 118> coefficients{}, decays{}, rates{};
    for (int i = 0; i < int(rates.size()); ++i) {
        double t = std::exp(0.4 * (i - 110));
        rates[i] = t;
        decays[i] = std::exp(-t);
        coefficients[i] = 0.4 * t * decays[i];
    }
    return std::array{coefficients, decays, rates};
}();

struct Modes {
    std::array<double, 118> state{};
    double update(double vote) {
        const auto& coefficients = mode_parameters[0];
        const auto& decays = mode_parameters[1];
        double sum = 0;
        for (size_t i = 0; i < state.size(); ++i) {
            state[i] = state[i] * decays[i] + coefficients[i] * vote;
            sum += state[i];
        }
        return sum;
    }
};

extern "C" int deterministic(int n, int ell_lo, int ell_hi, int steps, double source,
    double u, double lambda, const double* table, const double* h, int bound,
    int inspect_from, int stride, double* result) {
    Modes modes;
    // Work with excess above the constant source. Initialize each exponential
    // sum analytically at release, with the weights included in the state.
    const int pulse = bound > 0 ? ell_hi : ell_lo;
    const int denominator_age = n + (bound > 0 ? ell_lo : ell_hi);
    double sum = 0;
    for (size_t i = 0; i < modes.state.size(); ++i) {
        const double t = mode_parameters[2][i];
        modes.state[i] = (u - source) * mode_parameters[0][i]
            * std::expm1(-t * pulse) / std::expm1(-t);
        sum += modes.state[i];
    }
    const Response q{lambda, table};
    double maximum = -1, minimum = 2, phi = missing;
    double release = source + (u - source) * h[pulse] / h[denominator_age];
    const double error = bound * field_error;
    for (int s = 0; s <= steps; ++s) {
        phi = std::clamp(source + sum / h[denominator_age + s] + error, 0.0, 1.0);
        if (s >= inspect_from) {
            maximum = std::max(maximum, phi);
            minimum = std::min(minimum, phi);
        }
        if (stride && (s % stride == 0 || s == steps)) result[4 + s / stride] = phi;
        if (s < steps) sum = modes.update(std::max(0.0, q(phi) - source));
    }
    result[0] = release;
    result[1] = phi;
    result[2] = maximum;
    result[3] = minimum;
    return steps;
}

double exact_field(const std::vector<uint8_t>& votes, int n, const double* h) {
    double sum = 0;
    for (int age = 1; age <= n; ++age) sum += double(votes[n-age]) / age;
    return sum / h[n];
}

struct AgePath {
    std::vector<uint8_t> votes;
    Modes modes;
    double numerator = 0;
    int n = 0;
    const double* h;
    double field() const { return numerator / h[n]; }
    double exact() const { return exact_field(votes, n, h); }
    void append(int vote) {
        votes.push_back(vote);
        ++n;
        numerator = modes.update(vote);
    }
    void natural(Rng& rng, Response q, double slope_bound) {
        const double coin = draw(rng);
        double p = q(field());
        if (std::abs(coin - p) <= slope_bound * field_error) p = q(exact());
        append(coin < p);
    }
};

// Rows are fixed-width doubles to keep the C ABI simple. The Python driver
// owns precision-sensitive integer seeds and the output column names.
extern "C" void age_cohort(int n, double source, double tube, double lambda,
    const double* table, double slope_bound, const double* h, uint64_t parent_seed,
    int arms, const int* lengths, const double* us, const int* delays,
    const int* delays_100, const int* delays_fixed, const uint64_t* seeds, double wall_budget,
    double* parent, double* output) {
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::duration<double>(wall_budget);
    const Response q{lambda, table};
    AgePath path{{}, {}, 0, 0, h};
    path.votes.reserve(n);
    Rng rng(parent_seed);
    const int freeze_end = n / 2;
    for (; path.n < freeze_end;) {
        if ((path.n & 4095) == 0 && Clock::now() >= deadline) {
            parent[0] = parent[3] = missing;
            parent[1] = 0;
            parent[2] = path.n;
            parent[4] = 1;
            parent[5] = std::chrono::duration<double>(Clock::now()-start).count();
            return;
        }
        path.append(draw(rng) < source);
    }
    parent[0] = path.exact();
    bool kept = true;
    bool expired = false;
    for (;;) {
        const double offset = std::abs(path.field() - source);
        kept = offset < tube - field_error ||
            (offset <= tube + field_error && std::abs(path.exact() - source) <= tube);
        if (!kept || path.n == n) break;
        if ((path.n & 4095) == 0 && Clock::now() >= deadline) {
            expired = true;
            break;
        }
        path.natural(rng, q, slope_bound);
    }
    parent[1] = kept && !expired;
    parent[2] = path.n;
    parent[3] = path.exact();
    parent[4] = expired;
    parent[5] = std::chrono::duration<double>(Clock::now()-start).count();
    if (!parent[1]) return;
    for (int i = 0; i < arms; ++i) {
        double* row = output + 9 * i;
        const auto arm_start = Clock::now();
        if (arm_start >= deadline) break;
        AgePath branch = path;
        const int ell = lengths[i], release = n + ell;
        std::array<std::pair<int, int>, 3> readouts{{
            {release + delays[i], 1},
            {delays_100 ? release + delays_100[i] : 0, 7},
            {delays_fixed ? release + delays_fixed[i] : 0, 8}
        }};
        std::sort(readouts.begin(), readouts.end());
        const int end = readouts.back().first;
        branch.votes.reserve(end);
        Rng arm_rng(seeds[i]);
        while (branch.n < n + ell) {
            branch.append(draw(arm_rng) < us[i]);
            if ((branch.n & 4095) == 0 && Clock::now() >= deadline) break;
        }
        if (branch.n == release) {
            row[0] = branch.exact();
            int last_readout = release;
            double field = row[0];
            for (const auto& [time, column] : readouts) {
                if (!time) continue;
                while (branch.n < time) {
                    if ((branch.n & 4095) == 0 && Clock::now() >= deadline) break;
                    branch.natural(arm_rng, q, slope_bound);
                }
                if (branch.n != time) break;
                if (time != last_readout) field = branch.exact();
                row[column] = field;
                last_readout = time;
            }
        }
        row[2] = branch.n - n;
        row[3] = branch.n == end;
        row[4] = std::chrono::duration<double>(Clock::now() - arm_start).count();
        row[5] = end;
        row[6] = n + ell;
    }
}

extern "C" void finite_path(int r, int reciprocal, const uint8_t* prep, const double* weights,
    const double* field_table, const double* probability_table, double lambda, double lower,
    double upper, double source_lower, double source_upper, const double* design,
    double reset, const double* levels, int64_t horizon, uint64_t seed,
    double wall_budget, double* raw) {
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::duration<double>(wall_budget);
    std::vector<double> ring(2*r);
    std::vector<uint8_t> core(r);
    int cursor = 0, marks = 0, word_count = 0;
    const uint64_t mask = (r <= 62 ? (uint64_t{1} << r) - 1 : 0);
    uint64_t word = 0;
    double field = 0;
    auto insert = [&](int bit) {
        cursor = cursor ? cursor-1 : r-1;
        word_count += bit - int(ring[cursor]);
        ring[cursor] = ring[cursor+r] = bit;
        word = ((word << 1) | bit) & mask;
        if (field_table) return field_table[word];
        if (!reciprocal) return double(word_count) / r;
        double a = 0, b = 0, c = 0, d = 0;
        int j = 0;
        for (; j+3 < r; j += 4) {
            a += ring[cursor+j] * weights[j];
            b += ring[cursor+j+1] * weights[j+1];
            c += ring[cursor+j+2] * weights[j+2];
            d += ring[cursor+j+3] * weights[j+3];
        }
        for (; j < r; ++j) a += ring[cursor+j] * weights[j];
        return (a+b)+(c+d);
    };
    int start_source = 0;
    for (int i = 0; i < 2*r; ++i) {
        field = insert(prep[i]);
        if (i >= r) {
            const int target = field >= lower && field <= upper;
            core[i-r] = target;
            marks += target;
            start_source += field >= source_lower && field <= source_upper;
        }
    }
    raw[0] = field;
    raw[1] = start_source;
    const int needed = (3*r+3) / 4;
    int mark_cursor = 0;
    int64_t first[4] = {-1, -1, -1, -1};
    int64_t attempt_start = -1, failures = 0, switched = -1;
    int64_t within_r_yes = 0, within_r_known = 0;
    int64_t n = 0;
    Rng rng(seed);
    const Response q{lambda, design};
    for (;;) {
        for (int i = 0; i < 4; ++i)
            if (first[i] < 0 && field >= levels[i]) first[i] = n;
        if (attempt_start < 0 && field >= levels[0]) attempt_start = n;
        if (marks >= needed) {
            switched = n;
            if (attempt_start >= 0) {
                ++within_r_known;
                within_r_yes += n - attempt_start <= r;
            }
            break;
        }
        if (attempt_start >= 0 && field <= reset) {
            ++failures;
            ++within_r_known;
            attempt_start = -1;
        }
        if (n == horizon || ((n & 4095) == 0 && Clock::now() >= deadline)) break;
        const double p = probability_table ? probability_table[word] : q(field);
        field = insert(draw(rng) < p);
        const int target = field >= lower && field <= upper;
        marks += target - core[mark_cursor];
        core[mark_cursor] = target;
        if (++mark_cursor == r) mark_cursor = 0;
        ++n;
    }
    if (switched < 0 && attempt_start >= 0 && n - attempt_start >= r) ++within_r_known;
    for (int i = 0; i < 4; ++i) raw[i+2] = first[i];
    raw[6] = switched;
    raw[7] = n;
    raw[8] = failures;
    raw[9] = attempt_start;
    raw[10] = within_r_yes;
    raw[11] = within_r_known;
    raw[12] = std::chrono::duration<double>(Clock::now()-start).count();
}
