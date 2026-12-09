// Real-rate marked Poisson thinning. The reciprocal branch follows
// round8/sims/finite.cpp; the equal branch differs only in its memory kernel.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../historical/sims/model_data.hpp"

constexpr double step = 0.5;
constexpr int workers = 12;
using Clock = std::chrono::steady_clock;

struct Random {
    uint64_t state;
    double uniform() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return (static_cast<double>(z >> 12) + 0.5) * 0x1p-52;
    }
    double wait(double rate) { return -std::log(uniform())/rate; }
};

struct Rate {
    double forward, total;
    int mark(double draw) const {
        return draw < forward ? 1 : draw < total ? -1 : 0;
    }
};

struct Model {
    int id;
    double low, middle, high, bound;
    Model(int id_) : id(id_) {
        const double* p = id ? model_data::symmetric : model_data::base;
        low = p[0]; middle = p[1]; high = p[2]; bound = p[3];
    }
    Rate rate(double phi) const {
        const double e = std::exp(std::tanh(phi));
        const double plus = (id == 0 ? 1.2 : 1.)*e;
        return {plus, plus+1/e};
    }
};

template<bool equal>
struct Window {
    std::vector<double> times, signs;
    size_t first = 0;
    int net = 0;
    double m, log_m;
    explicit Window(int length) : m(length), log_m(std::log1p(m)) {
        times.reserve(16*length+64);
        signs.reserve(16*length+64);
    }
    double value(double t) {
        while (first < times.size() && times[first] <= t-m) {
            if constexpr (equal) net -= static_cast<int>(signs[first]);
            ++first;
        }
        if constexpr (equal) {
            return net / std::max(std::min(t,m),1.);
        } else {
            double sum = 0;
            #pragma clang loop vectorize(enable) interleave(enable)
            for (size_t i=first; i<times.size(); ++i) sum += signs[i]/(1+(t-times[i]));
            return sum / (t>=m ? log_m : std::log1p(std::max(t,1.)));
        }
    }
    void push(double t, int jump) {
        if (first >= 1024 && 2*first >= times.size()) {
            times.erase(times.begin(), times.begin()+first);
            signs.erase(signs.begin(), signs.begin()+first);
            first = 0;
        }
        times.push_back(t);
        signs.push_back(jump);
        if constexpr (equal) net += jump;
    }
};

struct Label {
    int phase = -1, first = -1;
    double start = -1, first_duration = -1, final_duration = 0;
    std::array<int,2> n{}, starts{};
    std::array<double,2> incident{};
    std::array<std::array<int,2>,2> half_n{};
    std::array<std::array<double,2>,2> half_s{};

    void observe(int core, double t, int half) {
        if (core >= 0 && core != phase) {
            if (phase < 0) {
                first = core;
            } else {
                if (first_duration < 0) first_duration = t-start;
                else incident[phase] += t-start;
                ++n[phase];
                ++starts[core];
                ++half_n[half][phase];
            }
            phase = core;
            start = t;
        }
        if (phase >= 0) half_s[half][phase] += step;
    }
    void finish(double end) {
        if (phase < 0) return;
        final_duration = end-start;
        if (first_duration < 0) first_duration = final_duration;
        else incident[phase] += final_duration;
    }
};

struct Path {
    uint64_t seed = 0, candidates = 0, accepted = 0;
    std::array<Label,2> labels;
};

template<bool equal>
Path simulate(const Model& model, int m, double burn, double span, uint64_t seed,
              const std::vector<Rate>& cached) {
    Window<equal> window(m);
    Random rng{seed};
    Path path{};
    path.seed = seed;
    constexpr size_t width = 12;
    std::array<double,width> smooth{};
    size_t slot = 0;
    double sum = 0;
    const double scale = std::min(model.middle-model.low, model.high-model.middle);
    const double end = burn+span, midpoint = burn+span/2;
    double next = rng.wait(model.bound);
    for (double t=burn-12; t<end; t+=step) {
        while (next <= t) {
            const double phi = window.value(next);
            Rate rate;
            if constexpr (equal) {
                const int offset = static_cast<int>(cached.size()/2);
                const int index = offset + window.net;
                rate = next >= m && index >= 0 && index < static_cast<int>(cached.size())
                    ? cached[index] : model.rate(phi);
            } else {
                rate = model.rate(phi);
            }
            const int jump = rate.mark(rng.uniform()*model.bound);
            ++path.candidates;
            if (jump) {
                window.push(next, jump);
                ++path.accepted;
            }
            next += rng.wait(model.bound);
        }
        const double phi = window.value(t);
        sum += phi;
        sum -= smooth[slot];
        smooth[slot] = phi;
        slot = (slot+1) % width;
        if (t < burn) continue;
        const double average = sum/width;
        for (size_t i=0; i<path.labels.size(); ++i) {
            const double radius = scale*(i == 0 ? 0.25 : 0.40);
            const int core = std::abs(average-model.low) <= radius ? 0 :
                             std::abs(average-model.high) <= radius ? 1 : -1;
            path.labels[i].observe(core, t, t >= midpoint);
        }
    }
    for (auto& label : path.labels) label.finish(end);
    return path;
}

template<class T>
void pair(std::ostream& file, const std::array<T,2>& value) {
    file << '[' << value[0] << ',' << value[1] << ']';
}

void save(std::ostream& file, const Path& path, double burn, double span) {
    file << "{\"seed\":" << path.seed << ",\"burn\":" << burn << ",\"span\":" << span
         << ",\"proposals\":" << path.candidates << ",\"accepted\":" << path.accepted << ",\"labels\":[";
    for (size_t i=0; i<path.labels.size(); ++i) {
        const Label& label = path.labels[i];
        if (i) file << ',';
        file << "{\"switches\":"; pair(file,label.n);
        file << ",\"starts\":"; pair(file,label.starts);
        file << ",\"first_phase\":" << label.first << ",\"first_duration\":" << label.first_duration
             << ",\"final_duration\":" << label.final_duration << ",\"incident_observed_time\":";
        pair(file,label.incident);
        file << ",\"half_switches\":["; pair(file,label.half_n[0]);
        file << ','; pair(file,label.half_n[1]);
        file << "],\"half_exposure\":["; pair(file,label.half_s[0]);
        file << ','; pair(file,label.half_s[1]);
        file << "]}";
    }
    file << "]}\n";
}

std::vector<Rate> cache_rates(const Model& model, int m) {
    const int radius = 16*m;
    std::vector<Rate> cached;
    for (int net=-radius; net<=radius; ++net)
        cached.push_back(model.rate(static_cast<double>(net)/m));
    return cached;
}

void check_equal(std::ostream& file) {
    uint64_t compared = 0, post = 0;
    double max_error = 0;
    for (int m : {3,4,6,8,12,16,24,32,48,64}) {
        Window<true> single(m);
        single.push(1, 1);
        if (single.value(std::nextafter(1.+m,0.)) == 0 || single.value(1.+m) != 0)
            throw std::runtime_error("cutoff convention");
        for (int id : {0,1}) for (int i=0; i<12; ++i) {
            const Model model(id);
            const auto cached = cache_rates(model, m);
            Random rng{1020000000ULL+10000*m+100*id+i};
            Window<true> window(m);
            std::vector<std::pair<double,int>> full;
            auto direct = [&](double t) {
                double count = 0;
                for (const auto& [time, jump] : full)
                    if (time<=t && time>t-m) count += jump;
                return count/std::max(std::min(t, static_cast<double>(m)),1.);
            };
            for (double t=rng.wait(model.bound); t<4*m+50; t+=rng.wait(model.bound)) {
                const double value = window.value(t), expect = direct(t);
                const Rate actual = model.rate(value), reference = model.rate(expect);
                if (t >= m) {
                    const int index = static_cast<int>(cached.size()/2)+window.net;
                    if (index >= 0 && index < static_cast<int>(cached.size()) &&
                        (cached[index].forward != actual.forward || cached[index].total != actual.total))
                        throw std::runtime_error("rate cache");
                }
                max_error = std::max(max_error, std::abs(value-expect));
                const double draw = rng.uniform()*model.bound;
                const int jump = actual.mark(draw);
                if (value != expect || jump != reference.mark(draw))
                    throw std::runtime_error("candidate mismatch");
                ++compared;
                if (jump) {
                    window.push(t,jump);
                    full.emplace_back(t,jump);
                    const double error = std::abs(window.value(t)-direct(t));
                    if (error != 0) throw std::runtime_error("post-jump mismatch");
                    max_error = std::max(max_error,error);
                    ++post;
                }
            }
        }
    }
    file << "{\"candidates\":" << compared << ",\"post_jump\":" << post
         << ",\"max_abs_phi_error\":" << max_error << ",\"boundary_checks\":10}\n";
}

int main(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("check output | kernel output model M burn span reps seed");
    const std::string mode = argv[1];
    std::ofstream file(argv[2]);
    if (!file) throw std::runtime_error("output open failed");
    file << std::setprecision(17);
    const auto begin = Clock::now();
    const auto cpu = std::clock();
    uint64_t candidates = 0;
    if (mode == "check") {
        check_equal(file);
    } else {
        if (argc != 9 || (mode != "equal" && mode != "recip")) throw std::invalid_argument("run arguments");
        const int id = std::stoi(argv[3]), m = std::stoi(argv[4]), reps = std::stoi(argv[7]);
        const double burn = std::stod(argv[5]), span = std::stod(argv[6]);
        const uint64_t seed = std::stoull(argv[8]);
        if (id < 0 || id > 1 || m <= 0 || reps <= 0 ||
            burn < 3*m || burn < 12 || std::fmod(burn,.5) != 0 ||
            span <= 0 || std::fmod(span,1.) != 0) throw std::invalid_argument("model, grid or span");
        const Model model(id);
        const auto cached = mode == "equal" ? cache_rates(model, m) : std::vector<Rate>{};
        std::vector<Path> paths(reps);
        std::atomic<int> queue{0};
        std::vector<std::thread> threads;
        for (int j=0; j<std::min(workers,reps); ++j) {
            threads.emplace_back([&] {
                for (int i=queue++; i<reps; i=queue++) {
                    paths[i] = mode == "equal" ? simulate<true>(model,m,burn,span,seed+i,cached)
                                               : simulate<false>(model,m,burn,span,seed+i,cached);
                }
            });
        }
        for (auto& thread : threads) thread.join();
        for (const auto& path : paths) {
            save(file,path,burn,span);
            candidates += path.candidates;
        }
    }
    file.flush();
    if (!file) throw std::runtime_error("output write failed");
    std::cout << std::setprecision(12) << "{\"wall\":" << std::chrono::duration<double>(Clock::now()-begin).count()
              << ",\"cpu\":" << static_cast<double>(std::clock()-cpu)/CLOCKS_PER_SEC
              << ",\"candidates\":" << candidates << "}\n";
}
