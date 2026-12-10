#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct Random {
    uint64_t state;
    double uniform() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return (static_cast<double>(z >> 12) + 0.5) * 0x1p-52;
    }
    double wait(double rate) { return -std::log(uniform()) / rate; }
};

struct Event {
    double time;
    int sign;
};

struct Model {
    int id;
    double low, unstable, high, bound, plus0;
    explicit Model(int id_) : id(id_) {
        if (id == 0) {
            low = -2.2009908460675489;
            unstable = -0.17057330774608098;
            high = 2.8708960804583188;
            bound = 3.6298176353222962;
            plus0 = 1.2;
        } else {
            low = -2.2879814091540185;
            unstable = 0;
            high = 2.2879814091540185;
            bound = 3.0861612696304874;
            plus0 = 1;
        }
    }
    double plus(double phi) const { return plus0 * std::exp(std::tanh(phi)); }
    double total(double phi) const {
        const double e = std::exp(std::tanh(phi));
        return plus0 * e + 1 / e;
    }
};

struct Window {
    bool equal;
    int m;
    double log_m;
    std::deque<Event> events;
    explicit Window(bool equal_, int m_) : equal(equal_), m(m_), log_m(std::log1p(m_)) {}

    void expire(double t) {
        while (!events.empty() && events.front().time + m <= t) events.pop_front();
    }

    double value(double t) {
        expire(t);
        return value_at(t);
    }

    double value_at(double t) const {
        double sum = 0;
        for (const Event& event : events) {
            if (event.time + m <= t) continue;
            if (equal) sum += event.sign;
            else sum += event.sign / (1 + t - event.time);
        }
        const double denominator = equal ? m : log_m;
        return sum / denominator;
    }
};

struct Excursion {
    bool active = false;
    double start = -1, peak = -std::numeric_limits<double>::infinity();
    std::vector<double> starts, durations, peaks, ends;
    std::vector<bool> closed;
};

struct Track {
    double start = -1;
    std::array<double, 3> hit{-1, -1, -1};
    std::array<double, 2> occupation_escape{-1, -1};
    double smooth_escape = -1;
    std::array<Excursion, 2> excursions;
    int episodes_before_smooth = 0;
    bool instantaneous_above_ju_at_start = false;
    bool interrupted = false;
    bool switched() const {
        return smooth_escape >= 0 && occupation_escape[0] >= 0 && occupation_escape[1] >= 0;
    }
};

struct Simulator {
    using Clock = std::chrono::steady_clock;
    const Model& model;
    Window window;
    Random rng;
    const std::atomic<bool>& stop;
    Clock::time_point deadline;
    int direction;
    double source, radius, hit_mid;
    double now = 0, candidate = 0, next_grid = 0;
    double smooth_sum = 0;
    std::deque<double> smooth_values;
    std::deque<int> preparation_core_values;
    std::deque<int> core_values;
    int target_core_count = 0;
    int previous_core = -1;
    int hysteresis_label = -1;
    int preparation_phase = -1;
    uint64_t proposals = 0;

    Simulator(const Model& model_, bool equal, int m, int direction_, uint64_t seed,
              const std::atomic<bool>& stop_, Clock::time_point deadline_)
        : model(model_), window(equal, m), rng{seed}, stop(stop_), deadline(deadline_),
          direction(direction_),
          source(direction_ == 0 ? model_.low : model_.high),
          radius(.25 * std::min(model_.unstable - model_.low, model_.high - model_.unstable)),
          hit_mid((model_.unstable + model_.high) / 2) {}

    bool stop_requested() const {
        return stop.load() || Clock::now() >= deadline;
    }

    int core(double phi) const {
        if (std::abs(phi - model.low) <= radius) return 0;
        if (std::abs(phi - model.high) <= radius) return 1;
        return -1;
    }

    double smooth(double phi) {
        smooth_values.push_back(phi);
        smooth_sum += phi;
        if (smooth_values.size() > 12) {
            smooth_sum -= smooth_values.front();
            smooth_values.pop_front();
        }
        return smooth_values.size() == 12 ? smooth_sum / 12 : phi;
    }

    void remember_preparation_core(int sampled_core) {
        preparation_core_values.push_back(sampled_core);
        if (preparation_core_values.size() > static_cast<size_t>(2 * window.m))
            preparation_core_values.pop_front();
        previous_core = sampled_core;
    }

    void initialize_lattice(int m, double exponent) {
        const double ell = std::expm1(exponent * std::log1p(m));
        const double t0 = std::ceil(2 * (m + std::max(6., ell) + 1)) / 2;
        const int count = std::max(12, 2 * m + 1);
        const double first_grid = t0 - .5 * (count - 1);
        const double magnitude = std::abs(source);
        const int sign = source > 0 ? 1 : -1;
        int jump_index = 1;
        for (int i = 0; i < count; ++i) {
            const double t = first_grid + .5 * i;
            while (jump_index / magnitude <= t) {
                window.events.push_back({jump_index / magnitude, sign});
                ++jump_index;
            }
            const double phi = window.value(t);
            smooth(phi);
            remember_preparation_core(core(phi));
        }
        now = t0;
        next_grid = t0 + .5;
        candidate = now + rng.wait(model.bound);
        preparation_phase = direction;
    }

    void update_grid_phase(double phi) {
        const int sampled_core = core(smooth(phi));
        if (sampled_core >= 0) preparation_phase = sampled_core;
        remember_preparation_core(core(phi));
    }

    void advance_to(double t) {
        now = t;
        window.expire(t);
    }

    bool prepare(int m, double exponent) {
        initialize_lattice(m, exponent);
        const double minimum_end = now + 3.0 * m;
        while ((now < minimum_end || preparation_phase != direction) && !stop_requested()) {
            const double expiry = window.events.empty()
                ? std::numeric_limits<double>::infinity()
                : window.events.front().time + m;
            const double t = std::min({candidate, next_grid, expiry});
            advance_to(t);
            double phi = window.value(t);
            if (t == candidate) {
                const double draw = rng.uniform() * model.bound;
                const double plus = model.plus(phi);
                int jump = draw < plus ? 1 : draw < model.total(phi) ? -1 : 0;
                ++proposals;
                if (jump) {
                    window.events.push_back({t, jump});
                    phi = window.value(t);
                }
                candidate = t + rng.wait(model.bound);
            }
            if (t == next_grid) {
                update_grid_phase(phi);
                next_grid += .5;
            }
        }
        return !stop_requested();
    }

    Track observe(int m, double horizon) {
        Track track;
        track.start = now;
        const double end = now + horizon;
        const double escape_midpoint = (source + model.unstable) / 2;
        std::array<double, 3> thresholds{model.unstable, hit_mid, model.high - radius};
        hysteresis_label = direction;

        auto inspect_field = [&](double t, double phi) {
            const double elapsed = t - track.start;
            for (int i = 0; i < 3; ++i) {
                if (track.hit[i] < 0 && phi >= thresholds[i]) track.hit[i] = elapsed;
            }
            Excursion& excursion = track.excursions[0];
            if (!excursion.active && phi >= model.unstable) {
                excursion.active = true;
                excursion.start = elapsed;
                excursion.peak = phi;
            } else if (excursion.active) {
                excursion.peak = std::max(excursion.peak, phi);
                if (phi <= escape_midpoint) {
                    excursion.starts.push_back(excursion.start);
                    excursion.durations.push_back(elapsed - excursion.start);
                    excursion.peaks.push_back(excursion.peak);
                    excursion.ends.push_back(elapsed);
                    excursion.closed.push_back(true);
                    excursion.active = false;
                }
            }
        };

        auto inspect_grid = [&](double t, double phi) {
            const double elapsed = t - track.start;
            const double smoothed = smooth(phi);
            const int smoothed_core = core(smoothed);
            if (smoothed_core >= 0) {
                if (hysteresis_label < 0) hysteresis_label = smoothed_core;
                else if (smoothed_core != hysteresis_label) {
                    hysteresis_label = smoothed_core;
                    if (smoothed_core == 1 - direction && track.smooth_escape < 0)
                        track.smooth_escape = elapsed;
                }
            }
            const int interval_core = previous_core;
            previous_core = core(phi);
            const int raw_core = interval_core;
            core_values.push_back(raw_core);
            if (raw_core == 1 - direction) ++target_core_count;
            for (int a = 0; a < 2; ++a) {
                const int needed = static_cast<int>(std::ceil((a == 0 ? .6 : .8) * 2 * m));
                if (track.occupation_escape[a] < 0 &&
                    static_cast<int>(core_values.size()) >= 2 * m &&
                    target_core_count >= needed)
                    track.occupation_escape[a] = elapsed;
            }
            if (core_values.size() > static_cast<size_t>(2 * m)) {
                if (core_values.front() == 1 - direction) --target_core_count;
                core_values.pop_front();
            }
        };

        core_values = preparation_core_values;
        target_core_count = static_cast<int>(std::count(
            core_values.begin(), core_values.end(), 1 - direction));
        for (int a = 0; a < 2; ++a) {
            const int needed = static_cast<int>(std::ceil((a == 0 ? .6 : .8) * 2 * m));
            if (target_core_count >= needed)
                track.occupation_escape[a] = 0;
        }
        double phi = window.value(now);
        inspect_field(now, phi);
        track.instantaneous_above_ju_at_start = window.value(now) >= model.unstable;
        while (now < end && !track.switched() && !stop_requested()) {
            const double expiry = window.events.empty()
                ? std::numeric_limits<double>::infinity()
                : window.events.front().time + m;
            const double t = std::min({candidate, next_grid, expiry, end});
            if (!window.equal && track.excursions[0].active && t > now) {
                const double threshold = escape_midpoint;
                double left = now;
                double left_value = window.value_at(left);
                const double continuous_end = t == expiry ? std::nextafter(t, now) : t;
                for (int sample = 1; sample <= 32; ++sample) {
                    const double right = left + (continuous_end - now) / 32;
                    const double right_value = window.value_at(right);
                    track.excursions[0].peak =
                        std::max(track.excursions[0].peak, right_value);
                    if (left_value > threshold && right_value <= threshold) {
                        double lo = left, hi = right;
                        for (int iteration = 0; iteration < 40; ++iteration) {
                            const double mid = (lo + hi) / 2;
                            if (window.value_at(mid) <= threshold) hi = mid;
                            else lo = mid;
                        }
                        Excursion& excursion = track.excursions[0];
                        const double elapsed = hi - track.start;
                        excursion.starts.push_back(excursion.start);
                        excursion.durations.push_back(elapsed - excursion.start);
                        excursion.peaks.push_back(excursion.peak);
                        excursion.ends.push_back(elapsed);
                        excursion.closed.push_back(true);
                        excursion.active = false;
                        break;
                    }
                    left = right;
                    left_value = right_value;
                }
            }
            advance_to(t);
            phi = window.value(t);
            if (t == expiry) inspect_field(t, phi);
            if (t == candidate) {
                const double draw = rng.uniform() * model.bound;
                const double plus = model.plus(phi);
                const int jump = draw < plus ? 1 : draw < model.total(phi) ? -1 : 0;
                ++proposals;
                if (jump) {
                    window.events.push_back({t, jump});
                    phi = window.value(t);
                    inspect_field(t, phi); // Check the instantaneous field after every jump.
                }
                candidate = t + rng.wait(model.bound);
            }
            if (t == next_grid) {
                inspect_grid(t, phi);
                next_grid += .5;
            }
            if (t == end) break;
        }
        track.interrupted = stop_requested() && !track.switched() && now < end;
        Excursion& excursion = track.excursions[0];
        if (excursion.active) {
            const double elapsed = now - track.start;
            excursion.starts.push_back(excursion.start);
            excursion.durations.push_back(elapsed - excursion.start);
            excursion.peaks.push_back(excursion.peak);
            excursion.ends.push_back(elapsed);
            excursion.closed.push_back(false);
            excursion.active = false;
        }
        track.episodes_before_smooth = 0;
        for (size_t i = 0; i < excursion.ends.size(); ++i)
            if (excursion.closed[i] &&
                (track.smooth_escape < 0 || excursion.ends[i] <= track.smooth_escape))
                ++track.episodes_before_smooth;
        return track;
    }
};

double exponent_for(int model, int direction) {
    if (model == 1) return .8287909644996183;
    return direction == 0 ? .7434426167709361 : .8694031799277444;
}

void write_values(std::ostream& out, const std::vector<double>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

void write_flags(std::ostream& out, const std::vector<bool>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << (values[i] ? "true" : "false");
    }
    out << ']';
}

void write_track(std::ostream& out, const Model& model, bool equal, int m,
                 const std::string& kernel_name, const std::string& model_name,
                 const std::string& role, int rep, uint64_t seed, double horizon,
                 const Simulator& simulator,
                 const Track* track, double path_wall_seconds, bool prepared,
                 const std::string& stop_reason) {
    out << std::setprecision(17)
        << "{\"kernel\":\"" << kernel_name << "\",\"model\":\"" << model_name
        << "\",\"M\":" << m << ",\"direction\":\"low_to_high\""
        << ",\"role\":\"" << role << "\",\"rep\":" << rep
        << ",\"seed\":" << seed << ",\"H\":" << horizon
        << ",\"proposals\":" << simulator.proposals
        << ",\"j1\":" << model.low << ",\"ju\":" << model.unstable
        << ",\"j2\":" << model.high << ",\"radius\":" << simulator.radius
        << ",\"b\":" << model.high - simulator.radius
        << ",\"prep_end\":" << simulator.now
        << ",\"prepared\":" << (prepared ? "true" : "false")
        << ",\"path_wall_seconds\":" << path_wall_seconds
        << ",\"runner_budget_kind\":\"" << stop_reason << "\"";
    if (!prepared) {
        out << ",\"run_status\":\"interrupted_preparation\",\"completed\":false}\n";
        return;
    }

    const double observed = simulator.now - track->start;
    const bool reached_horizon = observed >= horizon;
    const bool completed = !track->interrupted;
    const char* status = track->interrupted ? "cell_wall_budget_interrupted" :
                         track->switched() ? "all_labels_switched" : "H_cutoff";
    const Excursion& excursion = track->excursions[0];
    out << ",\"run_status\":\"" << status << "\",\"completed\":"
        << (completed ? "true" : "false")
        << ",\"instantaneous_above_ju_at_start\":"
        << (track->instantaneous_above_ju_at_start ? "true" : "false")
        << ",\"observation_end_elapsed\":" << observed
        << ",\"reached_H\":" << (reached_horizon ? "true" : "false")
        << ",\"hit_ju\":" << track->hit[0]
        << ",\"hit_mid_j2\":" << track->hit[1]
        << ",\"hit_b\":" << track->hit[2]
        << ",\"esc_occ06\":" << track->occupation_escape[0]
        << ",\"esc_occ08\":" << track->occupation_escape[1]
        << ",\"esc_smooth\":" << track->smooth_escape
        << ",\"censored_hit_ju\":" << (track->hit[0] < 0 ? "true" : "false")
        << ",\"censored_hit_mid_j2\":" << (track->hit[1] < 0 ? "true" : "false")
        << ",\"censored_hit_b\":" << (track->hit[2] < 0 ? "true" : "false")
        << ",\"censored_occ06\":" << (track->occupation_escape[0] < 0 ? "true" : "false")
        << ",\"censored_occ08\":" << (track->occupation_escape[1] < 0 ? "true" : "false")
        << ",\"censored_smooth\":" << (track->smooth_escape < 0 ? "true" : "false")
        << ",\"first_excursion_start\":"
        << (excursion.starts.empty() ? -1 : excursion.starts.front())
        << ",\"first_excursion_to_occ06\":"
        << (excursion.starts.empty() || track->occupation_escape[0] < 0 ? -1 :
            track->occupation_escape[0] - excursion.starts.front())
        << ",\"first_excursion_to_occ08\":"
        << (excursion.starts.empty() || track->occupation_escape[1] < 0 ? -1 :
            track->occupation_escape[1] - excursion.starts.front())
        << ",\"first_excursion_to_smooth\":"
        << (excursion.starts.empty() || track->smooth_escape < 0 ? -1 :
            track->smooth_escape - excursion.starts.front())
        << ",\"episodes_before_smooth\":" << track->episodes_before_smooth
        << ",\"excursion_count\":" << excursion.starts.size()
        << ",\"episode_starts\":";
    write_values(out, excursion.starts);
    out << ",\"episode_durations\":";
    write_values(out, excursion.durations);
    out << ",\"episode_ends\":";
    write_values(out, excursion.ends);
    out << ",\"episode_closed\":";
    write_flags(out, excursion.closed);
    out << ",\"episode_peaks\":";
    write_values(out, excursion.peaks);
    out << ",\"episode_post_M_smooth\":[";
    for (size_t i = 0; i < excursion.starts.size(); ++i) {
        if (i) out << ',';
        const double escape = track->smooth_escape;
        out << (escape >= excursion.starts[i] && escape <= excursion.starts[i] + m
                    ? "true" : "false");
    }
    out << "],\"episode_post_M_occ08\":[";
    for (size_t i = 0; i < excursion.starts.size(); ++i) {
        if (i) out << ',';
        const double escape = track->occupation_escape[1];
        out << (escape >= excursion.starts[i] && escape <= excursion.starts[i] + m
                    ? "true" : "false");
    }
    out << "]}\n";
    (void)equal;
}

int main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    if (argc != 13) {
        std::cerr << "usage: two_clocks_full OUTPUT kernel model M H seed_base workers "
                     "first_rep task_count wall_budget_seconds role stop_reason\n";
        return 2;
    }
    const auto wall_start = Clock::now();
    const std::clock_t cpu_start = std::clock();
    const std::string output_path = argv[1];
    const std::string kernel_name = argv[2];
    const std::string model_name = argv[3];
    const int m = std::stoi(argv[4]);
    const double horizon = std::stod(argv[5]);
    const uint64_t seed_base = std::stoull(argv[6]);
    const int worker_count = std::stoi(argv[7]);
    const int first_rep = std::stoi(argv[8]);
    const int task_count = std::stoi(argv[9]);
    const double wall_budget = std::stod(argv[10]);
    const std::string role = argv[11];
    const std::string stop_reason = argv[12];
    if ((kernel_name != "recip" && kernel_name != "equal") ||
        (model_name != "asym" && model_name != "sym") ||
        (role != "pilot" && role != "production") ||
        worker_count < 1 || task_count < 1 || wall_budget <= 0)
        return 2;

    std::ofstream out(output_path, std::ios::app);
    if (!out) return 3;
    const int model_id = model_name == "sym" ? 1 : 0;
    const Model model(model_id);
    const bool equal = kernel_name == "equal";
    const auto deadline = wall_start + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(wall_budget));
    std::atomic<bool> stop{false};
    std::atomic<int> next_task{0};
    std::atomic<int> started{0};
    std::atomic<int> written{0};
    std::mutex output_mutex;
    std::vector<std::thread> threads;
    const int n_threads = std::min(worker_count, task_count);

    for (int worker = 0; worker < n_threads; ++worker) {
        threads.emplace_back([&] {
            while (!stop.load()) {
                if (Clock::now() >= deadline) {
                    stop.store(true);
                    break;
                }
                const int task = next_task.fetch_add(1);
                if (task >= task_count) break;
                ++started;
                const int rep = first_rep + task;
                const uint64_t seed = seed_base + static_cast<uint64_t>(rep);
                const auto path_start = Clock::now();
                Simulator simulator(model, equal, m, 0, seed, stop, deadline);
                const bool prepared = simulator.prepare(m, exponent_for(model_id, 0));
                if (!prepared) {
                    const double path_wall = std::chrono::duration<double>(
                        Clock::now() - path_start).count();
                    std::lock_guard<std::mutex> lock(output_mutex);
                    write_track(out, model, equal, m, kernel_name, model_name, role,
                                rep, seed, horizon, simulator, nullptr, path_wall, false,
                                stop_reason);
                    out.flush();
                    ++written;
                    break;
                }
                Track track = simulator.observe(m, horizon);
                const double path_wall = std::chrono::duration<double>(
                    Clock::now() - path_start).count();
                std::lock_guard<std::mutex> lock(output_mutex);
                write_track(out, model, equal, m, kernel_name, model_name, role,
                            rep, seed, horizon, simulator, &track, path_wall, true,
                            stop_reason);
                out.flush();
                ++written;
                if (track.interrupted) break;
            }
        });
    }
    for (auto& thread : threads) thread.join();
    out.flush();
    const double wall_seconds = std::chrono::duration<double>(Clock::now()-wall_start).count();
    const double cpu_seconds = static_cast<double>(std::clock()-cpu_start)/CLOCKS_PER_SEC;
    std::cerr << std::setprecision(12)
              << "{\"wall_seconds\":" << wall_seconds
              << ",\"cpu_seconds\":" << cpu_seconds
              << ",\"threads\":" << n_threads
              << ",\"requested\":" << task_count
              << ",\"started\":" << started.load()
              << ",\"written\":" << written.load()
              << ",\"budget_seconds\":" << wall_budget << "}\n";
    return 0;
}
