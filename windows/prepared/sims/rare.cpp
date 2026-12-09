// Reuse the round-10 rates, RNG, window implementation, and model constants.
#define main round10_entry_point
#include "../../stationary/sims/finite.cpp"
#undef main
#include <deque>
#include <set>
#include <sstream>

struct Counts {
    uint64_t candidates = 0;
    uint64_t accepted = 0;
};

template<bool equal>
struct State {
    Window<equal> window;
    Random rng;
    double t = -0.5;
    double next = 0;
    int phase = -1;
    int core = -1;
    std::deque<double> fields;
    double ell;
    size_t field_count;
    int ancestor = -1;
    int source_path = -1;
    bool absorbed = false;

    State(int m, uint64_t seed, const Model& model, double exponent)
        : window(m), rng{seed}, ell(std::expm1(exponent*std::log1p(m))),
          field_count(static_cast<size_t>(std::ceil(std::max(6., ell)/step))) {
        next = rng.wait(model.bound);
    }

    void candidate(const Model& model, Counts& counts) {
        const double phi = window.value(next);
        const int jump = model.rate(phi).mark(rng.uniform()*model.bound);
        ++counts.candidates;
        if (jump) {
            window.push(next, jump);
            ++counts.accepted;
        }
        next += rng.wait(model.bound);
    }

    double average(double width) const {
        double sum = 0;
        double remaining = width;
        for (auto it=fields.rbegin(); it!=fields.rend() && remaining>0; ++it) {
            const double weight = std::min(remaining, step);
            sum += weight*(*it);
            remaining -= weight;
        }
        return sum/width;
    }

    void advance(const Model& model, Counts& counts, bool label) {
        t += step;
        while (next <= t) candidate(model, counts);
        fields.push_back(window.value(t));
        if (fields.size() > field_count) fields.pop_front();
        const double smooth = average(6);
        const double radius = .25*std::min(model.middle-model.low, model.high-model.middle);
        core = std::abs(smooth-model.low)<=radius ? 0 :
               std::abs(smooth-model.high)<=radius ? 1 : -1;
        if (label && core>=0) phase = core;
    }

    double coordinate(const Model& model, int direction, int coordinate_id) const {
        const double radius = .25*std::min(model.middle-model.low, model.high-model.middle);
        const double from = direction==0 ? model.low+radius : model.high-radius;
        const double to = direction==0 ? model.high-radius : model.low+radius;
        return (average(coordinate_id==1 ? ell : 6)-from)/(to-from);
    }

    std::string archive() const {
        std::ostringstream out;
        out << std::setprecision(17) << window.m << ' ' << window.first << ' '
            << window.net << ' ' << rng.state << ' ' << t << ' ' << next << ' '
            << phase << ' ' << core << ' ' << ell << ' ' << field_count << ' '
            << ancestor << ' ' << source_path << ' ' << absorbed << '\n';
        out << window.times.size() << '\n';
        for (size_t i=0; i<window.times.size(); ++i)
            out << window.times[i] << ' ' << window.signs[i] << '\n';
        out << fields.size() << '\n';
        for (double field : fields) out << field << '\n';
        return out.str();
    }

    static State restore(const std::string& text, const Model& model) {
        std::istringstream in(text);
        int m;
        in >> m;
        State state(m, 1, model, .8);
        in >> state.window.first >> state.window.net >> state.rng.state >> state.t
           >> state.next >> state.phase >> state.core >> state.ell >> state.field_count
           >> state.ancestor >> state.source_path >> state.absorbed;
        size_t n;
        in >> n;
        state.window.times.resize(n);
        state.window.signs.resize(n);
        for (size_t i=0; i<n; ++i) in >> state.window.times[i] >> state.window.signs[i];
        in >> n;
        state.fields.resize(n);
        for (double& field : state.fields) in >> field;
        if (!in) throw std::runtime_error("incomplete archive");
        return state;
    }
};

double exponent(int model, int direction) {
    return model ? .8287909644996183 : direction ? .8694031799277444 : .7434426167709361;
}

template<bool equal>
struct Source {
    std::vector<State<equal>> roots;
    double exposure = 0;
    uint64_t crossings = 0;
    uint64_t direct_exits = 0;
    uint64_t preparation_attempts = 0;
    uint64_t preparation_failed = 0;
    double burn_sum = 0;
    double burn_min = 1e300;
    std::vector<double> path_exposure;
    std::vector<uint64_t> path_crossings;
    std::vector<int> path_exits;
    Counts counts;
};

template<bool equal>
State<equal> lattice_state(const Model& model, int m, int direction, uint64_t seed) {
    State<equal> state(m,seed,model,exponent(model.id,direction));
    const double drift = direction==0 ? model.low : model.high;
    const double magnitude = std::abs(drift);
    const int sign = drift>0 ? 1 : -1;
    const double t0 = std::ceil(2*(m+std::max(6.,state.ell)+1))/2;
    int jump_index = 1;
    const double first_grid = t0-step*(state.field_count-1);
    for (size_t grid=0; grid<state.field_count; ++grid) {
        const double t = first_grid+step*grid;
        while (jump_index/magnitude <= t) {
            state.window.push(jump_index/magnitude,sign);
            ++jump_index;
        }
        state.fields.push_back(state.window.value(t));
    }
    state.t = t0;
    state.phase = direction;
    const double radius = .25*std::min(model.middle-model.low,model.high-model.middle);
    if (std::abs(state.average(6)-drift)>radius)
        throw std::runtime_error("deterministic history outside source core");
    state.core = direction;
    state.next = t0+state.rng.wait(model.bound);
    return state;
}

template<bool equal>
Source<equal> collect(const Model& model, int m, int direction, int paths,
                      double span, size_t particles, uint64_t seed) {
    Source<equal> source;
    Random reservoir{seed+UINT64_C(0x123456789)};
    for (int path=0; path<paths; ++path) {
        auto state = lattice_state<equal>(model,m,direction,seed+source.preparation_attempts);
        double preparation_start = state.t;
        while (true) {
            ++source.preparation_attempts;
            const double burn_end = state.t+3*m;
            while ((state.t<burn_end || state.core!=direction) && state.phase==direction)
                state.advance(model,source.counts,true);
            if (state.phase==direction) break;
            ++source.preparation_failed;
            state = lattice_state<equal>(model,m,direction,seed+source.preparation_attempts);
            preparation_start = state.t;
        }
        source.burn_sum += state.t-preparation_start;
        source.burn_min = std::min(source.burn_min,state.t-preparation_start);
        const double end = state.t+span;
        const double initial_exposure = source.exposure;
        const uint64_t initial_crossings = source.crossings;
        int exited = 0;
        // Finish the last attempt at A or B, so no crossing is cut by censoring.
        while (state.t<end || state.core!=direction) {
            const int old_core = state.core;
            const int old_phase = state.phase;
            source.exposure += step;
            state.advance(model,source.counts,true);
            if (old_phase==direction && state.phase==1-direction) {
                ++source.direct_exits;
                exited = 1;
            }
            if (old_phase==direction && old_core==direction && state.core!=direction) {
                ++source.crossings;
                state.ancestor = static_cast<int>(source.crossings-1);
                state.source_path = path;
                state.absorbed = state.core==1-direction;
                if (source.roots.size()<particles) {
                    source.roots.push_back(state);
                } else {
                    const uint64_t index = static_cast<uint64_t>(reservoir.uniform()*source.crossings);
                    if (index<particles) source.roots[index] = state;
                }
            }
            if (exited) break;
        }
        source.path_exposure.push_back(source.exposure-initial_exposure);
        source.path_crossings.push_back(source.crossings-initial_crossings);
        source.path_exits.push_back(exited);
    }
    return source;
}

struct Level {
    int index;
    double threshold;
    size_t survivors;
    size_t root_ancestors;
    size_t path_ancestors;
    double probability;
};

struct Estimate {
    double probability = 1;
    bool collapsed = false;
    std::vector<Level> levels;
    Counts counts;
};

template<bool equal>
Estimate split(const std::vector<State<equal>>& roots, const Model& model,
               int direction, int coordinate_id, int particles, int interfaces,
               uint64_t seed, double target_coordinate=-1) {
    Estimate result;
    if (roots.empty()) {
        result.collapsed = true;
        result.probability = 0;
        return result;
    }
    Random rng{seed};
    std::vector<State<equal>> population;
    population.reserve(particles);
    for (int i=0; i<particles; ++i)
        population.push_back(roots[static_cast<size_t>(rng.uniform()*roots.size())]);
    for (int level=1; level<=interfaces+1; ++level) {
        const bool last = level==interfaces+1;
        const double threshold = target_coordinate>0
            ? target_coordinate*level/(interfaces+1) : .8*level/interfaces;
        std::vector<State<equal>> survivors;
        survivors.reserve(particles);
        for (auto& parent : population) {
            State<equal> state = parent;
            state.rng.state = static_cast<uint64_t>(rng.uniform()*0x1p52);
            state.next = state.t+state.rng.wait(model.bound);
            while (true) {
                // Every interface includes B as an absorbing success.
                if (state.absorbed || state.core==1-direction) {
                    state.absorbed = true;
                    survivors.push_back(std::move(state));
                    break;
                }
                if (state.core==direction) break;
                const double coordinate = state.coordinate(model,direction,coordinate_id);
                if ((target_coordinate>0 || !last) && coordinate>=threshold) {
                    survivors.push_back(std::move(state));
                    break;
                }
                state.advance(model,result.counts,true);
            }
        }
        result.probability *= static_cast<double>(survivors.size())/particles;
        std::set<int> roots_seen, paths_seen;
        for (const auto& state : survivors) {
            roots_seen.insert(state.ancestor);
            paths_seen.insert(state.source_path);
        }
        result.levels.push_back({level,threshold,survivors.size(),roots_seen.size(),
                                 paths_seen.size(),result.probability});
        if (std::min(roots_seen.size(),paths_seen.size())<20) {
            result.collapsed = true;
            return result;
        }
        if (last) return result;
        population.clear();
        for (int i=0; i<particles; ++i)
            population.push_back(survivors[static_cast<size_t>(rng.uniform()*survivors.size())]);
    }
    return result;
}

void save_estimate(std::ostream& out, const Estimate& estimate) {
    out << "{\"p\":" << estimate.probability
        << ",\"collapsed\":" << (estimate.collapsed ? "true" : "false")
        << ",\"candidates\":" << estimate.counts.candidates << ",\"levels\":[";
    bool first = true;
    for (const auto& level : estimate.levels) {
        if (!first) out << ',';
        first = false;
        out << "{\"level\":" << level.index << ",\"threshold\":" << level.threshold
            << ",\"survivors\":" << level.survivors << ",\"root_ancestors\":" << level.root_ancestors
            << ",\"path_ancestors\":" << level.path_ancestors << ",\"p\":" << level.probability << '}';
    }
    out << "]}";
}

template<bool equal>
void run_cell(std::ostream& out, int id, int m, int direction, int repeats,
              int paths, double span, int particles, int interfaces, uint64_t seed,
              bool easy) {
    const Model model(id);
    for (int rep=0; rep<repeats; ++rep) {
        const uint64_t source_seed = seed+rep*100000;
        auto source = collect<equal>(model,m,direction,paths,span,particles,source_seed);
        out << "{\"rep\":" << rep << ",\"source_seed\":" << source_seed
            << ",\"kernel\":\"" << (equal ? "equal" : "recip") << "\",\"model\":" << id
            << ",\"M\":" << m << ",\"direction\":" << direction
            << ",\"paths\":" << paths << ",\"span\":" << span << ",\"particles\":" << particles
            << ",\"interfaces\":" << interfaces << ",\"crossings\":" << source.crossings
            << ",\"S\":" << source.exposure << ",\"direct_exits\":" << source.direct_exits
            << ",\"source_candidates\":" << source.counts.candidates
            << ",\"preparation_attempts\":" << source.preparation_attempts
            << ",\"preparation_failed\":" << source.preparation_failed
            << ",\"burn_min\":" << source.burn_min << ",\"burn_sum\":" << source.burn_sum
            << ",\"source_paths\":[";
        for (int path=0; path<paths; ++path) {
            if (path) out << ',';
            out << "{\"path\":" << path << ",\"S\":" << source.path_exposure[path]
                << ",\"K\":" << source.path_crossings[path] << ",\"exit\":"
                << source.path_exits[path] << '}';
        }
        out << "],\"estimates\":[";
        bool collapse = false;
        for (int coordinate_id=1; coordinate_id<=2; ++coordinate_id) {
            if (coordinate_id>1) out << ',';
            const auto estimate = split(source.roots,model,direction,coordinate_id,
                                        particles,interfaces,source_seed+10000*coordinate_id,
                                        easy ? .15 : -1);
            save_estimate(out,estimate);
            collapse = collapse || estimate.collapsed;
            if (collapse) break;
        }
        out << ']';
        if (easy) {
            // Direct conditional counting from the identical empirical root law.
            Random chooser{source_seed+30000};
            out << ",\"easy_direct\":[";
            for (int coordinate_id=1; coordinate_id<=2; ++coordinate_id) {
                int successes = 0;
                Counts counts;
                for (int trial=0; trial<particles*4; ++trial) {
                    auto state = source.roots[static_cast<size_t>(chooser.uniform()*source.roots.size())];
                    state.rng.state = static_cast<uint64_t>(chooser.uniform()*0x1p52);
                    state.next = state.t+state.rng.wait(model.bound);
                    while (state.core!=direction && state.core!=1-direction &&
                           state.coordinate(model,direction,coordinate_id)<.15)
                        state.advance(model,counts,true);
                    if (state.core!=direction) ++successes;
                }
                if (coordinate_id>1) out << ',';
                out << "{\"successes\":" << successes << ",\"trials\":" << particles*4
                    << ",\"candidates\":" << counts.candidates << '}';
            }
            out << ']';
        }
        out << "}\n";
        out.flush();
        if (collapse) return;
    }
}

template<bool equal>
void check_copy(std::ostream& out, const std::string& snapshot_path) {
    uint64_t candidates = 0;
    uint64_t grids = 0;
    for (int id : {0,1}) for (int m : {10,40}) {
        const Model model(id);
        auto original = lattice_state<equal>(model,m,0,1520261209+100*id+m);
        Counts counts;
        const double burn_end = original.t+3*m;
        while (original.t<burn_end) original.advance(model,counts,true);
        const std::string initial = original.archive();
        auto copy = original;
        auto restored = State<equal>::restore(original.archive(),model);
        std::ofstream archive(snapshot_path+(equal ? "_equal" : "_recip")+"_"+std::to_string(id)
                              +"_"+std::to_string(m)+".state");
        archive << original.archive();
        for (int i=0; i<1000; ++i) {
            original.candidate(model,counts);
            copy.candidate(model,counts);
            restored.candidate(model,counts);
            if (original.archive()!=copy.archive() || original.archive()!=restored.archive())
                throw std::runtime_error("candidate copy mismatch");
            ++candidates;
        }
        // Start again at an ordinary grid state, covering the field record and label.
        original = State<equal>::restore(initial,model);
        copy = original;
        restored = State<equal>::restore(original.archive(),model);
        for (int i=0; i<200; ++i) {
            original.advance(model,counts,true);
            copy.advance(model,counts,true);
            restored.advance(model,counts,true);
            if (original.archive()!=copy.archive() || original.archive()!=restored.archive())
                throw std::runtime_error("grid copy mismatch");
            ++grids;
        }
    }
    out << "{\"kernel\":\"" << (equal ? "equal" : "recip")
        << "\",\"candidate_comparisons\":" << candidates
        << ",\"grid_comparisons\":" << grids << ",\"mismatches\":0}\n";
}

int main(int argc, char** argv) {
    const auto started = Clock::now();
    const auto cpu = std::clock();
    if (argc<3) throw std::invalid_argument("mode output arguments");
    std::ifstream existing(argv[2]);
    if (existing.good()) throw std::runtime_error("refusing to overwrite output");
    std::ofstream out(argv[2]);
    if (!out) throw std::runtime_error("output open failed");
    out << std::setprecision(17);
    const std::string mode = argv[1];
    if (mode=="check") {
        check_copy<false>(out,argv[2]);
        check_copy<true>(out,argv[2]);
    } else {
        if (argc!=13) throw std::invalid_argument(
            "kernel output model M direction repeats paths span particles interfaces seed easy");
        const int id=std::stoi(argv[3]), m=std::stoi(argv[4]), direction=std::stoi(argv[5]);
        const int repeats=std::stoi(argv[6]), paths=std::stoi(argv[7]);
        const double span=std::stod(argv[8]);
        const int particles=std::stoi(argv[9]), interfaces=std::stoi(argv[10]);
        const uint64_t seed=std::stoull(argv[11]);
        const bool easy=std::stoi(argv[12]);
        if (mode=="recip")
            run_cell<false>(out,id,m,direction,repeats,paths,span,particles,interfaces,seed,easy);
        else if (mode=="equal")
            run_cell<true>(out,id,m,direction,repeats,paths,span,particles,interfaces,seed,easy);
        else throw std::invalid_argument("kernel");
    }
    out.flush();
    if (!out) throw std::runtime_error("write failed");
    std::cout << std::setprecision(17) << "{\"wall\":"
              << std::chrono::duration<double>(Clock::now()-started).count()
              << ",\"cpu\":" << static_cast<double>(std::clock()-cpu)/CLOCKS_PER_SEC << "}\n";
}
