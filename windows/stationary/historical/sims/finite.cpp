#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model_data.hpp"

constexpr double grid_step = 0.5;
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

struct Event { double time, sign; };

template<class Work>
void in_parallel(int count, const Work& work) {
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (int i=0; i<std::min(workers,count); ++i) {
        pool.emplace_back([&] {
            for (int job=next++; job<count; job=next++) work(job);
        });
    }
    for (auto& thread : pool) thread.join();
}

struct Rate { double forward, total; };

double side_curve(double x, int side) {
    using namespace model_data;
    if (x>=1) {
        const double r=1-1/(1+tail_rate[side]*(x-1));
        return 1+tail_slope[side]/tail_rate[side]*(r+(tail_bend[side]-1)/2*r*r);
    }
    constexpr int n = sizeof(low)/sizeof(double)-1;
    const double* p = side ? high : low;
    const bool reverse = x>0.5;
    if (reverse) x=1-x;
    double factor=1;
    for (int i=0;i<n;++i) factor *= 1-x;
    const double odds=x/(1-x);
    double sum=factor*p[reverse ? n : 0];
    for (int i=1;i<=n;++i) {
        factor *= odds*(n-i+1)/i;
        sum += factor*p[reverse ? n-i : i];
    }
    return sum;
}

struct Model {
    int id;
    double low, middle, high, bound;
    explicit Model(int id_) : id(id_) {
        using namespace model_data;
        const double curve[] = {-1,0,1,a};
        const double* p = id==0 ? base : id==1 ? symmetric : curve;
        low=p[0]; middle=p[1]; high=p[2]; bound=p[3];
    }
    Rate rate(double phi) const {
        if (id<=1) {
            const double e = std::exp(std::tanh(phi));
            const double plus = (id==0 ? 1.2 : 1.)*e;
            return {plus,plus+1/e};
        }
        const double force = std::copysign(side_curve(std::abs(phi), (phi>=0) != (id==3)), phi);
        return {(bound+force)/2,bound};
    }
};

int mark(Rate rate, double draw) {
    return draw < rate.forward ? 1 : draw < rate.total ? -1 : 0;
}

double normalizer(double t, double m, double log_m) {
    return t>=m ? log_m : std::log1p(std::max(t,1.));
}

double direct(const std::vector<Event>& events, double t, double m) {
    double sum=0;
    for (const Event& e : events) if (e.time>t-m && e.time<=t) sum+=e.sign/(1+(t-e.time));
    return sum;
}

struct ExactWindow {
    std::vector<double> times, signs;
    size_t first=0;
    double m, log_m;
    explicit ExactWindow(double length) : m(length),log_m(std::log1p(m)) {
        times.reserve(16*m+64); signs.reserve(16*m+64);
    }
    double value(double t) {
        while (first<times.size() && times[first]<=t-m) ++first;
        double sum=0;
        #pragma clang loop vectorize(enable) interleave(enable)
        for (size_t i=first;i<times.size();++i) sum+=signs[i]/(1+(t-times[i]));
        return sum/normalizer(t,m,log_m);
    }
    void push(double t, int jump) {
        if (first>=1024 && 2*first>=times.size()) {
            times.erase(times.begin(), times.begin()+first);
            signs.erase(signs.begin(), signs.begin()+first);
            first=0;
        }
        times.push_back(t); signs.push_back(jump);
    }
};

struct Label {
    int phase=-1, transitions[2]={}, starts[2]={}, half_counts[2][2]={};
    double last_switch=-1, dwell[2]={}, exposure[2][2]={}, risk[2]={};
    int first_phase=-1;
    double first_core=-1, first_duration=-1;

    void change(int next, double t, double middle) {
        if (next<0 || next==phase) return;
        if (phase<0) { first_phase=next; first_core=t; }
        if (phase>=0) {
            ++transitions[phase];
            ++half_counts[t>=middle][phase];
            if (last_switch>=0) dwell[phase]+=t-last_switch;
            else first_duration=t-first_core;
            ++starts[next];
            last_switch=t;
        }
        phase=next;
    }
    void finish(double end) {
        if (first_core>=0 && first_duration<0) first_duration=end-first_core;
        for (int k=0;k<2;++k) risk[k]=dwell[k];
        if (last_switch>=0) risk[phase]+=end-last_switch;
    }
};

struct Occupancy {
    uint64_t seed, proposals=0, accepted=0;
    double burn, span, instant[2]={};
    int halves[2]={};
    std::array<Label,9> labels{};
};

Occupancy simulate(int id, int m, double burn, double span, uint64_t seed, bool reflect_draw) {
    const Model model(id);
    const double scale=std::min(model.middle-model.low,model.high-model.middle);
    Random rng{seed};
    ExactWindow window(m);
    Occupancy out{seed,0,0,burn,span};
    std::array<double,24> history{};
    const int widths[]={4,12,24};
    const double radius[]={0.15*scale,0.25*scale,0.40*scale};
    double sums[3]={};
    uint64_t grid=0;
    double next=rng.wait(model.bound);
    const double end=burn+span, middle=burn+span/2;
    for (double t=burn-12; t<end; t+=grid_step) {
        while (next<=t) {
            const Rate rate=model.rate(window.value(next));
            const double draw=rng.uniform()*model.bound;
            const int jump=mark(rate,reflect_draw && draw<rate.total ? rate.total-draw : draw);
            ++out.proposals;
            if (jump) { window.push(next,jump); ++out.accepted; }
            next+=rng.wait(model.bound);
        }
        const double phi=window.value(t);
        const int half=t>=middle;
        for (int w=0;w<3;++w) {
            sums[w]+=phi;
            if (grid>=static_cast<unsigned>(widths[w])) sums[w]-=history[(grid-widths[w])%history.size()];
            if (t<burn) continue;
            const double average=sums[w]/widths[w];
            for (int r=0;r<3;++r) {
                Label& label=out.labels[w*3+r];
                const int core=std::abs(average-model.low)<=radius[r] ? 0 :
                               std::abs(average-model.high)<=radius[r] ? 1 : -1;
                label.change(core,t,middle);
                if (label.phase>=0) label.exposure[half][label.phase]+=grid_step;
            }
        }
        if (t>=burn) { out.instant[half]+=phi>model.middle; ++out.halves[half]; }
        history[grid%history.size()]=phi;
        ++grid;
    }
    for (Label& label : out.labels) label.finish(end);
    return out;
}

void print_occupancy(std::ostream& file, const Occupancy& run) {
    file << "{\"seed\":" << run.seed << ",\"burn\":" << run.burn << ",\"span\":" << run.span
         << ",\"proposals\":" << run.proposals << ",\"accepted\":" << run.accepted
         << ",\"instant_counts\":[" << run.instant[0] << ',' << run.instant[1] << ']'
         << ",\"instant_samples\":[" << run.halves[0] << ',' << run.halves[1] << "],\"labels\":[";
    int index=0;
    for (const Label& label : run.labels) {
        if (index++) file << ',';
        file << "{\"switches\":[" << label.transitions[0] << ',' << label.transitions[1] << ']'
             << ",\"starts\":[" << label.starts[0] << ',' << label.starts[1] << ']'
             << ",\"first_phase\":" << label.first_phase << ",\"first_duration\":" << label.first_duration
             << ",\"incident_observed_time\":[" << label.risk[0] << ',' << label.risk[1] << ']'
             << ",\"half_switches\":[[" << label.half_counts[0][0] << ',' << label.half_counts[0][1]
             << "],[" << label.half_counts[1][0] << ',' << label.half_counts[1][1] << "]]"
             << ",\"half_exposure\":[[" << label.exposure[0][0] << ',' << label.exposure[0][1]
             << "],[" << label.exposure[1][0] << ',' << label.exposure[1][1] << "]]}";
    }
    file << "]}\n";
}

void tape(std::ostream& file) {
    const Model model(0);
    constexpr int m=500;
    for (uint64_t seed=802000000;seed<802000008;++seed) {
        Random rng{seed};
        ExactWindow window(m);
        for (double t=rng.wait(model.bound);t<m;t+=rng.wait(model.bound)) {
            const double pre=window.value(t), draw=rng.uniform()*model.bound;
            const int jump=mark(model.rate(pre),draw);
            if (jump) window.push(t,jump);
            file << seed << '\t' << t << '\t' << draw << '\t' << pre << '\t' << jump
                 << '\t' << window.value(t) << '\n';
        }
    }
}

void u0(std::ostream& file, int reps, double span) {
    for (int m : {5,10,20,40,80,150,300}) {
        ExactWindow single(m);
        single.push(1,1);
        if (single.value(std::nextafter(1.+m,0.))==0 || single.value(1.+m)!=0) std::abort();
        double difference=0;
        uint64_t compared=0;
        for (int id : {0,1}) for (int rep=0;rep<reps;++rep) {
            const Model model(id);
            const uint64_t seed=800000000+10000*m+100*id+rep;
            Random rng{seed};
            ExactWindow window(m);
            std::vector<Event> full;
            for (double t=rng.wait(model.bound);t<4*m+50;t+=rng.wait(model.bound)) {
                const double actual=window.value(t);
                const double expected=direct(full,t,m)/normalizer(t,m,window.log_m);
                difference=std::max(difference,std::abs(actual-expected));
                const double draw=rng.uniform()*model.bound;
                if (mark(model.rate(actual),draw)!=mark(model.rate(expected),draw)) std::abort();
                const int jump=mark(model.rate(expected),draw);
                ++compared;
                if (jump) {
                    window.push(t,jump); full.push_back({t,static_cast<double>(jump)});
                    difference=std::max(difference,std::abs(window.value(t)-direct(full,t,m)/normalizer(t,m,window.log_m)));
                }
            }
        }
        const auto before=Clock::now();
        const double cpu=static_cast<double>(std::clock())/CLOCKS_PER_SEC;
        std::vector<Occupancy> runs(reps);
        in_parallel(reps,[&](int i) { runs[i]=simulate(i%2,m,3*m+20,span,801000000+10000*m+i,false); });
        uint64_t proposals=0;
        for (const auto& run : runs) proposals+=run.proposals;
        file << "{\"M\":" << m << ",\"compared\":" << compared << ",\"max_error\":" << difference
             << ",\"reps\":" << reps << ",\"simulated\":" << reps*(span+3*m+20)
             << ",\"proposals\":" << proposals << ",\"wall\":"
             << std::chrono::duration<double>(Clock::now()-before).count() << ",\"cpu\":"
             << static_cast<double>(std::clock())/CLOCKS_PER_SEC-cpu << "}\n";
        file.flush();
    }
}

int main(int argc, char** argv) {
    if (argc<3) throw std::invalid_argument("mode output ...");
    const std::string mode=argv[1];
    std::ofstream file(argv[2],std::ios::app);
    file << std::setprecision(17);
    const auto begin=Clock::now();
    const double cpu=static_cast<double>(std::clock())/CLOCKS_PER_SEC;
    uint64_t candidates=0;
    if (mode=="u0") u0(file,std::stoi(argv[3]),std::stod(argv[4]));
    if (mode=="tape") tape(file);
    if (mode=="dwell") {
        if (argc!=10) throw std::invalid_argument("dwell output id M burn span reps first_seed reflect");
        const int id=std::stoi(argv[3]), m=std::stoi(argv[4]), reps=std::stoi(argv[7]);
        const double burn=std::stod(argv[5]), span=std::stod(argv[6]);
        const uint64_t seed=std::stoull(argv[8]);
        const bool reflect=std::stoi(argv[9]);
        if (burn<3*m || burn<12 || span<=0 || std::fmod(burn,.5)!=0 || std::fmod(span,1.)!=0) std::abort();
        std::vector<Occupancy> runs(reps);
        in_parallel(reps,[&](int i) { runs[i]=simulate(id,m,burn,span,seed+i,reflect); });
        for (const auto& run : runs) { print_occupancy(file,run); candidates+=run.proposals; }
    }
    file.flush();
    std::cout << std::setprecision(12) << "{\"wall\":" << std::chrono::duration<double>(Clock::now()-begin).count()
              << ",\"cpu\":" << static_cast<double>(std::clock())/CLOCKS_PER_SEC-cpu
              << ",\"candidates\":" << candidates << "}\n";
    return 0;
}
