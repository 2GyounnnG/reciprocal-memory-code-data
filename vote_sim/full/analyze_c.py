"""Finite-window times, censoring and matched-clock comparisons."""
from collections import defaultdict
import json
import math

import numpy as np

from full_common import DESIGN_DATA, ROOT, read_csv, write_csv, write_json
from full_c import NAMES, cell_geometry
from analyze_pilot import archived_fit

BOOT = 1000
SEED = 202612300000


def sampled_interval(numerators, denominators, idx):
    if not np.any(denominators):
        return [None,None]
    numerator = numerators[idx].sum(axis=1)
    denominator = denominators[idx].sum(axis=1)
    return np.quantile(numerator[denominator>0]/denominator[denominator>0],[.025,.975]).tolist()


def burst_costs(model,kernel,r):
    geom = cell_geometry(model,r,kernel=='reciprocal')
    p = DESIGN_DATA[model]['parameters']
    weight = geom['weights']
    word = geom['prep'][-r:]
    table = geom['field']
    if table is not None:
        digits = (1<<np.arange(r-1,-1,-1))
        index = int(word@digits)
        mask = (1<<r)-1
        fields = [float(table[index])]
        for _ in range(r):
            index = ((index<<1)|1)&mask
            fields.append(float(table[index]))
        fields = np.array(fields)
    elif kernel=='equal':
        fields = (r-np.r_[np.cumsum((1-word)[::-1])[::-1],0])/r
    else:
        fields = np.convolve(np.r_[word,np.ones(r)],weight,mode='valid')
    allowed = p['p_herder']
    q = (1-allowed)*p['q_independent']+allowed*.5*(1+np.tanh(p['lambda']*(fields-.5)))
    costs = np.r_[0,np.cumsum(-np.log(q[:-1]))]
    return {name:(int(i),float(costs[i])) for name,b in zip(NAMES,geom['levels'])
            for i in [np.flatnonzero(fields>=b)[0]]}


def main():
    rng = np.random.default_rng(SEED)
    _,wilson = archived_fit()
    cells = defaultdict(list)
    for row in read_csv(ROOT/'C_paths.csv'):
        cells[row['model'],row['kernel'],int(row['r'])].append(row)
    a4 = {('symmetric',r['kernel'],int(r['r']),r['observable']):float(r['mean'])
          for r in read_csv(ROOT.parent/'A4_exact_chain.csv') if int(r['r'])<=16}
    a4.update({(r['model'],r['kernel'],int(r['r']),r['observable']):float(r['mean'])
               for r in read_csv(ROOT/'C_asymmetric_exact.csv')})
    times, summaries = [], []
    for (model,kernel,r),paths in cells.items():
        n = len(paths)
        idx = rng.integers(0,n,size=(BOOT,n))
        done = np.array([p['status']=='switched' for p in paths])
        cutoff = n-int(done.sum())
        cutoff_lo, cutoff_hi = wilson(cutoff,n)
        cohort = dict(model=model,kernel=kernel,r=r,paths=n,step_cutoff=sum(
            p['status']=='step_cutoff' for p in paths),wall_cutoff=sum(
            p['status']=='wall_cutoff' for p in paths),cutoff_fraction=cutoff/n,
            cutoff_ci_low=cutoff_lo,cutoff_ci_high=cutoff_hi,usable=int(cutoff<=.05*n))
        burst = burst_costs(model,kernel,r)
        for obs in ('switch',*NAMES):
            observed = np.array([bool(p[f'tau_{obs}']) for p in paths])
            value = np.array([float(p[f'tau_{obs}']) if hit else 0.
                              for p,hit in zip(paths,observed)])
            q = np.quantile(value[observed],[.25,.5,.75]).tolist() if observed.any() else [None]*3
            lo,hi = sampled_interval(value,observed,idx)
            ell,cost = burst.get(obs,(None,None))
            row = dict(**cohort,observable=obs,observed=int(observed.sum()),
                       mean=value[observed].mean() if observed.any() else None,
                       mean_ci_low=lo,mean_ci_high=hi,p25=q[0],p50=q[1],p75=q[2],
                       exact_chain_mean=a4.get((model,kernel,r,obs)),burst_ell=ell,
                       minus_log_burst_probability=cost,
                       inverse_burst_probability=math.exp(cost) if cost is not None else None)
            times.append(row)
            if obs=='switch':
                summary = dict(**cohort,switched=int(done.sum()),switch_mean=row['mean'],
                               switch_p25=q[0],switch_p50=q[1],switch_p75=q[2])
        failures = np.array([int(p['failures']) for p in paths])*done
        flo,fhi = sampled_interval(failures,done,idx)
        num = np.array([int(p['within_r_yes']) for p in paths])
        den = np.array([int(p['within_r_known']) for p in paths])
        plo,phi = sampled_interval(num,den,idx)
        summary.update(mean_failures=failures.sum()/done.sum() if done.any() else None,
                       failure_sum=int(failures.sum()),failure_n=int(done.sum()),failure_ci_low=flo,
                       failure_ci_high=fhi,within_r_yes=int(num.sum()),within_r_n=int(den.sum()),
                       within_r_fraction=num.sum()/den.sum() if den.any() else None,
                       within_r_ci_low=plo,within_r_ci_high=phi)
        summaries.append(summary)
    pairs = []
    equal = [q for q in summaries if q['kernel']=='equal' and q['usable'] and q['switch_mean']]
    recip = [q for q in summaries if q['kernel']=='reciprocal' and q['usable'] and q['switch_mean']]
    for a in equal:
        for b in recip:
            if a['model']!=b['model']:
                continue
            ratio = max(a['switch_mean']/b['switch_mean'],b['switch_mean']/a['switch_mean'])
            if ratio<=2:
                pair = dict(model=a['model'],larger_over_smaller_switch_mean=ratio)
                for name,c in [('equal',a),('reciprocal',b)]:
                    pair.update({f'{field}_{name}':c[field] for field in (
                        'r','switch_mean','mean_failures','failure_ci_low','failure_ci_high','failure_n')})
                pairs.append(pair)
    pairs.sort(key=lambda p:(p['model'],p['larger_over_smaller_switch_mean']))
    write_csv(ROOT/'C_times.csv',times)
    write_csv(ROOT/'C_failures.csv',summaries)
    write_csv(ROOT/'C_paired.csv',pairs)
    run = json.loads((ROOT/'C_run.json').read_text())
    total = sum(int(p['steps']) for paths in cells.values() for p in paths)
    cal = read_csv(ROOT/'C_calibration_paths.csv')
    total += sum(int(p['steps']) for p in cal)
    run.update(votes=total,votes_per_wall_s=total/run['wall_s'],
               cpu_cores=run['process_cpu_s']/run['wall_s'],
               production_paths=sum(len(p) for p in cells.values()),calibration_paths=len(cal),
               switch_cutoff_count=sum(int(q['step_cutoff'])+int(q['wall_cutoff']) for q in summaries),
               unusable_cells=sum(not q['usable'] for q in summaries))
    write_json(ROOT/'C_performance.json',run)


if __name__=='__main__':
    main()
