"""Cutpoint and core readouts with parent-cluster uncertainty."""
from collections import defaultdict
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from full_common import ROOT, read_csv, write_csv, write_json
from common import share, utc
from analyze_pilot import archived_fit, interval, threshold

BOOT = 1000
SEED = 202612300000


def logistic_coeff(predictors, outcomes, weights):
    """Fit the two-covariate logit using a per-branch objective and exact Hessian."""
    total = weights.sum()
    if not 0 < weights@outcomes < total:
        return [np.nan,np.nan]
    design = np.column_stack((np.ones(len(outcomes)),predictors))
    weights = weights/total

    def loss(beta):
        eta = design@beta
        return weights@(np.logaddexp(0.,eta)-outcomes*eta)

    def gradient(beta):
        return design.T@(weights*(expit(design@beta)-outcomes))

    def hessian(beta):
        p = expit(design@beta)
        return design.T@((weights*p*(1-p))[:,None]*design)

    fit = minimize(loss,np.zeros(3),jac=gradient,hess=hessian,method='trust-exact',
                   options={'gtol':1e-9})
    beta = fit.x
    if np.linalg.norm(gradient(beta),ord=np.inf)>1e-8 or np.linalg.cond(hessian(beta))>1e9 \
            or np.max(np.abs(beta))>50:
        return [np.nan,np.nan]
    return beta[1:].tolist()


def arm_table(cell, by_arm, endpoints, wilson):
    rows = []
    for arm_id, trial in sorted(by_arm.items(), key=lambda item:(item[1][0]['target'],
                                                               int(item[1][0]['ell']))):
        example = trial[0]
        for endpoint in endpoints:
            y = [int(row[endpoint]) for row in trial if row[endpoint]!='']
            if y:
                hits, n = sum(y), len(y)
                lo,hi = wilson(hits,n)
                rows.append(dict(cell=cell,n0=int(example['n0']),target=example['target'],arm_id=arm_id,
                    ell=int(example['ell']),w=float(example['w']),u=float(example['u']),
                    role=example['role'],outcome=endpoint,hits=hits,n=n,success_fraction=hits/n,
                    ci_low=lo,ci_high=hi))
    return rows


def thresholds(cell, arm_paths, endpoints, logistic, rng):
    groups = defaultdict(list)
    for key,rows in arm_paths.items():
        if rows[0]['role'] in ('far_low','far_high'):
            continue
        groups[rows[0]['target']].append(key)
    result = []
    for target,keys in groups.items():
        by_arm = [{r['parent_seed']:r for r in arm_paths[key]}
                  for key in sorted(keys,key=lambda key:int(arm_paths[key][0]['ell']))]
        example = next(iter(by_arm[0].values()))
        grid = np.array([int(next(iter(rows.values()))['ell']) for rows in by_arm])
        x = np.log(grid)
        n0, wc, yvalue = int(example['n0']), float(example['wc']), float(example['y'])
        for outcome in endpoints:
            parents = sorted(set.intersection(*(set(r['parent_seed'] for r in rows.values()
                                                    if r[outcome]!='') for rows in by_arm)))
            if not parents:
                continue
            n = len(parents)
            data = np.array([[int(rows[p][outcome]) for rows in by_arm] for p in parents])
            counts = data.sum(axis=0)
            point = threshold(grid,x,counts,n,n0,logistic)
            if np.isfinite(point).all():
                weights = rng.multinomial(n,np.full(n,1/n),size=BOOT)
                values = np.array([threshold(grid,x,b,n,n0,logistic) for b in weights@data])
                elo,ehi,valid = interval(values[:,0])
                wlo,whi,_ = interval(values[:,1])
                ell50,w50,delta = point[0],point[1],point[1]-wc
            else:
                elo=ehi=wlo=whi=ell50=w50=delta=None
                valid=0
            bracket = next(((grid[i],grid[i+1]) for i in range(len(counts)-1)
                            if counts[i]<=n/2<=counts[i+1]),None)
            left,right = (tuple(share(n0,int(ell)) for ell in bracket)
                          if bracket else (None,None))
            result.append(dict(cell=cell,member=example['member'],direction=example['direction'],
                n0=n0,target=target,outcome=outcome,y=yvalue,w_c=wc,n_parent=n,n_arms=len(grid),
                mixed_arms=int(np.count_nonzero((0<counts)&(counts<n))),ell50=ell50,
                ell_ci_low=elo,ell_ci_high=ehi,w50=w50,w_ci_low=wlo,w_ci_high=whi,
                w50_minus_wc=delta,bootstrap_valid=valid,grid_w_below_half=left,grid_w_above_half=right))
    return result


def b3_comparison(cell, rows, rng):
    rows = [r for r in rows if r['success_mc10']!='']
    if not rows:
        return [],[]
    parent_keys = {seed:i for i,seed in enumerate(sorted({r['parent_seed'] for r in rows}))}
    parents = np.array([parent_keys[r['parent_seed']] for r in rows])
    predictors = np.array([[float(r['phi_release']),float(r['w'])] for r in rows])
    design = (predictors-predictors.mean(axis=0))/.01
    y = np.array([int(r['success_mc10']) for r in rows])
    n = len(parent_keys)
    samples = rng.multinomial(n,np.full(n,1/n),size=BOOT)
    point = logistic_coeff(design,y,np.ones(len(y)))
    draws = np.array([logistic_coeff(design,y,m[parents]) for m in samples])
    reg = []
    for i,predictor in enumerate(('actual_release_field','pulse_share')):
        lo,hi,valid = interval(draws[:,i])
        reg.append(dict(cell=cell,outcome='success_mc10',predictor=predictor,
                        log_odds_per_0p01=point[i] if np.isfinite(point[i]) else None,
                        ci_low=lo,ci_high=hi,bootstrap_valid=valid,n_parent=n,n_branches=len(rows)))
    bins = []
    by_field = np.argsort(predictors[:,0],kind='stable')
    for bin_id, group in enumerate(np.array_split(by_field,5),1):
        halves = np.array_split(group[np.argsort(predictors[group,1],kind='stable')],2)
        observed, draws = [], []
        for half in halves:
            case_weights = samples[:,parents[half]]
            totals = case_weights.sum(axis=1)
            draws.append(np.divide(case_weights@y[half],totals,out=np.full(BOOT,np.nan),where=totals>0))
            observed.append(y[half].mean())
        dlo,dhi,valid = interval(draws[1]-draws[0])
        for i,half in enumerate(halves):
            lo,hi,_ = interval(draws[i])
            bins.append(dict(cell=cell,outcome='success_mc10',bin=bin_id,half=('low','high')[i],
                phi_min=predictors[group,0].min(),phi_max=predictors[group,0].max(),
                w_min=predictors[half,1].min(),w_max=predictors[half,1].max(),success=int(y[half].sum()),
                total=len(half),fraction=observed[i],ci_low=lo,ci_high=hi,
                high_minus_low=observed[1]-observed[0],difference_ci_low=dlo,difference_ci_high=dhi,
                difference_bootstrap_valid=valid))
    return bins,reg


def main():
    logistic,wilson = archived_fit()
    rng = np.random.default_rng(SEED)
    parent_attempts = read_csv(ROOT/'B_parents.csv')
    branches = read_csv(ROOT/'B_paths.csv')
    truth = {}
    for row in branches:
        seed = row['seed']
        if row['status']=='complete':
            if seed in truth:
                keys = ['phi_release','phi10','phi100','phi_fixed','votes']
                assert all(truth[seed][key]==row[key] for key in keys)
            truth[seed] = row
    parent0 = {(p['cell'],p['seed']):p for p in parent_attempts if p['round']=='0'}
    grouped = defaultdict(lambda:defaultdict(list))
    for row in truth.values():
        grouped[row['cell']][int(row['arm_id'])].append(row)
    proportion, fits, bins, regs, screens = [], [], [], [], []
    completed = {r['cell'] for r in read_csv(ROOT/'B_completed.csv')}
    for cell,arm_paths in grouped.items():
        parents = [r for (key,_),r in parent0.items() if key==cell]
        passed = sum(r['status'] in ('kept','branch_cutoff') for r in parents)
        screened = sum(r['status']!='wall_cutoff' for r in parents)
        lo,hi = wilson(passed,screened)
        screens.append(dict(cell=cell,planned=180,attempted=len(parents),screened=screened,
            kept=passed,retention=passed/screened if screened else None,ci_low=lo,ci_high=hi,
            status='completed' if cell in completed else 'incomplete'))
        matched = cell.startswith('matched')
        endpoints = ['success_mc10','success_core10']
        if matched:
            endpoints.extend(['success_mc100','success_core_fixed'])
        proportion.extend(arm_table(cell,arm_paths,endpoints,wilson))
        fits.extend(thresholds(cell,arm_paths,endpoints,logistic,rng))
        if matched:
            b,r = b3_comparison(cell,[p for group in arm_paths.values() for p in group],rng)
            bins.extend(b)
            regs.extend(r)
    write_csv(ROOT/'B_screening.csv',screens)
    write_csv(ROOT/'B_arm_proportions.csv',proportion)
    write_csv(ROOT/'B1_thresholds.csv',[r for r in fits if r['cell'].startswith('age_')])
    write_csv(ROOT/'B2_thresholds.csv',[r for r in fits if not
                                       r['cell'].startswith(('age_','matched_'))])
    write_csv(ROOT/'B3_thresholds.csv',[r for r in fits if r['cell'].startswith('matched_')])
    write_csv(ROOT/'B3_bins.csv',bins)
    write_csv(ROOT/'B3_regression.csv',regs)
    timing = read_csv(ROOT/'B_timing.csv')
    timing_by_cell = []
    for cell in grouped:
        parts = [row for row in timing if row['cell']==cell]
        wall = sum(float(r['wall_s']) for r in parts)
        cpu = sum(float(r['process_cpu_s']) for r in parts)
        votes = sum(int(r['votes']) for r in parts)
        timing_by_cell.append(dict(cell=cell,wall_s=wall,cpu_s=cpu,cpu_cores=cpu/wall,
                                   votes=votes,votes_per_wall_s=votes/wall))
    write_csv(ROOT/'B_cell_performance.csv',timing_by_cell)
    wall = sum(row['wall_s'] for row in timing_by_cell)
    cpu = sum(row['cpu_s'] for row in timing_by_cell)
    votes = sum(row['votes'] for row in timing_by_cell)
    start = json.loads((ROOT/'B_clock.json').read_text())
    parent_cuts = [p for p in parent_attempts if p['status'] in ('wall_cutoff','branch_cutoff')]
    readout_difference = []
    for cell, arm_paths in grouped.items():
        if not cell.startswith('matched'):
            continue
        rows = [r for arm in arm_paths.values() for r in arm]
        count = sum(r['success_mc10']!=r['success_mc100'] for r in rows)
        # The two observations are paired within branch and clustered by parent.
        parent_totals = defaultdict(lambda: [0,0])
        for row in rows:
            parent_totals[row['parent_seed']][0] += row['success_mc10']!=row['success_mc100']
            parent_totals[row['parent_seed']][1] += 1
        counts = np.array(list(parent_totals.values()))
        draws = rng.integers(0,len(counts),size=(BOOT,len(counts)))
        numerator,denominator = counts[draws].sum(axis=1).T
        lo,hi,valid = interval(numerator/denominator)
        readout_difference.append(dict(cell=cell,disagree=count,branches=len(rows),
            parents=len(counts),fraction=count/len(rows),ci_low=lo,ci_high=hi,bootstrap_valid=valid))
    write_csv(ROOT/'B3_readout_agreement.csv',readout_difference)
    write_json(ROOT/'B_performance.json',dict(start_utc=start['start_utc'],
        last_sim_utc=timing[-1]['end_utc'],analysis_utc=utc(),
        elapsed_to_last_sim_s=float(timing[-1]['end_tick'])-start['start_monotonic'],
        active_batch_wall_s=wall,active_batch_cpu_s=cpu,cpu_cores=cpu/wall,computed_votes=votes,
        votes_per_active_s=votes/wall,parent_screen_attempts=len(parent0),
        parent_wall_cutoff_rows=sum(r['status']=='wall_cutoff' for r in parent_cuts),
        parent_branch_cutoff_rows=sum(r['status']=='branch_cutoff' for r in parent_cuts),
        distinct_complete_branches=len(truth),branch_wall_cutoff_rows=sum(
        r['status']=='wall_cutoff' for r in branches),branch_not_started_rows=sum(
        r['status']=='not_started' for r in branches),complete_cells=len(completed)))


if __name__ == '__main__':
    main()
