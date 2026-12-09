"""Aggregate independent unbiased paths and paired nucleation branches."""
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/"nucleation"/"drift"))
from curve_fit import logistic, proportion, stat

N_BOOT = 1000
SEED = 927204501
MODELS = json.loads((HERE.parent/'models.json').read_text())
GRID = (5,10,20,40,80,150,300)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(name, data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def div(a,b):
    out = np.full(np.broadcast(a,b).shape,np.nan)
    return np.divide(a,b,out=out,where=b!=0)


def summarize(draws):
    return stat(draws[0],draws[1:])


def weights_for(runs, rng):
    strata = defaultdict(list)
    for i, r in enumerate(runs):
        strata[r['span']].append(i)
    weights = np.ones((N_BOOT+1,len(runs)),dtype=int)
    for group in strata.values():
        weights[1:, group] = rng.multinomial(len(group), np.full(len(group),1/len(group)),size=N_BOOT)
    return weights


def occupancy(runs, rng):
    w = weights_for(runs,rng)
    instant_n = np.array([r['instant_samples'] for r in runs])
    instant = w @ np.array([r['instant_counts'] for r in runs])
    instant_n = w @ instant_n
    assert len({r['seed'] for r in runs}) == len(runs)
    instantaneous = summarize(div(instant.sum(axis=1),instant_n.sum(axis=1)))
    variants, arrays = [], []
    for i in range(9):
        labels = [r['labels'][i] for r in runs]
        switches = w @ np.array([r['switches'] for r in labels])
        starts = w @ np.array([r['starts'] for r in labels])
        risk = w @ np.array([r['incident_observed_time'] for r in labels])
        time = np.einsum('br,rhk->bhk',w,np.array([r['half_exposure'] for r in labels]),optimize=True)
        phase_time = time.sum(axis=1)
        tau = div(phase_time,switches)
        pi = div(phase_time[:,1],phase_time.sum(axis=1))
        half_pi = div(time[:,:,1],time.sum(axis=2))
        total_time = instant_n.sum(axis=1)*MODELS['labels']['grid_step']
        unclassified = 1-phase_time.sum(axis=1)/total_time
        raw_counts = np.array([r['half_switches'] for r in labels]).sum(axis=0)
        with np.errstate(invalid='ignore',divide='ignore'):
            ratio = np.log(tau[:,1]/tau[:,0])
        by_direction = []
        for k in (0,1):
            first = [r['first_duration'] for r in labels if r['first_phase']==k]
            start_count = int(starts[0,k])
            incident_exit = int(switches[0,k]-sum(r['first_phase']==k and r['switches'][k]>0 for r in labels))
            value = dict(switches=int(switches[0,k]), starts=start_count, incident_exits=incident_exit,
                         first_labels=len(first), half_switches=raw_counts[:,k].tolist(),
                         exposure=float(phase_time[0,k]))
            if switches[0,k]>=30:
                value.update(tau=summarize(tau[:,k]), status='measured')
                if incident_exit:
                    value['incident_time_per_exit_diagnostic'] = float(risk[0,k]/incident_exit)
            else:
                value.update(status='unmeasured',
                             incident_sample_lower_bound=float(risk[0,k]/start_count) if start_count else None,
                             observed_initial_residual_lower_bound=float(np.mean(first)) if first else None,
                             max_observed_initial_residual=float(max(first)) if first else None,
                             population_grid_lower_bound=MODELS['labels']['grid_step'])
            by_direction.append(value)
        variants.append(dict(radius=MODELS['labels']['radii_fraction'][i%3],
                             window=MODELS['labels']['windows'][i//3], directions=by_direction,
                             pi2=summarize(pi), half_pi2=[summarize(half_pi[:,j]) for j in (0,1)],
                             late_minus_early_pi2=summarize(half_pi[:,1]-half_pi[:,0]),
                             unclassified=summarize(unclassified),
                             log_tau_ratio=summarize(ratio) if np.min(switches[0])>=30 else None))
        arrays.append((pi,tau,ratio))
    result = dict(paths=len(runs), span_counts={v:sum(r['span']==v for r in runs) for v in sorted({r['span'] for r in runs})},
                  total_time=sum(r['span'] for r in runs), proposals=sum(r['proposals'] for r in runs),
                  phi_gt_ju=instantaneous, half_phi_gt_ju=[summarize(div(instant[:,i],instant_n[:,i])) for i in (0,1)],
                  labels=variants, seeds=sorted(r['seed'] for r in runs))
    return result,arrays


def mirror(original, other):
    left = {r['seed']:r for r in original}
    pairs = [(left[b['seed']],b) for b in other]
    count_errors, maximum_time_error, max_instant_error = 0,0.,0.
    for a,b in pairs:
        count_errors += (a['proposals'],a['accepted']) != (b['proposals'],b['accepted'])
        # Instantaneous strict tests can both be false at Phi==ju.
        for ca, cb, n in zip(a['instant_counts'],b['instant_counts'],a['instant_samples']):
            max_instant_error=max(max_instant_error,abs(ca+cb-n)/n)
        for x,y in zip(a['labels'],b['labels']):
            count_errors += x['switches'] != y['switches'][::-1]
            maximum_time_error=max(maximum_time_error,
                                   np.max(np.abs(np.array(x['half_exposure'])-np.array(y['half_exposure'])[:,::-1])))
    return dict(pairs=len(pairs), failures=count_errors, max_exposure_error=maximum_time_error,
                max_inst_not_complement=max_instant_error, seeds=sorted(b['seed'] for _,b in pairs))


def dwell(rng):
    output, comparisons = {}, {}
    for name,id_ in [('base',0),('symmetric',1),('curve',2)]:
        cells, draws = {}, {}
        for m in GRID:
            if id_==2:
                p = HERE/f'u2_formal_{m}.jsonl'
                if not p.exists(): continue
                records=rows(p)
            else:
                records=rows(HERE/f'u1_formal_{id_}_{m}.jsonl')
                for extra in sorted(HERE.glob(f'u1_add{id_}_{m}_*.jsonl')):
                    records.extend(rows(extra))
            cells[str(m)],draws[m]=occupancy(records,rng)
        output[name] = cells
        comparisons[name] = []
        for lo,hi in zip(draws,list(draws)[1:]):
            changes = []
            for i, (pa,ta,ra) in enumerate(draws[lo]):
                pb,tb,rb=draws[hi][i]
                labels_a, labels_b=cells[str(lo)]['labels'][i],cells[str(hi)]['labels'][i]
                tau_change = {}
                for j in (0,1):
                    if all(z['directions'][j]['status']=='measured' for z in (labels_a,labels_b)):
                        tau_change[str(j)]=summarize(np.log(tb[:,j]/ta[:,j]))
                changes.append(dict(pi_change=summarize(pb-pa), log_tau_change=tau_change,
                                    log_ratio_change=summarize(rb-ra) if all(z['log_tau_ratio'] is not None
                                                                              for z in (labels_a,labels_b)) else None))
            comparisons[name].append(dict(lo=lo,hi=hi,labels=changes))
    checks = {}
    files = list(HERE.glob('u2_mirror_*.jsonl'))
    if files:
        assert len(files)==1
        p=files[0]
        checks['curve']=mirror(rows(HERE/p.name.replace('mirror','formal')),rows(p))
    p=HERE/'u1_sym_replay_300.jsonl'
    if p.exists():
        checks['symmetric']=mirror(rows(HERE/'u1_formal_1_300.jsonl'),rows(p))
    save('dwell_results.json',dict(bootstrap_seed=SEED,bootstrap_n=N_BOOT,models=output,
                                   adjacent_comparisons=comparisons,reflection_checks=checks))


def pulse_curve(lengths,outcomes,weights):
    hits = weights @ outcomes
    totals = weights.sum(axis=1)
    x = np.log(lengths)
    fit = np.array([logistic(x,k,n) if n else (math.nan,math.nan) for k,n in zip(hits,totals)])
    fit[(fit[:,0]<x[0]) | (fit[:,0]>x[-1])] = np.nan
    return dict(ell50=summarize(np.exp(fit[:,0])), W=summarize(2*math.log(9)/fit[:,1]),
                brackets_half=bool(hits[0].min()<totals[0]/2<hits[0].max()),
                curve=[dict(ell=int(l),**proportion(int(k),int(totals[0]))) for l,k in zip(lengths,hits[0])]),fit[:,0]


def u3(rng):
    from analyze import old_paths
    historical_paths = old_paths()
    history = json.loads((HERE.parents[3]/"nucleation"/"comparison"/"results.json").read_text())['baseline']
    references, fitted, cells = {},{},{}
    for m in (10000,100000,1000000):
        current = rows(HERE/f'u3_formal_{m}.jsonl')
        kept = [r for r in current if r['arms']]
        out_fraction=np.array([r['outside']/r['monitor'] for r in current])
        lengths=[a['ell'] for a in kept[0]['arms']]
        assert all([a['ell'] for a in r['arms']]==lengths for r in kept)
        assert all(bool(r['arms'])==(r['outside']/r['monitor']<=.02) for r in current)
        sample=np.vstack([np.ones(len(current),dtype=int),
                          rng.multinomial(len(current),np.full(len(current),1/len(current)),size=N_BOOT)])
        sample=sample[:,[bool(r['arms']) for r in current]]
        base=MODELS['base']
        star=math.expm1(base['y'][0]*math.log1p(m))
        thresholds=base['mc'][0]
        outcomes=[np.array([[a[f'{key}_phi']>thresholds for a in r['arms']] for r in kept],dtype=int)
                  for key in ('mc10','mc100')]
        endpoints,fitted[m],references[m]={},{},{}
        old_all=sorted(historical_paths[m],key=lambda r:r['parent']['parent_seed'])
        old=[r for r in old_all if r['parent']['kept']]
        oldlengths=[a['ell'] for a in sorted(old[0]['arms'],key=lambda a:a['ell'])]
        oldweights=np.vstack([np.ones(len(old_all),dtype=int),
                              rng.multinomial(len(old_all),np.full(len(old_all),1/len(old_all)),size=N_BOOT)])
        oldweights=oldweights[:,[r['parent']['kept'] for r in old_all]]
        assert all([a['ell'] for a in sorted(r['arms'],key=lambda a:a['ell'])]==oldlengths for r in old)
        for i,key in enumerate(('mc10','mc100')):
            if i and np.array_equal(outcomes[0],outcomes[1]):
                endpoints[key],fitted[m][key]=dict(endpoints['mc10']),fitted[m]['mc10']
            else:
                endpoints[key],fitted[m][key]=pulse_curve(lengths,outcomes[i],sample)
            oldout=np.array([[a[key] for a in sorted(r['arms'],key=lambda a:a['ell'])] for r in old],dtype=int)
            if i and np.array_equal(oldout,old_earlier):
                references[m][key]=references[m]['mc10']
            else:
                _,references[m][key]=pulse_curve(oldlengths,oldout,oldweights)
            old_earlier=oldout
            endpoints[key]['ratio_to_star']=summarize(np.exp(fitted[m][key])/star)
            endpoints[key]['w50']=summarize(np.logaddexp(0,fitted[m][key])/math.log1p(m))
            old_endpoints=history[str(m)]['endpoints']
            old_key=old_endpoints[key].get('same_outcomes_as',key)
            endpoints[key]['historic']=old_endpoints[old_key]['ell50']
            endpoints[key]['historic_n']=len(old)
            endpoints[key]['historic_attempted']=len(old_all)
            endpoints[key]['ell50_difference']=summarize(np.exp(fitted[m][key])-np.exp(references[m][key]))
        cells[m]=dict(ell_star=star,retention=proportion(len(kept),len(current)),endpoints=endpoints,
                      outside_quantiles=np.quantile(out_fraction,[.5,.9,1]).tolist(),
                      disagreements=int(np.count_nonzero(outcomes[0]!=outcomes[1])),
                      arms=len(kept)*len(lengths), parent_seeds=[r['seed'] for r in current])
    comparisons=[]
    for lo,hi in zip(cells,list(cells)[1:]):
        for key in ('mc10','mc100'):
            local=(fitted[hi][key]-fitted[lo][key])/math.log(hi/lo)
            ref=(references[hi][key]-references[lo][key])/math.log(hi/lo)
            comparisons.append(dict(lo=lo,hi=hi,endpoint=key,local=summarize(local),historical=summarize(ref),
                                    difference=summarize(local-ref)))
    save('u3_results.json',dict(bootstrap_seed=SEED+1,bootstrap_n=N_BOOT,cells=cells,slopes=comparisons))


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv)>1 else 'all'
    if which in ('all','dwell'):
        dwell(np.random.default_rng(SEED))
    if which in ('all','u3'):
        u3(np.random.default_rng(SEED+1))
