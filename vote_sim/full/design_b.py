"""Stage-2 deterministic thresholds and matched-release design."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import time

import numpy as np

from full_common import DESIGN_DATA, ROOT, block_clock, engine, params, write_csv, write_json
from common import LAMBDA, MC, X, XU, harmonic, share, utc
from deterministic import endpoint, search
from pilot_b import at_share

AGES = (100_000, 1_000_000)


def b2():
    lib = engine()
    n = 1_000_000
    h = harmonic(2*n)

    def run(item):
        name, model, direction = item
        down = direction == 'down'
        design = params(model, down)
        geometry = model['plus_to_minus' if down else 'minus_to_plus']
        mc = 1-geometry['m_c'] if down else geometry['m_c']
        u = 1-geometry['q_c'] if down else geometry['q_c']
        ell, status, calls, updates = search(lib,h,n,mc,u,response=design)
        assert status == 'identified', (name,direction,ell,status)
        if name == 'reference':
            assert ell == 81074
        phi0, phi, _, _ = endpoint(lib,h,n,ell,u,response=design)
        return dict(member=name,direction=direction,n0=n,ell_c=ell,w_c=share(n,ell),
                    m_c=geometry['m_c'],pulse_u=geometry['q_c'],y=geometry['y'],
                    phi_release=1-phi0 if down else phi0,phi_read=1-phi if down else phi,
                    interval_calls=calls,upper_bound_steps=updates)

    items = [(name,model,direction) for name,model in DESIGN_DATA['upper_support_family'].items()
             for direction in ('up','down')]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(run,items))
    write_csv(ROOT/'B2_det_thresholds.csv', rows)


def b3():
    lib = engine()
    h = harmonic(2*max(AGES))
    rows, thresholds, plans, exclusions = [], [], [], []
    # Fixed target grid with the author's suggested release fields included.
    targets = sorted({MC, .55, .6, *np.arange(.505,.686,.005).round(6)})

    def scan(job):
        n, target = job
        min_w = (target-X)/(1-1e-6-X)
        max_w = share(n,n-1)
        lengths = {1, n-1, *(at_share(n,w) for w in np.arange(max(.5,min_w),max_w,.005))}
        samples = {}

        def evaluate(ell):
            w = share(n,ell)
            u = X+(target-X)/w
            if u > 1-1e-6:
                return None
            if ell not in samples:
                reads = endpoint(lib,h,n,ell,u)
                samples[ell] = dict(n0=n,target=target,ell=ell,w=w,u=u,field_t10=reads[1],
                                    success_t10=int(reads[1]>MC))
            return samples[ell]

        coarse = [row for ell in sorted(lengths) if (row:=evaluate(ell)) is not None]
        crossings = []
        for a,b in zip(coarse,coarse[1:]):
            if a['success_t10'] == b['success_t10']:
                continue
            lo,hi = a['ell'],b['ell']
            while lo+1 < hi:
                mid = (lo+hi)//2
                if evaluate(mid)['success_t10'] == a['success_t10']:
                    lo = mid
                else:
                    hi = mid
            crossings.append(dict(n0=n,target=target,ell_before=lo,ell_after=hi,
                                  w_before=share(n,lo),w_after=share(n,hi),
                                  phi_before=evaluate(lo)['field_t10'],phi_after=evaluate(hi)['field_t10'],
                                  crossing='up' if b['success_t10'] else 'down',min_feasible_w=min_w,
                                  max_feasible_w=max_w))
        if not crossings:
            crossings.append(dict(n0=n,target=target,ell_before=None,ell_after=None,w_before=None,
                                  w_after=None,phi_before=None,phi_after=None,crossing='none',
                                  min_feasible_w=min_w,max_feasible_w=max_w))
        return [samples[k] for k in sorted(samples)], crossings

    with ThreadPoolExecutor(max_workers=10) as pool:
        for samples, crossings in pool.map(scan,itertools.product(AGES,targets)):
            rows.extend(samples)
            thresholds.extend(crossings)
    write_csv(ROOT/'B3_det_scan.csv',rows)
    write_csv(ROOT/'B3_det_crossings.csv',thresholds)
    by_age = {n:{r['target']:r for r in thresholds if r['n0']==n and r['crossing']=='up'
                and r['w_after']<.95} for n in AGES}
    common = sorted(set.intersection(*(set(v) for v in by_age.values()))-{MC})
    eligible = []
    for pair in itertools.combinations(common,2):
        choice = (MC,*pair)
        if any(MC not in age for age in by_age.values()):
            break
        gaps = [min(np.diff(sorted(by_age[n][t]['w_after'] for t in choice))) for n in AGES]
        if min(gaps) >= .02:
            eligible.append((sum(abs(a-b) for a,b in zip(pair,(.55,.60))),choice,gaps))
    if not eligible:
        write_json(ROOT/'B3_design_decision.json',dict(status='stop',reason='threshold_separation',
                   common_targets=common,utc=utc()))
        return
    _, choice, gaps = min(eligible)
    for n in AGES:
        for target in choice:
            row = by_age[n][target]
            wc = row['w_after']
            upper = min((r['w_before'] for r in thresholds if r['n0']==n and r['target']==target
                         and r['crossing']=='down' and r['w_before']>wc),
                        default=row['max_feasible_w'])
            margin = min(.003, (upper-(wc+.03))/2)
            far_high = min(wc+.06, upper-margin)
            for role, w in [('far_low',wc-.06), *[('main',v) for v in np.linspace(wc-.03,wc+.03,11)],
                            ('far_high',far_high)]:
                ell = at_share(n,w)
                attainable_w = share(n,ell)
                u = X+(target-X)/attainable_w
                candidate = dict(n0=n,target=target,role=role,w_requested=w,w=attainable_w,
                                 w_c=wc,ell=ell,u=u)
                if u > 1-1e-6:
                    exclusions.append(dict(**candidate,reason='pulse_above_upper_bound'))
                elif any(n==r['n0'] and target==r['target'] and ell==r['ell'] for r in plans):
                    exclusions.append(dict(**candidate,reason='duplicate_integer_length'))
                else:
                    plans.append(candidate)
    write_csv(ROOT/'B3_design_arms.csv',plans)
    write_csv(ROOT/'B3_design_exclusions.csv',exclusions,fields=[*plans[0],'reason'])
    write_json(ROOT/'B3_design_decision.json',dict(status='run',targets=choice,min_gaps=gaps,utc=utc()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('part',choices=('b2','b3'))
    part = parser.parse_args().part
    deadline = block_clock('B',7200)
    start = utc()
    tick, cpu = time.monotonic(), time.process_time()
    if tick < deadline:
        (b2 if part=='b2' else b3)()
    write_json(ROOT/f'{part.upper()}_design_timing.json',
               dict(start_utc=start,end_utc=utc(),wall_s=time.monotonic()-tick,
                    cpu_s=time.process_time()-cpu))
