"""Stage-2 controlled pulses, with replay of parents when lengths are added."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import time

import numpy as np

from full_common import DESIGN_DATA, ROOT, block_clock, engine, params, read_csv, write_csv
from common import HIGH, LAMBDA, LOW, MC, RESET, X, harmonic, ptr, share, utc
from pilot_b import at_share

WORKERS = 10
PARENTS = 180
SEED = 202612100000
REP_OFFSET = 1000
BATCH = 10


def existing(name):
    path = ROOT/name
    return read_csv(path) if path.exists() else []


def settings():
    specs = {}
    for row in read_csv(ROOT.parent/'A2_thresholds.csv'):
        if row['endpoint']=='mc':
            n = int(row['n0'])
            specs[f'age_{n}'] = (n,'reference','up',float(row['y']),MC,float(row['u']),
                                  float(row['w_c']),None)
    for row in read_csv(ROOT/'B2_det_thresholds.csv'):
        name, direction = row['member'], row['direction']
        response = params(DESIGN_DATA['upper_support_family'][name],direction=='down')
        specs[f'{name}_{direction}']=(int(row['n0']),name,direction,float(row['y']),
                                      float(row['m_c']),float(row['pulse_u']),float(row['w_c']),response)
    if (ROOT/'B3_design_decision.json').is_file():
        decision = json.loads((ROOT/'B3_design_decision.json').read_text())
        if decision['status']=='run':
            for n in (100_000,1_000_000):
                specs[f'matched_{n}']=(n,'reference','up',DESIGN_DATA['symmetric']['minus_to_plus']['y'],
                                       MC,None,None,None)
    return specs


def initial_grid(cell, spec):
    n, _, _, _, _, u, wc, _ = spec
    if cell.startswith('matched'):
        entries = [row for row in read_csv(ROOT/'B3_design_arms.csv') if int(row['n0'])==n]
        return [dict(ell=int(row['ell']),u=float(row['u']),target=float(row['target']),
                     w_c=float(row['w_c']),role=row['role']) for row in entries]
    weights = np.linspace(wc-.01,wc+.03,15)
    lengths = sorted({at_share(n,float(w)) for w in weights} | {at_share(n,wc)})
    return [dict(ell=ell,u=u,target=None,w_c=wc,role='initial') for ell in lengths]


def add_arms(cell, round_n, newest, next_id):
    arms = []
    for position, row in enumerate(newest):
        arm_id = next_id+position
        assert arm_id<100, (cell,arm_id)
        arms.append(dict(cell=cell,round=round_n,arm_id=arm_id,**row))
    write_csv(ROOT/'B_arms.csv',arms,append=True)
    return arms


def refine(cell, spec, arms, paths):
    """Add lengths within/around the observed 0-to-1 success transition."""
    n, _, _, _, _, u, wc, _ = spec
    if cell.startswith('matched'):
        return []
    lengths = {int(a['arm_id']):int(a['ell']) for a in arms}
    grid = set(lengths.values())
    probes = set()
    for endpoint in ('success_mc10','success_core10'):
        counts = defaultdict(list)
        for row in paths:
            if row[endpoint] != '':
                counts[lengths[int(row['arm_id'])]].append(int(row[endpoint]))
        points = [(ell,sum(counts[ell]),len(counts[ell])) for ell in sorted(counts)]
        mixed = [ell for ell,hits,total in points if 0<hits<total]
        if len(mixed)>=7:
            continue
        if mixed:
            below = max((ell for ell,hits,total in points if ell<mixed[0]),default=mixed[0])
            above = min((ell for ell,hits,total in points if ell>mixed[-1]),default=mixed[-1])
        else:
            bracket = next(((left[0],right[0]) for left,right in zip(points,points[1:])
                            if left[1]==0 and right[1]==right[2]),None)
            if bracket is None:
                edge = points[0][0] if points[0][1]>0 else points[-1][0]
                direction = -1 if points[0][1]>0 else 1
                other = at_share(n,share(n,edge)+direction*.015)
                below, above = sorted((edge,other))
            else:
                below, above = bracket
        # Quantile-like shares cover the interval without repeatedly proposing
        # existing integers. Keep the densest region sampled on both sides.
        for w in np.linspace(share(n,below),share(n,above),19)[1:-1]:
            ell = at_share(n,float(w))
            if ell not in grid:
                probes.add(ell)
    return [dict(ell=ell,u=u,target=None,w_c=wc,role='refinement') for ell in sorted(probes)]


def run_cell(cell, spec, cell_idx, command_deadline):
    n, member, direction, y, mc, _, wc, response = spec
    down = direction=='down'
    matched = cell.startswith('matched')
    tube = RESET-X
    h = harmonic(2*n+n//5 if matched else 2*n)
    lib = engine()
    all_arms = [r for r in existing('B_arms.csv') if r['cell']==cell]
    if not all_arms:
        all_arms = add_arms(cell,0,initial_grid(cell,spec),1)
    block_done = False
    last_wall = None
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while time.monotonic() < command_deadline-2:
            round_n = max(int(a['round']) for a in all_arms)
            arms = [a for a in all_arms if int(a['round'])==round_n]
            parents = [p for p in existing('B_parents.csv') if p['cell']==cell]
            current_round = [int(p['rep']) for p in parents if int(p['round'])==round_n
                             and p['status'] not in ('wall_cutoff','branch_cutoff')]
            if len(current_round)==PARENTS:
                if matched:
                    block_done = True
                    break
                paths = {p['seed']:p for p in existing('B_paths.csv')
                         if p['cell']==cell and p['status']=='complete'}
                new = refine(cell,spec,all_arms,paths.values())
                if not new:
                    block_done = True
                    break
                next_id=max(int(a['arm_id']) for a in all_arms)+1
                if next_id>=100:
                    raise RuntimeError(f'{cell}: seed stride exhausted before identifying transition')
                all_arms.extend(add_arms(cell,round_n+1,new[:100-next_id],next_id))
                continue

            # Store whole parent cohorts with the same arm set after each batch.
            indices = sorted(set(range(PARENTS))-set(current_round))[:BATCH]
            if last_wall is not None and time.monotonic()+1.15*last_wall+1 >= command_deadline:
                break
            lens = np.array([int(a['ell']) for a in arms],dtype=np.int32)
            u_orig = np.array([float(a['u']) for a in arms])
            u = np.ascontiguousarray(1-u_orig if down else u_orig)
            d10 = np.minimum(n,10*lens)-lens
            d100 = (np.minimum(n,100*lens)-lens) if matched else None
            dfix = np.full(len(arms),n//5,dtype=np.int32) if matched else None
            arm_ids = np.array([int(a['arm_id']) for a in arms],dtype=np.uint64)
            tick, cpu, start_utc = time.monotonic(), time.process_time(), utc()

            def simulate(rep):
                parent_seed = SEED+1_000_000*cell_idx+100*(REP_OFFSET+rep)
                seeds = parent_seed+arm_ids
                raw = np.full(6,np.nan)
                output = np.full((len(arms),9),np.nan)
                lib.age_cohort(n,X,tube,LAMBDA,ptr(response),4.,ptr(h),parent_seed,len(arms),
                               ptr(lens),ptr(u),ptr(d10),ptr(d100),ptr(dfix),ptr(seeds),
                               max(0,command_deadline-time.monotonic()),ptr(raw),ptr(output))
                coord = lambda value: (1-value if down else value) if np.isfinite(value) else None
                fields = []
                for i, a in enumerate(arms):
                    release, phi10, votes, done, wall, end, rel, phi100, phifix = output[i]
                    if not raw[1]:
                        break
                    read10, read100, readfix = map(coord,(phi10,phi100,phifix))
                    positive = lambda v: int(v<mc if down else v>mc) if v is not None else None
                    core = lambda v: int(LOW<=v<=HIGH) if np.isfinite(v) else None
                    fields.append(dict(cell=cell,member=member,direction=direction,n0=n,round=round_n,
                        rep=rep,parent_seed=parent_seed,arm_id=int(arm_ids[i]),seed=int(seeds[i]),
                        target=a['target'],role=a['role'],ell=int(lens[i]),w=share(n,int(lens[i])),u=u_orig[i],
                        wc=a['w_c'],y=y,release_n=n+int(lens[i]),read10_n=n+int(lens[i]+d10[i]),
                        read100_n=n+int(lens[i]+d100[i]) if matched else None,
                        readfix_n=n+int(lens[i]+dfix[i]) if matched else None,
                        phi_release=coord(release),phi10=read10,phi100=read100,phi_fixed=readfix,
                        success_mc10=positive(read10),success_mc100=positive(read100),
                        success_core10=core(phi10),success_core_fixed=core(phifix),
                        votes=int(votes) if np.isfinite(votes) else 0,
                        status='complete' if done==1 else 'wall_cutoff' if np.isfinite(done)
                        else 'not_started',wall_s=wall if np.isfinite(wall) else None))
                parent_status = ('wall_cutoff' if raw[4] else 'screened_out' if not raw[1] else
                                 'branch_cutoff' if any(f['status']!='complete' for f in fields) else 'kept')
                parent = dict(cell=cell,n0=n,round=round_n,rep=rep,seed=parent_seed,
                    phi_screen_start=coord(raw[0]),phi_final=coord(raw[3]),votes=int(raw[2]),
                    status=parent_status,wall_s=raw[5])
                return parent, fields

            ran = list(pool.map(simulate,indices))
            p_rows = [p for p,_ in ran]
            b_rows = [p for _,branches in ran for p in branches]
            write_csv(ROOT/'B_parents.csv',p_rows,append=True)
            write_csv(ROOT/'B_paths.csv',b_rows,append=True)
            wall = time.monotonic()-tick
            last_wall = wall
            votes = sum(p['votes'] for p in p_rows)+sum(p['votes'] for p in b_rows)
            write_csv(ROOT/'B_timing.csv',[dict(cell=cell,round=round_n,start_utc=start_utc,end_utc=utc(),
                start_tick=tick,end_tick=time.monotonic(),wall_s=wall,process_cpu_s=time.process_time()-cpu,
                votes=votes,parents=len(p_rows),arms=len(arms))],append=True)
            if len(current_round)%50==0:
                print(cell,round_n,len(current_round)+len(p_rows),f'{wall:.3f} s/batch',flush=True)
    return block_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds',type=float,default=145)
    ap.add_argument('--mode',choices=('standard','matched','all'),default='all')
    args = ap.parse_args()
    global_deadline = block_clock('B',7200)
    command_deadline = min(global_deadline,time.monotonic()+args.seconds)
    specs = settings()
    completed = {r['cell'] for r in existing('B_completed.csv')}
    # Do the longest age after the other ages, the drift family and matched runs.
    ordering = sorted(specs,key=lambda cell: cell=='age_10000000')
    for cell in ordering:
        matched = cell.startswith('matched')
        if (args.mode=='standard' and matched) or (args.mode=='matched' and not matched):
            continue
        if cell in completed:
            continue
        if time.monotonic()>=command_deadline-2:
            break
        if run_cell(cell,specs[cell],list(specs).index(cell),command_deadline):
            write_csv(ROOT/'B_completed.csv',[dict(cell=cell,utc=utc())],append=True)
            print(cell,'complete',flush=True)
    print('command end',utc(),flush=True)


if __name__ == '__main__':
    main()
