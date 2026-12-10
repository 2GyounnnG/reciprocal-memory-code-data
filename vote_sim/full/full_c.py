"""Stage-2 finite-window grid. Calibration and production paths are independent."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
import time

import numpy as np

from full_common import DESIGN_DATA, ROOT, block_clock, engine, params, read_csv, write_csv, write_json
from common import ptr, utc, word_tables

NAMES = ('separator','below_separator','above_separator','core_lower')
WORKERS = 8
BASE_SEED = 202612200000
PRODUCTION_OFFSET = 100_000


def cell_geometry(name, r, reciprocal):
    model = DESIGN_DATA[name]
    x = model['roots']['x_minus']
    xp = model['roots']['x_plus']
    dm = model['core_half_widths']['minus']
    dp = model['core_half_widths']['plus']
    spec = model['minus_to_plus']
    levels = np.array([spec['thresholds'][key]['b'] for key in NAMES[:-1]]+[xp-dp])
    indices = np.arange(-2*r,1)
    prep = np.diff(np.floor(x*indices)).astype(np.uint8)
    weights = (1/np.arange(1,r+1,dtype=float)) if reciprocal else np.ones(r)
    weights /= weights.sum()
    p = model['parameters']
    response = params(model)
    field = probabilities = None
    if r <= 20:
        weights, field, q = word_tables(r,reciprocal)
        probabilities = (1-p['p_herder'])*p['q_independent']+p['p_herder']*q
    return dict(prep=prep,weights=weights,field=field,probabilities=probabilities,
                lam=p['lambda'],target=(xp-dp,xp+dp),source=(x-dm,x+dm),response=response,
                reset=spec['source_reset_threshold'],levels=levels)


def main():
    deadline = block_clock('C',1800)
    tick, cpu, started = time.monotonic(), time.process_time(), utc()
    lib = engine()
    pilot = read_csv(ROOT.parent/'C_pilot_timing.csv')
    previous = {(row['kernel'],int(row['r'])):float(row['mean_switch'])
                for row in pilot if row['mean_switch']}
    cells = [('symmetric',k,r) for k,r in previous]
    cells += [('symmetric','reciprocal',80),('symmetric','reciprocal',112),('symmetric','equal',26)]
    cells += [('asymmetric','equal',r) for r in (10,14,18,22)]
    cells += [('asymmetric','reciprocal',r) for r in (20,32,48,64,96)]
    timing, production, calibration = [], [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for name,kernel,r in cells:
            if time.monotonic() >= deadline:
                break
            start = time.monotonic()
            geom = cell_geometry(name,r,kernel=='reciprocal')
            model_index = int(name=='asymmetric')
            kernel_index = int(kernel=='reciprocal')
            prefix = BASE_SEED + model_index*20_000_000+kernel_index*10_000_000+100*r

            def paths(indices, horizon, stage, stop):
                def trial(i):
                    cpu0 = time.thread_time()
                    raw = np.empty(13)
                    seed = prefix+i
                    lib.finite_path(r,kernel_index,ptr(geom['prep']),ptr(geom['weights']),
                                    ptr(geom['field']),ptr(geom['probabilities']),geom['lam'],
                                    *geom['target'],*geom['source'],ptr(geom['response']),
                                    geom['reset'],ptr(geom['levels']),horizon,seed,
                                    max(0,stop-time.monotonic()),ptr(raw))
                    phi0, source_marks, *a = raw
                    assert int(source_marks)>=(3*r+3)//4, (name,kernel,r,source_marks)
                    hits = {f'tau_{key}':int(value) if value>=0 else None
                            for key,value in zip(NAMES,a[:4])}
                    switch, steps, failed, active, yes, known = map(int,a[4:10])
                    status = 'switched' if switch>=0 else 'step_cutoff' if steps==horizon else 'wall_cutoff'
                    return dict(model=name,kernel=kernel,r=r,stage=stage,seed=seed,phi0=phi0,
                                source_core_count=int(source_marks),**hits,
                                tau_switch=switch if switch>=0 else None, steps=steps,
                                horizon=horizon,status=status,failures=failed,
                                active_attempt_start=active if active>=0 else None, within_r_yes=yes,
                                within_r_known=known,wall_s=a[-1],cpu_s=time.thread_time()-cpu0)
                return list(pool.map(trial,indices))

            mean = previous.get((kernel,r)) if name=='symmetric' else None
            cal_n = 0
            cal_wall = cal_forecast = None
            if mean is None:
                nearby = sorted((rr,t) for (k,rr),t in previous.items() if k==kernel)
                estimated = float(np.exp(np.interp(r,[y[0] for y in nearby],
                                                    np.log([y[1] for y in nearby]))))
                horizon = max(10_000, math.ceil(30*estimated))
                t0 = time.monotonic()
                # 180 s / 25 batches is the screen for a 200-path cell.
                ran = paths(range(8),horizon,'calibration',min(deadline,t0+180/25))
                cal_wall = time.monotonic()-t0
                cal_forecast = cal_wall*25
                cal_n = sum(p['status']=='switched' for p in ran)
                if cal_n == 8:
                    mean = float(np.mean([p['tau_switch'] for p in ran]))
                calibration.extend(ran)
                write_csv(ROOT/'C_calibration_paths.csv',calibration)
            skip = ('over_180s' if cal_forecast is not None and
                    (cal_forecast>180 or any(p['status']=='wall_cutoff' for p in ran)) else
                    'calibration_incomplete' if mean is None else '')
            horizon = math.ceil(30*mean) if mean is not None else None
            trial_rows = []
            if not skip:
                for first in range(PRODUCTION_OFFSET,PRODUCTION_OFFSET+200,WORKERS):
                    if time.monotonic()>=deadline:
                        break
                    results = paths(range(first,min(first+WORKERS,PRODUCTION_OFFSET+200)),
                                    horizon,'production',deadline)
                    trial_rows.extend(results)
                production.extend(trial_rows)
                write_csv(ROOT/'C_paths.csv',production)
            timing.append(dict(model=name,kernel=kernel,r=r,calibration_n=cal_n,calibration_wall_s=cal_wall,
                               calibration_forecast_s=cal_forecast,pilot_mean=mean,horizon=horizon,
                               production_n=len(trial_rows),skip=skip,cell_wall_s=time.monotonic()-start,
                               steps=sum(p['steps'] for p in trial_rows),
                               thread_cpu_s=sum(p['cpu_s'] for p in trial_rows)))
            write_csv(ROOT/'C_timing.csv',timing)
            print(timing[-1],flush=True)
    write_json(ROOT/'C_run.json',dict(start_utc=started,end_utc=utc(),wall_s=time.monotonic()-tick,
               process_cpu_s=time.process_time()-cpu,workers=WORKERS,logical_cpus=os.cpu_count(),
               production_seed_offset=PRODUCTION_OFFSET,total_cells=len(cells),
               completed_cells=sum(p['production_n']==200 for p in timing)))


if __name__ == '__main__':
    main()
