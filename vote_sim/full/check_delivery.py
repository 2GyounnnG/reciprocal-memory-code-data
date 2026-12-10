"""Check sample coverage, independent seeds, and release artifact hashes."""
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path

from full_common import ROOT, read_csv


def validate_b():
    parents = read_csv(ROOT/'B_parents.csv')
    arms = read_csv(ROOT/'B_arms.csv')
    raw = read_csv(ROOT/'B_paths.csv')
    complete = {}
    for row in raw:
        if row['status']!='complete':
            continue
        previous = complete.setdefault(row['seed'],row)
        assert all(previous[key]==row[key] for key in row if key!='wall_s')
    initial = {(r['cell'],r['rep']):r for r in parents if r['round']=='0'}
    assert set(Counter(cell for cell,_ in initial).values())=={180}
    assert len(initial)==2520
    assert len({r['seed'] for r in initial.values()})==len(initial)
    pilot_p = read_csv(ROOT.parent/'B_pilot_parents.csv')
    pilot_b = read_csv(ROOT.parent/'B_pilot_branches.csv')
    seeds = set(complete) | {r['seed'] for r in initial.values()} | {
        r['parent_seed'] for r in pilot_p} | {r['branch_seed'] for r in pilot_b}
    assert len(seeds)==len(complete)+len(initial)+len(pilot_p)+len(pilot_b)
    assert all(int(r['n0'])+int(r['votes'])==max(
        int(r[name]) for name in ('read10_n','read100_n','readfix_n') if r[name]) for r in complete.values())
    totals = Counter((r['cell'],r['arm_id']) for r in complete.values())
    passed = Counter(r['cell'] for r in initial.values() if r['status'] in ('kept','branch_cutoff'))
    for a in arms:
        assert totals[a['cell'],a['arm_id']]==passed[a['cell']], a
    for name in ('B1_thresholds.csv','B2_thresholds.csv'):
        threshold = read_csv(ROOT/name)
        assert all(int(row['mixed_arms'])>=7 and row['w50'] for row in threshold)
    match = read_csv(ROOT/'B3_design_arms.csv')
    assert len(match)==78
    assert all(float(r['u'])<=1-1e-6 for r in match)
    assert set(Counter((r['n0'],r['target']) for r in match).values())=={13}
    assert min(json.loads((ROOT/'B3_design_decision.json').read_text())['min_gaps'])>=.02
    return len(initial),len(complete)


def validate_c():
    c = read_csv(ROOT/'C_paths.csv')
    calibration = read_csv(ROOT/'C_calibration_paths.csv')
    pilot = read_csv(ROOT.parent/'C_pilot_paths.csv')
    cells = Counter((r['model'],r['kernel'],r['r']) for r in c)
    assert len(cells)==28 and set(cells.values())=={200}
    assert len({r['seed'] for r in [*c,*calibration,*pilot]})==len(c)+len(calibration)+len(pilot)
    for path in c:
        steps = int(path['steps'])
        fields = [path[f'tau_{level}'] for level in (
            'below_separator','separator','above_separator','core_lower','switch')]
        times = [int(v) for v in fields if v!='']
        assert times==sorted(times) and all(0<=n<=steps for n in times)
        assert all(not a or b for a,b in zip(fields[1:],fields[:-1]))
        assert path['status']!='switched' or int(path['tau_switch'])==steps
    pairs = read_csv(ROOT/'C_paired.csv')
    assert all(float(r['larger_over_smaller_switch_mean'])<=2 for r in pairs)
    return len(c),len(calibration),len(pairs)


def verify_manifest(directory, rebuild=False):
    manifest = directory/'FILE_MANIFEST.tsv'
    if rebuild:
        files = sorted(p for p in directory.iterdir() if p.is_file() and p!=manifest)
        with manifest.open('w',newline='') as handle:
            writer = csv.writer(handle,delimiter='\t',lineterminator='\n')
            writer.writerow(('file','bytes','sha256'))
            for path in files:
                writer.writerow((path.name,path.stat().st_size,sha256(path.read_bytes()).hexdigest()))
    with manifest.open(newline='') as handle:
        listing = list(csv.DictReader(handle,delimiter='\t'))
    for row in listing:
        path = directory/row['file']
        assert path.stat().st_size==int(row['bytes'])
        assert sha256(path.read_bytes()).hexdigest()==row['sha256']
    return len(listing),sum(int(r['bytes']) for r in listing)


if __name__=='__main__':
    print('B parent attempts, distinct complete branches', validate_b())
    print('C production, calibration, clock pairs', validate_c())
    print('Pilot manifest',verify_manifest(ROOT.parent))
    print('Full manifest',verify_manifest(ROOT,rebuild=True))
