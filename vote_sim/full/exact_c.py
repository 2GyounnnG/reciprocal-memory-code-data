"""Asymmetric finite chains on the grids where A4 is requested."""
import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import bicgstab, spsolve

from full_common import ROOT, write_csv
from full_c import NAMES, cell_geometry


def mean_first_passage(r, geom, target, occupancy):
    mask = (1<<r)-1
    start_word = start_marks = 0
    for i,bit in enumerate(geom['prep']):
        start_word = ((start_word<<1)|int(bit))&mask
        if i>=r:
            start_marks = ((start_marks<<1)|int(target[start_word]))&mask
    start = start_word+(start_marks<<r) if occupancy else start_word
    needed = (3*r+3)//4
    if (start_marks.bit_count()>=needed if occupancy else target[start_word]):
        return 0.,0,0.
    counts = np.fromiter((i.bit_count() for i in range(mask+1)),dtype=np.uint8)

    def shift(states,bit):
        word = ((states<<1)|bit)&mask
        if not occupancy:
            return word,target[word]
        marks = (((states>>r)<<1)|target[word])&mask
        return word+(marks<<r),counts[marks]>=needed

    active = np.array([start],dtype=np.int64)
    visited = np.zeros(1<<(2*r-3) if occupancy else 1<<(r-3),dtype=np.uint8)
    layers = []
    while active.size:
        layers.append(active)
        np.bitwise_or.at(visited,active>>3,(1<<(active&7)).astype(np.uint8))
        candidates = []
        for bit in (0,1):
            child,absorbed = shift(active,bit)
            candidates.append(child[~absorbed & ((visited[child>>3] & (1<<(child&7)))==0)])
        active = np.unique(np.concatenate(candidates))
    states = np.sort(np.concatenate(layers))
    prob = geom['probabilities'][states&mask]
    rows, cols, values = [], [], []
    for bit,p in enumerate((1-prob,prob)):
        child,absorbed = shift(states,bit)
        rows.append(np.flatnonzero(~absorbed))
        cols.append(np.searchsorted(states,child[~absorbed]))
        values.append(p[~absorbed])
    transition = csr_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                            shape=(len(states),len(states)))
    operator = eye(len(states),format='csr')-transition
    rhs = np.ones(len(states))
    if len(states)<3000:
        value = spsolve(operator,rhs)
    else:
        value, code = bicgstab(operator,rhs,rtol=1e-13,atol=1e-13,maxiter=5000)
        if code:
            raise ArithmeticError((r,occupancy,code))
    return float(value[np.searchsorted(states,start)]),len(states),float(np.max(abs(operator@value-rhs)))


def main():
    rows = []
    for r in (10,14):
        geom = cell_geometry('asymmetric',r,False)
        field = geom['field']
        for name in [*NAMES,'switch']:
            if name=='switch':
                lo,hi = geom['target']
                target = (field>=lo)&(field<=hi)
            else:
                target = field>=geom['levels'][NAMES.index(name)]
            mean,states,resid = mean_first_passage(r,geom,target,name=='switch')
            rows.append(dict(model='asymmetric',r=r,kernel='equal',observable=name,mean=mean,
                             transient_states=states,max_residual=resid))
    write_csv(ROOT/'C_asymmetric_exact.csv',rows)


if __name__=='__main__':
    main()
