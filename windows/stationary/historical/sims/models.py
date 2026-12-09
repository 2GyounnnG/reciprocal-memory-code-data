"""Deterministic curve design, with an exact Bernstein sign certificate for U2."""
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import comb


HERE = Path(__file__).resolve().parent
ROOTS = HERE.parent / 'models.json'


def drift(x, kp, km):
    force = math.exp(math.tanh(x))
    return kp * force - km / force


def describe(f, derivative, roots):
    low, middle, high = roots
    up = minimize_scalar(lambda x: (x-low)/(f(x)-low), bounds=(middle, high), method='bounded',
                         options={'xatol': 1e-13})
    down = minimize_scalar(lambda x: (high-x)/(high-f(x)), bounds=(low, middle), method='bounded',
                           options={'xatol': 1e-13})
    return dict(roots=roots, slopes=[derivative(x) for x in roots],
                mc=[up.x, down.x], y=[up.fun, down.fun],
                barriers=[quad(lambda x: x-f(x), low, middle)[0],
                          quad(lambda x: f(x)-x, middle, high)[0]])


def bernstein(points, x):
    n = len(points)-1
    k = np.arange(n+1)
    return float(np.dot(points, comb(n, k)*x**k*(1-x)**(n-k)))


def certificate(points):
    """Bernstein coefficients of (1+x)d'(x)-d(x), d(x)=F(x)-x."""
    n = len(points)-1
    d = [a-Q(i, n) for i, a in enumerate(points)]
    dp = [n*(b-a) for a, b in zip(d, d[1:])]
    h = [(n-i)*dp[i]/n if i<n else 0 for i in range(n+1)]
    for i in range(n+1):
        h[i] += (2*i*dp[i-1]/n if i else 0)-d[i]
    return h


def design():
    # A broad d/(1+x) profile on the left and a taller early peak on the
    # right. Ordered controls enforce f'>0; d_i>0 enforces the root count.
    best = None
    x = np.linspace(0, 1, 401)
    for n in (32,48,64,96):
        k = np.arange(n+1)[:, None]
        basis = (comb(n, k)*x**k*(1-x)**(n-k)).T
        xx = np.arange(n+1)/n
        for s in (4, 5, 6):
            candidates = [[], []]
            for side in (0,1):
                for peak in (np.arange(.055,.36,.005) if side==0 else np.arange(.30,.73,.005)):
                    for rate in ((.12,.18,.25,.32,.39,.45) if side==0 else (.10,.12,.16)):
                        if side==0:
                            p = np.minimum.reduce([1-(1-xx)*rate,
                                                   xx+peak*(1+xx)+.005*xx,s*xx])
                        else:
                            p = np.maximum(np.minimum(s*xx,peak+.004*xx),xx+rate*(1-xx))
                        p[:3] = s*xx[:3]
                        d = p-xx
                        if np.any(np.diff(p)<=0) or np.min(d[1:-1])<=0:
                            continue
                        dp = n*np.diff(d)
                        h = np.r_[dp*(1-xx[:-1]),0] + np.r_[0,2*dp*xx[1:]] - d
                        if np.count_nonzero(np.diff(np.sign(h[h!=0]))) != 1:
                            continue
                        q = float(1/(1+np.max((basis@p-x)/(1+x))))
                        candidates[side].append((float(d.mean()),q,p))
            for la, ly, left in candidates[0]:
                for ra, ry, right in candidates[1]:
                    merit = min(la/ra/1.5, (ly-ry)/.06)
                    if best is None or merit > best[0]:
                        best = (merit, left, right, n, s)
    merit, left, right, n, s = best
    def rational(p):
        return [Q(0), Q(s,n), Q(2*s,n), *[Q(round(v*10**12),10**12) for v in p[3:-2]],
                Q(float(p[-2])).limit_denominator(100000), Q(1)]
    return merit, rational(left), rational(right), s


def main():
    models = {}
    for name, kp, km in [('base', 1.2, 1.), ('symmetric', 1., 1.)]:
        def f(x):
            return drift(x, kp, km)

        roots = [brentq(lambda x: f(x)-x, a, b) for a, b in [(-5, -1), (-1, 1), (1, 5)]]
        models[name] = describe(f, lambda x: (kp*math.exp(math.tanh(x)) +
                                               km*math.exp(-math.tanh(x)))/math.cosh(x)**2, roots)
        models[name].update(kp=kp, km=km, Phi0=1, g=2,
                            bound=max(kp*math.e+km/math.e, kp/math.e+km*math.e))
    merit, left, right, middle_slope = design()
    n = len(left)-1
    slopes = [float(n*(p[-1]-p[-2])) for p in (left, right)]
    curvature = [float(n*(n-1)*(p[-1]-2*p[-2]+p[-3])) for p in (left, right)]
    # Outside use F'(1+v)=d(1+B lambda v)/(1+lambda v)^3.
    # B=3+F''(1)/(lambda*d) matches the curvature and stays close to 3.
    decay = [1+50*abs(c/d) for c, d in zip(curvature, slopes)]
    bends = [3+c/(l*d) for c,d,l in zip(curvature,slopes,decay)]

    def side(x, index):
        points = (left, right)[index]
        if x <= 1:
            return bernstein(np.array(points, dtype=float), x)
        u = decay[index]*(x-1)
        r = u/(1+u)
        return 1+slopes[index]/decay[index]*(r+(bends[index]-1)/2*r*r)

    edge = max(1+d/l*(1+(b-1)/2) for d,l,b in zip(slopes,decay,bends))
    result = describe(lambda x: side(x, 1) if x >= 0 else -side(-x, 0),
                      lambda x: slopes[0] if x < 0 else slopes[1] if x > 0 else middle_slope, [-1, 0, 1])
    result.update(merit=merit, a=edge*1.08, sup_abs_f=edge,
                  coefficients=[[float(a) for a in points] for points in (left, right)],
                  rational_coefficients=[[str(a) for a in points] for points in (left, right)],
                  secant_derivative_bernstein=[[str(a) for a in certificate(points)] for points in (left, right)],
                  tail_rate=decay, tail_slope=slopes, tail_bend=bends,
                  ratio=result['barriers'][0]/result['barriers'][1], gap=result['y'][1]-result['y'][0])
    for p in (left,right):
        assert all(a < b for a,b in zip(p,p[1:]))
        assert all(p[i] > Q(i,n) for i in range(1,n))
        assert 0<n*(p[-1]-p[-2])<=Q(9,10)
        signs = [h>0 for h in certificate(p) if h]
        assert signs[0] and not signs[-1] and sum(a!=b for a,b in zip(signs,signs[1:])) == 1
    assert all(l>0 for l in decay)
    assert all(d*max(1,b/3)<1 for d,b in zip(slopes,bends))
    models['curve'] = result
    models['curve_mirror'] = dict(roots=result['roots'], slopes=result['slopes'][::-1],
                                 mc=[-x for x in result['mc'][::-1]], y=result['y'][::-1],
                                 barriers=result['barriers'][::-1], a=result['a'], definition='-curve(-x)')
    models['labels'] = dict(grid_step=0.5, radii_fraction=[.15, .25, .40], windows=[2, 6, 12],
                            primary=[.25, 6], radius_scale='min(ju-j1,j2-ju)',
                            cores='closed symmetric intervals centered at j1 and j2',
                            smoothing='causal equally weighted grid values in (t-window,t]',
                            between_cores='carry prior label; unclassified until first entry')
    ROOTS.write_text(json.dumps(models, indent=2)+'\n')
    controls = lambda p: ', '.join(format(float(v), '.17g') for v in p)
    defs = ['#pragma once', 'namespace model_data {']
    for key in ('base','symmetric'):
        vals = models[key]
        defs.append(f'constexpr double {key}[] = {{{controls([*vals["roots"], vals["bound"]])}}};')
    for index, key in enumerate(('low','high')):
        defs.append(f'constexpr double {key}[] = {{{controls((left,right)[index])}}};')
    defs += [f'constexpr double a = {result["a"]:.17g};',
             f'constexpr double tail_slope[] = {{{controls(slopes)}}};',
             f'constexpr double tail_rate[] = {{{controls(decay)}}};',
             f'constexpr double tail_bend[] = {{{controls(bends)}}};',
             f'constexpr double mc = {models["base"]["mc"][0]:.17g};', '}']
    (HERE/'model_data.hpp').write_text('\n'.join(defs)+'\n')
    print('U2', result['ratio'], result['gap'], result['merit'], 'tails', decay)


if __name__ == '__main__':
    main()
