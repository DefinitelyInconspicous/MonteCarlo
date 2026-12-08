import csv
import math
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use('TkAgg')
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

#  constants
avogadro = 6.02214076e23
barn = 1e-24
boltzman = 8.617333262e-5
thermalRef = 0.0253
thermalCutoff = 1.0

# MATERIALS[name] = (density_g_cm3, molar_mass_g_mol, [(nuclide, stoich, mass_amu, sigma_s_th_b, sigma_a_th_b, abs_exp), ...])
materials = {
    'Light Water (H2O)': (
        1.00,
        18.015,
        [
            ('H-1', 2, 0.999, 20.5, 0.332, 0.50),
            ('O-16', 1, 15.858, 3.76, 0.00019, 0.50),
        ],
    ),
    'Heavy Water (D2O)': (
        1.105,
        20.028,
        [
            ('H-2', 2, 1.997, 3.39, 0.000519, 0.50),
            ('O-16', 1, 15.858, 3.76, 0.00019, 0.50),
        ],
    ),
    'Graphite (C)': (1.70, 12.011, [('C-12', 1, 11.897, 4.75, 0.0035, 0.50)]),
    'Beryllium (Be)': (1.85, 9.012, [('Be-9', 1, 8.935, 6.15, 0.0076, 0.50)]),
    'Iron / Steel': (7.87, 55.845, [('Fe-nat', 1, 55.34, 11.5, 2.56, 0.45)]),
    'Lead': (11.34, 207.2, [('Pb-nat', 1, 205.5, 11.2, 0.171, 0.45)]),
    'Ordinary Concrete': (
        2.30,
        50.0,
        [
            ('H-1', 0.4, 0.999, 20.5, 0.332, 0.50),
            ('O-16', 1.6, 15.858, 3.76, 0.00019, 0.50),
            ('Si-nat', 0.5, 27.84, 2.17, 0.171, 0.50),
        ],
    ),
    'Boron Carbide': (
        2.52,
        55.25,
        [
            ('B-10', 0.8, 9.927, 2.2, 3835.0, 0.50),
            ('B-11', 3.2, 10.915, 5.3, 0.0055, 0.50),
            ('C-12', 1.0, 11.897, 4.75, 0.0035, 0.50),
        ],
    ),
}

sources = {
    'Fission Fast (2 MeV)': 2e6,
    'Fusion D-T (14.1 MeV)': 14.1e6,
    'Epithermal (100 keV)': 1e5,
    'Thermal (0.0253 eV)': 0.0253,
    'Custom (eV)': None,
}


def StandardiseMaterial(name):
    density, molar, nuclides = materials[name]
    mol = density * avogadro / molar
    return [
        {
            'name': nuc,
            'mass': max(0.5, float(mass)),
            'n': mol * float(stoich),
            's_th': max(float(sTh), 0.0),
            'a_th': max(float(aTh), 0.0),
            'exp': float(exp),
        }
        for nuc, stoich, mass, sTh, aTh, exp in nuclides
    ]


def CrossSections(items, E):
    ss = 0.0
    sa = 0.0
    hits = []
    e = max(1e-5, min(20e6, E))
    for p in items:
        a = p['a_th'] * ((thermalRef / max(thermalRef, e)) ** p['exp'])
        sigs = p['n'] * p['s_th'] * barn
        siga = p['n'] * a * barn
        ss += sigs
        sa += siga
        hits.append((p['name'], p['mass'], sigs + siga))
    return ss, sa, ss + sa, hits


def ChooseNuclideHit(hits, st, rng):
    r = rng.random() * st
    c = 0.0
    for name, mass, t in hits:
        c += t
        if r <= c:
            return name, mass
    return hits[-1][0], hits[-1][1]


def RotateVector(ux, uy, uz, mu, phi):
    mu = max(-1.0, min(1.0, mu))
    sinTheta = math.sqrt(max(0.0, 1.0 - mu * mu))
    cp = math.cos(phi)
    sp = math.sin(phi)
    if abs(uz) < 0.999:
        den = math.sqrt(max(1e-15, 1.0 - uz * uz))
        nx = ux * mu + (ux * uz * cp - uy * sp) * sinTheta / den
        ny = uy * mu + (uy * uz * cp + ux * sp) * sinTheta / den
        nz = uz * mu - den * cp * sinTheta
    else:
        sign = 1.0 if uz >= 0.0 else -1.0
        nx = sinTheta * cp
        ny = sign * sinTheta * sp
        nz = sign * mu
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / norm, ny / norm, nz / norm


def SampleScatter(rng, bias=0.0):
    u = rng.random()
    if abs(bias) < 1e-9:
        return 2.0 * u - 1.0
    b = max(-0.85, min(0.85, bias))
    # Linear tilt f(mu) = 1 + b*mu on [-1, 1] -> CDF(mu) = (mu + 1 + 0.5*b*(mu^2 - 1)) / 2
    lo, hi = -1.0, 1.0
    target = 2.0 * u
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cdf2 = (mid + 1.0) + 0.5 * b * (mid * mid - 1.0)
        if cdf2 < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ScatterEvent(d, E, mass, T, rng, forwardBias=0.0):
    ux, uy, uz = d
    muCm = SampleScatter(rng, bias=forwardBias)
    phi = 2.0 * math.pi * rng.random()

    # Elastic scatter off stationary target of mass A:
    # E'/E = (A^2 + 2*A*mu_cm + 1) / (A + 1)^2
    A = max(0.5, mass)
    denom = (A + 1.0) ** 2
    ratio = max(0.0, (A * A + 2.0 * A * muCm + 1.0) / denom)
    prevE = E
    newE = max(1e-5, E * ratio)

    # Lab scattering cosine from CM angle:
    # mu_lab = (1 + A * mu_cm) / sqrt(A^2 + 2*A*mu_cm + 1)
    mag = math.sqrt(max(1e-15, A * A + 2.0 * A * muCm + 1.0))
    muLab = max(-1.0, min(1.0, (1.0 + A * muCm) / mag))
    nx, ny, nz = RotateVector(ux, uy, uz, muLab, phi)

    kt = max(1e-4, boltzman * T)
    eventType = 'scatter'
    if newE < kt:
        u1 = max(1e-12, rng.random())
        u2 = max(1e-12, rng.random())
        newE = max(1e-5, kt * (-math.log(u1) - 0.5 * math.log(u2)))
        if newE > prevE:
            eventType = 'upscat'
    return (nx, ny, nz), newE, eventType


def Isotropic(rng):
    uz = 2.0 * rng.random() - 1.0
    phi = 2.0 * math.pi * rng.random()
    r = math.sqrt(max(0.0, 1.0 - uz * uz))
    return r * math.cos(phi), r * math.sin(phi), uz


def ResolveLayer(layers, x, ux=0.0):
    c = 0.0
    bounds = []
    for name, t in layers:
        n = c + t
        bounds.append((name, c, n))
        c = n
    if ux < 0.0:
        for name, c0, c1 in reversed(bounds):
            if c0 < x <= c1:
                return name, c0, c1
    else:
        for name, c0, c1 in bounds:
            if c0 <= x < c1:
                return name, c0, c1
    return None


def SimulateSlab(n, layers, E, isotropicSource=False, T=560, seed=None, forwardBias=0.0, maxTracks=35):
    rng = random.Random(seed) if seed is not None else random.Random()
    L = sum(t for _, t in layers)
    prep = {k: StandardiseMaterial(k) for k, _ in layers}
    transmitted = 0
    reflected = 0
    absorbed = 0
    thermal = 0
    final = []
    histories = []
    sample = []

    for i in range(n):
        x = 0.0
        y = 0.0
        z = 0.0
        ux, uy, uz = Isotropic(rng) if isotropicSource else (1.0, 0.0, 0.0)
        e = E
        collisions = 0
        thermalReached = False
        h = {
            'id': i + 1,
            'x': [x],
            'y': [y],
            'z': [z],
            'energy_ev': [e],
            'events': [('start', x, y, z, e, 'source')],
            'outcome': None,
            'collision_count': 0,
        }

        while collisions < 1000:
            layer = ResolveLayer(layers, x, ux)
            if layer is None:
                outcome = 'transmitted' if x >= L else 'reflected'
                if outcome == 'transmitted':
                    transmitted += 1
                else:
                    reflected += 1
                final.append(e)
                h['outcome'] = outcome
                h['collision_count'] = collisions
                h['events'].append((outcome, x, y, z, e, 'leakage'))
                h['x'].append(x)
                h['y'].append(y)
                h['z'].append(z)
                h['energy_ev'].append(e)
                histories.append(h)
                if len(sample) < maxTracks:
                    sample.append(h.copy())
                break

            name, c0, c1 = layer
            ss, sa, st, hits = CrossSections(prep[name], e)
            if st <= 0.0:
                if abs(ux) <= 1e-12:
                    transmitted += 1
                    final.append(e)
                    h['outcome'] = 'transmitted'
                    h['collision_count'] = collisions
                    h['events'].append(('transmitted', x, y, z, e, 'leakage'))
                    histories.append(h)
                    if len(sample) < maxTracks:
                        sample.append(h.copy())
                    break
                stepX = (c1 - x) if ux > 0.0 else (c0 - x)
                dist = abs(stepX / ux)
                x = c1 if ux > 0.0 else c0
                y += dist * uy
                z += dist * uz
                continue

            # Free-flight path length s (in cm) along 3D trajectory
            s = -math.log(max(rng.random(), 1e-12)) / st
            if ux > 1e-12:
                sBoundary = (c1 - x) / ux
            elif ux < -1e-12:
                sBoundary = (c0 - x) / ux
            else:
                sBoundary = float('inf')

            if s >= sBoundary and math.isfinite(sBoundary):
                x = c1 if ux > 0.0 else c0
                y += sBoundary * uy
                z += sBoundary * uz
                h['x'].append(x)
                h['y'].append(y)
                h['z'].append(z)
                h['energy_ev'].append(e)
                h['events'].append(('boundary', x, y, z, e, name))
                continue

            xn = x + s * ux
            yn = y + s * uy
            zn = z + s * uz

            if xn >= L:
                frac = (L - x) / ux if ux > 1e-12 else 0.0
                x = L
                y += frac * uy
                z += frac * uz
                transmitted += 1
                final.append(e)
                h['outcome'] = 'transmitted'
                h['collision_count'] = collisions
                h['x'].append(x)
                h['y'].append(y)
                h['z'].append(z)
                h['energy_ev'].append(e)
                h['events'].append(('transmitted', x, y, z, e, 'leakage'))
                histories.append(h)
                if len(sample) < maxTracks:
                    sample.append(h.copy())
                break

            if xn <= 0.0:
                frac = (0.0 - x) / ux if ux < -1e-12 else 0.0
                x = 0.0
                y += frac * uy
                z += frac * uz
                reflected += 1
                final.append(e)
                h['outcome'] = 'reflected'
                h['collision_count'] = collisions
                h['x'].append(x)
                h['y'].append(y)
                h['z'].append(z)
                h['energy_ev'].append(e)
                h['events'].append(('reflected', x, y, z, e, 'leakage'))
                histories.append(h)
                if len(sample) < maxTracks:
                    sample.append(h.copy())
                break

            x, y, z = xn, yn, zn
            hitNuc, mass = ChooseNuclideHit(hits, st, rng)
            if rng.random() < sa / st or ss <= 0.0:
                absorbed += 1
                final.append(e)
                h['outcome'] = 'absorbed'
                h['collision_count'] = collisions
                h['x'].append(x)
                h['y'].append(y)
                h['z'].append(z)
                h['energy_ev'].append(e)
                h['events'].append(('absorbed', x, y, z, e, hitNuc))
                histories.append(h)
                if len(sample) < maxTracks:
                    sample.append(h.copy())
                break

            # Elastic scatter using current neutron energy e (not initial E)
            muCm = SampleScatter(rng, bias=forwardBias)
            phi = 2.0 * math.pi * rng.random()
            A = max(0.5, mass)
            denom = (A + 1.0) ** 2
            ratio = max(0.0, (A * A + 2.0 * A * muCm + 1.0) / denom)
            prevE = e
            newE = max(1e-5, e * ratio)

            mag = math.sqrt(max(1e-15, A * A + 2.0 * A * muCm + 1.0))
            muLab = max(-1.0, min(1.0, (1.0 + A * muCm) / mag))
            ux, uy, uz = RotateVector(ux, uy, uz, muLab, phi)

            kt = max(1e-4, boltzman * T)
            evType = 'scatter'
            if newE < kt:
                u1 = max(1e-12, rng.random())
                u2 = max(1e-12, rng.random())
                newE = max(1e-5, kt * (-math.log(u1) - 0.5 * math.log(u2)))
                if newE > prevE:
                    evType = 'upscat'
            e = newE

            if not thermalReached and e < thermalCutoff:
                thermalReached = True
                thermal += 1

            collisions += 1
            h['collision_count'] = collisions
            h['x'].append(x)
            h['y'].append(y)
            h['z'].append(z)
            h['energy_ev'].append(e)
            h['events'].append((evType, x, y, z, e, hitNuc))
        else:
            final.append(e)
            h['outcome'] = 'step limit'
            h['collision_count'] = collisions
            histories.append(h)

    st0 = CrossSections(StandardiseMaterial(layers[0][0]), E)[2]
    return {
        'transmitted': transmitted,
        'reflected': reflected,
        'absorbed': absorbed,
        'thermalized_neutrons': thermal,
        'final_energies_ev': final,
        'total_thickness_cm': L,
        'layers': layers,
        'sample_tracks': sample,
        'neutron_histories': histories,
        'sigma_t_init': st0,
        'mfp_init_cm': 1.0 / st0 if st0 > 0.0 else float('inf'),
        'geometry_kind': 'Slab',
        'material': layers[0][0] if len(layers) == 1 else f"Multi-layer ({len(layers)} slabs)",
    }


def ShellShape(baseGeometry, scale):
    cx, cy, cz = baseGeometry['center']
    k = baseGeometry['kind']
    g = {'kind': k, 'center': (cx, cy, cz)}
    if k == 'Sphere':
        g['radius'] = baseGeometry['radius'] * scale
    elif k == 'Cuboid':
        hx, hy, hz = baseGeometry['half']
        g['half'] = (hx * scale, hy * scale, hz * scale)
    elif k == 'Ellipsoid':
        rx, ry, rz = baseGeometry['radii']
        g['radii'] = (rx * scale, ry * scale, rz * scale)
    elif k == 'Cylinder':
        g['radius'] = baseGeometry['radius'] * scale
        g['half_height'] = baseGeometry['half_height'] * scale
    elif k == 'Cone':
        g['radius'] = baseGeometry['radius'] * scale
        g['half_height'] = baseGeometry['half_height'] * scale
    return g


def ContainsCoords(p, g):
    x, y, z = p
    cx, cy, cz = g['center']
    dx, dy, dz = x - cx, y - cy, z - cz
    k = g['kind']
    if k == 'Sphere':
        return dx * dx + dy * dy + dz * dz <= g['radius'] ** 2
    if k == 'Cuboid':
        hx, hy, hz = g['half']
        return abs(dx) <= hx and abs(dy) <= hy and abs(dz) <= hz
    if k == 'Ellipsoid':
        rx, ry, rz = g['radii']
        return (dx / rx) ** 2 + (dy / ry) ** 2 + (dz / rz) ** 2 <= 1.0
    if k == 'Cylinder':
        return dx * dx + dy * dy <= g['radius'] ** 2 and abs(dz) <= g['half_height']
    if k == 'Cone':
        # Cone spans dz in [-hh, +hh]: radius = r at dz = -hh, radius = 0 (apex) at dz = +hh
        hh = g['half_height']
        if abs(dz) > hh:
            return False
        rr = g['radius'] * (hh - dz) / (2.0 * hh)
        return dx * dx + dy * dy <= rr * rr
    return False


def ResolveRegion(p, regions):
    """regions is a list of (material_name, geom_dict) ordered innermost-to-outermost."""
    for idx, (matName, geom) in enumerate(regions):
        if ContainsCoords(p, geom):
            return idx, matName, geom
    return None


def Quadratic(a, b, c):
    if abs(a) < 1e-12:
        return [-c / b] if abs(b) > 1e-12 else []
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    q = math.sqrt(disc)
    return [(-b - q) / (2.0 * a), (-b + q) / (2.0 * a)]


def ExitDist(p, d, g):
    px, py, pz = p
    cx, cy, cz = g['center']
    rx, ry, rz = px - cx, py - cy, pz - cz
    ux, uy, uz = d
    ts = []
    k = g['kind']

    if k == 'Sphere':
        r = g['radius']
        ts = Quadratic(
            ux * ux + uy * uy + uz * uz,
            2.0 * (rx * ux + ry * uy + rz * uz),
            rx * rx + ry * ry + rz * rz - r * r,
        )
    elif k == 'Cuboid':
        hx, hy, hz = g['half']
        for q, v, h in ((rx, ux, hx), (ry, uy, hy), (rz, uz, hz)):
            if abs(v) > 1e-12:
                ts.extend([(-q - h) / v, (-q + h) / v])
    elif k == 'Ellipsoid':
        ex, ey, ez = g['radii']
        a = (ux / ex) ** 2 + (uy / ey) ** 2 + (uz / ez) ** 2
        b = 2.0 * (rx * ux / (ex ** 2) + ry * uy / (ey ** 2) + rz * uz / (ez ** 2))
        c = (rx / ex) ** 2 + (ry / ey) ** 2 + (rz / ez) ** 2 - 1.0
        ts = Quadratic(a, b, c)
    elif k == 'Cylinder':
        r = g['radius']
        ts = Quadratic(ux * ux + uy * uy, 2.0 * (rx * ux + ry * uy), rx * rx + ry * ry - r * r)
    elif k == 'Cone':
        # Matches ContainsCoords: R(z') = r * (hh - z') / (2*hh), with z' = rz + t*uz
        r = g['radius']
        hh = g['half_height']
        kk = r / (2.0 * hh)
        w0 = hh - rz
        w1 = -uz
        a = ux * ux + uy * uy - (kk * w1) ** 2
        b = 2.0 * (rx * ux + ry * uy - (kk * kk) * w0 * w1)
        c = rx * rx + ry * ry - (kk * w0) ** 2
        ts = Quadratic(a, b, c)

    if k in ('Cylinder', 'Cone'):
        hh = g['half_height']
        if abs(uz) > 1e-12:
            ts.extend([(-rz - hh) / uz, (-rz + hh) / uz])

    positive = [t for t in ts if t > 1e-7]
    if ContainsCoords(p, g):
        outside = [t for t in positive if not ContainsCoords((px + t * ux, py + t * uy, pz + t * uz), g)]
        return min(outside) if outside else float('inf')

    for t in positive:
        if ContainsCoords((px + t * ux, py + t * uy, pz + t * uz), g):
            return t
    return float('inf')


def SimulateGeometry(
    n,
    g,
    material,
    E,
    isotropicSource=False,
    T=560,
    seed=None,
    forwardBias=0.0,
    regions=None,
    maxTracks=35,
):
    rng = random.Random(seed) if seed is not None else random.Random()
    if not regions:
        regions = [(material, g)]
    prep = {m: StandardiseMaterial(m) for m, _ in regions}

    escaped = 0
    absorbed = 0
    thermal = 0
    hist = []
    final = []
    sample = []
    cx, cy, cz = g['center']

    for i in range(n):
        p = [cx, cy, cz]
        d = Isotropic(rng) if isotropicSource else (0.0, 0.0, 1.0)
        e = E
        collisions = 0
        reached = False
        h = {
            'id': i + 1,
            'x': [cx],
            'y': [cy],
            'z': [cz],
            'energy_ev': [e],
            'events': [('start', cx, cy, cz, e, 'source')],
            'outcome': None,
            'collision_count': 0,
        }

        while collisions < 1000:
            reg = ResolveRegion(p, regions)
            if reg is None:
                escaped += 1
                final.append(e)
                h['outcome'] = 'escaped'
                h['collision_count'] = collisions
                h['x'].append(p[0])
                h['y'].append(p[1])
                h['z'].append(p[2])
                h['energy_ev'].append(e)
                h['events'].append(('escaped', p[0], p[1], p[2], e, 'boundary'))
                hist.append(h)
                if len(sample) < maxTracks:
                    sample.append(h.copy())
                break

            regIdx, regMat, regGeom = reg
            ss, sa, st, hits = CrossSections(prep[regMat], e)
            if st <= 0.0:
                bd = ExitDist(p, d, regGeom)
                if not math.isfinite(bd):
                    escaped += 1
                    final.append(e)
                    h['outcome'] = 'escaped'
                    h['collision_count'] = collisions
                    h['events'].append(('escaped', p[0], p[1], p[2], e, 'boundary'))
                    hist.append(h)
                    if len(sample) < maxTracks:
                        sample.append(h.copy())
                    break
                step = bd + 1e-7
                p = [p[j] + step * d[j] for j in range(3)]
                continue

            bd = ExitDist(p, d, regGeom)
            innerHit = None
            for innerIdx in range(regIdx):
                innerMat, innerGeom = regions[innerIdx]
                distIn = ExitDist(p, d, innerGeom)
                if math.isfinite(distIn) and distIn < bd:
                    probe = tuple(p[j] + (distIn + 1e-6) * d[j] for j in range(3))
                    if ContainsCoords(probe, innerGeom):
                        bd = distIn
                        innerHit = (innerMat, innerGeom)

            length = -math.log(max(rng.random(), 1e-12)) / st

            if length >= bd and math.isfinite(bd):
                step = bd + 1e-7
                p = [p[j] + step * d[j] for j in range(3)]
                h['x'].append(p[0])
                h['y'].append(y := p[1])
                h['z'].append(z := p[2])
                h['energy_ev'].append(e)
                nextLabel = innerHit[0] if innerHit else 'boundary'
                h['events'].append(('boundary', p[0], y, z, e, nextLabel))
                continue

            p = [p[j] + length * d[j] for j in range(3)]
            hitName, mass = ChooseNuclideHit(hits, st, rng)
            if rng.random() < sa / st or ss <= 0.0:
                absorbed += 1
                final.append(e)
                h['outcome'] = 'absorbed'
                h['collision_count'] = collisions
                h['x'].append(p[0])
                h['y'].append(p[1])
                h['z'].append(p[2])
                h['energy_ev'].append(e)
                h['events'].append(('absorbed', p[0], p[1], p[2], e, hitName))
                hist.append(h)
                if len(sample) < maxTracks:
                    sample.append(h.copy())
                break

            d, e, evType = ScatterEvent(d, e, mass, T, rng, forwardBias=forwardBias)
            collisions += 1
            h['collision_count'] = collisions
            h['x'].append(p[0])
            h['y'].append(p[1])
            h['z'].append(p[2])
            h['energy_ev'].append(e)
            h['events'].append((evType, p[0], p[1], p[2], e, hitName))
            if not reached and e < thermalCutoff:
                reached = True
                thermal += 1
        else:
            final.append(e)
            h['outcome'] = 'escape limit'
            h['collision_count'] = collisions
            hist.append(h)

    st = CrossSections(prep[regions[0][0]], E)[2]
    matLabel = (
        regions[0][0]
        if len(regions) == 1
        else f"Multi-region ({len(regions)} shells): " + " -> ".join(m for m, _ in regions)
    )
    return {
        'transmitted': escaped,
        'reflected': 0,
        'absorbed': absorbed,
        'thermalized_neutrons': thermal,
        'final_energies_ev': final,
        'total_thickness_cm': 20,
        'layers': [(m, 20.0 / len(regions)) for m, _ in regions],
        'neutron_histories': hist,
        'sample_tracks': sample,
        'sigma_t_init': st,
        'mfp_init_cm': 1.0 / st if st > 0.0 else float('inf'),
        'geometry': g,
        'regions': regions,
        'geometry_kind': '3D',
        'material': matLabel,
    }


def DrawGeometry(ax, g, regions=None):
    cx, cy, cz = g['center']
    shellList = regions if (regions and len(regions) > 1) else [(None, g)]
    colors = ['#60a5fa', '#cbd5e1', '#f59e0b', '#34d399']

    for rIdx, (_mat, geom) in enumerate(shellList):
        k = geom['kind']
        col = colors[rIdx % len(colors)]
        alpha = 0.14 if len(shellList) > 1 else 0.25

        if k == 'Sphere':
            r = geom['radius']
            u = np.linspace(0, 2 * np.pi, 29)
            v = np.linspace(-np.pi / 2, np.pi / 2, 15)
            X = cx + r * np.outer(np.cos(v), np.cos(u))
            Y = cy + r * np.outer(np.cos(v), np.sin(u))
            Z = cz + r * np.outer(np.sin(v), np.ones_like(u))
            ax.plot_surface(X, Y, Z, color=col, edgecolor='#94a3b8', alpha=alpha, linewidth=0.3)
        elif k == 'Ellipsoid':
            rx, ry, rz = geom['radii']
            u = np.linspace(0, 2 * np.pi, 29)
            v = np.linspace(-np.pi / 2, np.pi / 2, 15)
            X = cx + rx * np.outer(np.cos(v), np.cos(u))
            Y = cy + ry * np.outer(np.cos(v), np.sin(u))
            Z = cz + rz * np.outer(np.sin(v), np.ones_like(u))
            ax.plot_surface(X, Y, Z, color=col, edgecolor='#94a3b8', alpha=alpha, linewidth=0.3)
        elif k == 'Cuboid':
            hx, hy, hz = geom['half']
            verts = [
                [(cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz)],
                [(cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz), (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz)],
                [(cx - hx, cy - hy, cz - hz), (cx - hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz + hz), (cx - hx, cy - hy, cz + hz)],
                [(cx + hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz - hz), (cx + hx, cy + hy, cz + hz), (cx + hx, cy - hy, cz + hz)],
            ]
            ax.add_collection3d(Poly3DCollection(verts, facecolor=col, edgecolor='#475569', alpha=alpha, linewidth=0.7))
        elif k in ('Cylinder', 'Cone'):
            r = geom['radius']
            hh = geom['half_height']
            theta = np.linspace(0, 2 * np.pi, 29)
            if k == 'Cylinder':
                X = np.array([[cx + r * np.cos(t) for t in theta], [cx + r * np.cos(t) for t in theta]])
                Y = np.array([[cy + r * np.sin(t) for t in theta], [cy + r * np.sin(t) for t in theta]])
                Z = np.array([[cz - hh] * 29, [cz + hh] * 29])
                ax.plot_surface(X, Y, Z, color=col, edgecolor='#94a3b8', alpha=alpha, linewidth=0.3)
                ax.plot(cx + r * np.cos(theta), cy + r * np.sin(theta), np.full(29, cz + hh), color='#475569', alpha=0.7, linewidth=0.8)
            else:
                # Base of radius r at z = cz - hh, apex at z = cz + hh
                X = np.array([cx + r * np.cos(theta), np.full(29, cx)])
                Y = np.array([cy + r * np.sin(theta), np.full(29, cy)])
                Z = np.array([np.full(29, cz - hh), np.full(29, cz + hh)])
                ax.plot_surface(X, Y, Z, color=col, edgecolor='#94a3b8', alpha=alpha, linewidth=0.3)
            ax.plot(cx + r * np.cos(theta), cy + r * np.sin(theta), np.full(29, cz - hh), color='#475569', alpha=0.7, linewidth=0.8)


def ParseMaterialLayers(rawText, defaultMat, multiMat=True):
    """Parse '10' or '4, 6' into [(material_name, thickness), ...]."""
    parts = [p.strip() for p in rawText.split(',') if p.strip()]
    if not parts:
        raise ValueError('Empty slab thickness')
    thicknesses = [float(p) for p in parts]
    if any(t <= 0 for t in thicknesses):
        raise ValueError('Non-positive thickness')
    matNames = list(materials)
    startIdx = matNames.index(defaultMat) if defaultMat in matNames else 0
    if not multiMat or len(thicknesses) == 1:
        return [(defaultMat, t) for t in thicknesses]
    return [(matNames[(startIdx + i) % len(matNames)], t) for i, t in enumerate(thicknesses)]


def BuildRegions(baseGeom, primaryMat, multiMat=False, shellCount=2, outerMaterial=None, shellThickness=None):
    """Build innermost-to-outermost regions for 3D geometry."""
    if not multiMat or shellCount <= 1:
        return [(primaryMat, baseGeom)]
    if shellThickness is not None:
        thickness = float(shellThickness)
        innerGeom = dict(baseGeom)
        kind = baseGeom['kind']
        if kind == 'Sphere':
            innerGeom['radius'] = baseGeom['radius'] - thickness
            valid = innerGeom['radius'] > 0.0
        elif kind == 'Cuboid':
            innerGeom['half'] = tuple(v - thickness for v in baseGeom['half'])
            valid = all(v > 0.0 for v in innerGeom['half'])
        elif kind == 'Ellipsoid':
            innerGeom['radii'] = tuple(v - thickness for v in baseGeom['radii'])
            valid = all(v > 0.0 for v in innerGeom['radii'])
        elif kind in ('Cylinder', 'Cone'):
            innerGeom['radius'] = baseGeom['radius'] - thickness
            innerGeom['half_height'] = baseGeom['half_height'] - thickness
            valid = innerGeom['radius'] > 0.0 and innerGeom['half_height'] > 0.0
        else:
            valid = False
        if not valid:
            raise ValueError('Layer 2 thickness must leave a positive inner region.')
        return [(primaryMat, innerGeom), (outerMaterial or primaryMat, baseGeom)]

    matNames = list(materials)
    startIdx = matNames.index(primaryMat) if primaryMat in matNames else 0
    regions = []
    for k in range(shellCount):
        scale = (k + 1) / shellCount
        m = matNames[(startIdx + k) % len(matNames)]
        regions.append((m, ShellShape(baseGeom, scale)))
    return regions


def Percentile(buckets, centers):
    xs, means, p10, p90 = [], [], [], []
    for i, vals in enumerate(buckets):
        if vals:
            s = sorted(vals)
            xs.append(centers[i])
            means.append(sum(s) / len(s))
            p10.append(s[int(0.10 * (len(s) - 1))])
            p90.append(s[int(0.90 * (len(s) - 1))])
    return xs, means, p10, p90


def BinUncertainty(count, nTot):
    if nTot <= 0:
        return 0.0
    p = count / nTot
    return 100.0 * math.sqrt(max(0.0, p * (1.0 - p) / nTot))


def RunGUI():
    root = tk.Tk()
    root.title('Neutron Transport Monte Carlo')
    root.geometry('1320x900')
    # root.geometry('1440x960') 

    style = ttk.Style(root)
    style.configure('CardTitle.TLabel', font=('Segoe UI', 9))
    style.configure('CardVal.TLabel', font=('Segoe UI', 11, 'bold'))
    style.configure('XsInfo.TLabel', font=('Segoe UI', 9))
    # style.theme_use('clam')

    main = ttk.Frame(root, padding=8)
    main.pack(fill=tk.BOTH, expand=True)

    # Top parameter panel
    ctrl = ttk.LabelFrame(main, text='Simulation Parameters', padding=8)
    ctrl.pack(fill=tk.X)

    labelsR0 = [
        ('Neutrons', 'N', '1000'),
        ('Slab / Size X (cm)', 'sx', '10'),
        ('Size Y (cm)', 'sy', '10'),
        ('Size Z (cm)', 'sz', '10'),
        ('Temp (K)', 'T', '560'),
        ('Custom E (eV)', 'E_custom', '1e6'),
    ]
    entries = {}
    for i, (label, key, default) in enumerate(labelsR0):
        ttk.Label(ctrl, text=label + ':').grid(row=0, column=2 * i, sticky='w', padx=(6, 2), pady=3)
        entry = ttk.Entry(ctrl, width=9)
        entry.insert(0, default)
        entry.grid(row=0, column=2 * i + 1, padx=(0, 6), pady=3)
        entries[key] = entry

    ttk.Label(ctrl, text='Geometry:').grid(row=1, column=0, sticky='w', padx=(6, 2), pady=4)
    cmbGeom = ttk.Combobox(
        ctrl,
        state='readonly',
        values=['1D Slab', 'Sphere', 'Cuboid', 'Ellipsoid', 'Cylinder', 'Cone'],
        width=12,
    )
    cmbGeom.set('1D Slab')
    cmbGeom.grid(row=1, column=1, padx=(0, 6), pady=4)

    ttk.Label(ctrl, text='Material:').grid(row=1, column=2, sticky='w', padx=(6, 2), pady=4)
    cmbMat = ttk.Combobox(ctrl, state='readonly', values=list(materials), width=20)
    cmbMat.set('Light Water (H2O)')
    cmbMat.grid(row=1, column=3, padx=(0, 6), pady=4)

    ttk.Label(ctrl, text='Source:').grid(row=1, column=4, sticky='w', padx=(6, 2), pady=4)
    cmbSource = ttk.Combobox(ctrl, state='readonly', values=list(sources), width=20)
    cmbSource.set('Fission Fast (2 MeV)')
    cmbSource.grid(row=1, column=5, padx=(0, 6), pady=4)

    ttk.Label(ctrl, text='Seed:').grid(row=1, column=6, sticky='w', padx=(6, 2), pady=4)
    entSeed = ttk.Entry(ctrl, width=8)
    entSeed.insert(0, '42')
    entSeed.grid(row=1, column=7, padx=(0, 6), pady=4)

    ttk.Label(ctrl, text='CM Bias:').grid(row=1, column=8, sticky='w', padx=(6, 2), pady=4)
    entBias = ttk.Entry(ctrl, width=6)
    entBias.insert(0, '0.0')
    entBias.grid(row=1, column=9, padx=(0, 6), pady=4)

    iso = tk.BooleanVar(value=False)
    multiMatVar = tk.BooleanVar(value=True)
    # var_variance_red = tk.BooleanVar(value=False)  
    ttk.Checkbutton(ctrl, text='Isotropic', variable=iso).grid(row=2, column=0, columnspan=2, sticky='w', padx=6, pady=2)
    ttk.Checkbutton(ctrl, text='Use Layer 2 / outer shell', variable=multiMatVar, command=lambda: SyncState()).grid(
        row=2, column=2, columnspan=2, sticky='w', padx=6, pady=2
    )

    ttk.Label(ctrl, text='Layer 2 material:').grid(row=3, column=0, sticky='w', padx=(6, 2), pady=3)
    cmbMat2 = ttk.Combobox(ctrl, state='readonly', values=list(materials), width=20)
    cmbMat2.set(next((name for name in materials if name != cmbMat.get()), cmbMat.get()))
    cmbMat2.grid(row=3, column=1, padx=(0, 8), pady=3, sticky='w')

    ttk.Label(ctrl, text='Layer 2 / shell thickness (cm):').grid(row=3, column=2, sticky='w', padx=(6, 2), pady=3)
    entLayer2 = ttk.Entry(ctrl, width=9)
    entLayer2.insert(0, '2.0')
    entLayer2.grid(row=3, column=3, padx=(0, 8), pady=3, sticky='w')

    xsVar = tk.StringVar(value='Σs: — | Σa: — | Σt: — | λ: —')
    ttk.Label(ctrl, textvariable=xsVar, style='XsInfo.TLabel').grid(
        row=2, column=4, columnspan=5, sticky='w', padx=6, pady=2
    )

    btnFrame = ttk.Frame(ctrl)
    btnFrame.grid(row=2, column=9, columnspan=3, sticky='e', padx=4, pady=2)

    statusVar = tk.StringVar(value='Ready')
    ttk.Label(main, textvariable=statusVar).pack(fill=tk.X, pady=(2, 0))

    kpiBar = ttk.Frame(main)
    kpiBar.pack(fill=tk.X, pady=(4, 2))
    kpiVars = {}
    for title, key in [
        ('Transmitted / Escaped', 'trans'),
        ('Reflected', 'refl'),
        ('Absorbed', 'abs'),
        ('Thermalized (<1 eV)', 'therm'),
        ('Init MFP (cm)', 'mfp'),
    ]:
        box = ttk.LabelFrame(kpiBar, text=title, padding=(8, 4))
        box.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=3)
        var = tk.StringVar(value='—')
        ttk.Label(box, textvariable=var, style='CardVal.TLabel').pack(anchor='w')
        kpiVars[key] = var

    # Notebook with tabs
    notebook = ttk.Notebook(main)
    notebook.pack(fill=tk.BOTH, expand=True, pady=6)

    tabDash = ttk.Frame(notebook, padding=6)
    notebook.add(tabDash, text='Energy & Depth Dashboard')

    fig = Figure(figsize=(11.5, 6.4), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=tabDash)
    NavigationToolbar2Tk(canvas, tabDash).update()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    tabTracks = ttk.Frame(notebook, padding=6)
    notebook.add(tabTracks, text='3D Interaction Tracks')

    trackControls = ttk.Frame(tabTracks, padding=(4, 2))
    trackControls.pack(fill=tk.X)
    ttk.Label(trackControls, text='Tracks to display:').pack(side=tk.LEFT, padx=(2, 5))
    trackCountVar = tk.StringVar(value='35')
    spnTrackCount = ttk.Spinbox(
        trackControls,
        from_=1,
        to=10000,
        increment=5,
        width=7,
        textvariable=trackCountVar,
    )
    spnTrackCount.pack(side=tk.LEFT, padx=(0, 8))

    figTracks = Figure(figsize=(10.5, 5.8), dpi=100)
    axTrack = figTracks.add_subplot(111, projection='3d')
    canvasTracks = FigureCanvasTkAgg(figTracks, master=tabTracks)
    NavigationToolbar2Tk(canvasTracks, tabTracks).update()
    canvasTracks.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # Neutron History Inspector tab
    tabHist = ttk.Frame(notebook, padding=6)
    notebook.add(tabHist, text='Neutron Inspector')

    histTop = ttk.Frame(tabHist)
    histTop.pack(fill=tk.X, pady=(0, 6))
    ttk.Label(histTop, text='Filter outcome:').pack(side=tk.LEFT, padx=(0, 4))
    cmbFilter = ttk.Combobox(
        histTop,
        state='readonly',
        values=['all', 'transmitted', 'escaped', 'reflected', 'absorbed', 'step limit'],
        width=16,
    )
    cmbFilter.set('all')
    cmbFilter.pack(side=tk.LEFT, padx=(0, 10))
    ttk.Button(histTop, text='Export CSV', command=lambda: Export()).pack(side=tk.RIGHT)
    # ttk.Button(hist_top, text='Plot Selected Track', command=...).pack(side=tk.RIGHT, padx=(0, 6))

    histSplit = ttk.PanedWindow(tabHist, orient=tk.HORIZONTAL)
    histSplit.pack(fill=tk.BOTH, expand=True)

    treeFrame = ttk.Frame(histSplit)
    cols = ('id', 'outcome', 'collisions', 'final_ev')
    histTree = ttk.Treeview(treeFrame, columns=cols, show='headings', height=18)
    histTree.heading('id', text='Neutron #')
    histTree.heading('outcome', text='Outcome')
    histTree.heading('collisions', text='Collisions')
    histTree.heading('final_ev', text='Final E (eV)')
    histTree.column('id', width=80, anchor='center')
    histTree.column('outcome', width=120, anchor='center')
    histTree.column('collisions', width=90, anchor='center')
    histTree.column('final_ev', width=130, anchor='e')
    histScroll = ttk.Scrollbar(treeFrame, orient=tk.VERTICAL, command=histTree.yview)
    histTree.configure(yscrollcommand=histScroll.set)
    histTree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    histScroll.pack(side=tk.RIGHT, fill=tk.Y)
    histSplit.add(treeFrame, weight=1)

    detailFrame = ttk.LabelFrame(histSplit, text='Event Log', padding=6)
    eventTxt = tk.Text(detailFrame, wrap=tk.NONE, width=65, height=18, font=('Consolas', 9))
    eventTxt.pack(fill=tk.BOTH, expand=True)
    histSplit.add(detailFrame, weight=2)

    # Custom Material Editor tab
    tabMats = ttk.Frame(notebook, padding=8)
    notebook.add(tabMats, text='Materials & Cross Sections')

    matForm = ttk.LabelFrame(tabMats, text='Add / Update Material', padding=8)
    matForm.pack(fill=tk.X, pady=(0, 8))

    ttk.Label(matForm, text='Name:').grid(row=0, column=0, sticky='w', padx=4, pady=3)
    entMName = ttk.Entry(matForm, width=22)
    entMName.insert(0, 'Borated Water')
    entMName.grid(row=0, column=1, padx=4, pady=3)

    ttk.Label(matForm, text='Density (g/cm³):').grid(row=0, column=2, sticky='w', padx=4, pady=3)
    entMRho = ttk.Entry(matForm, width=10)
    entMRho.insert(0, '1.02')
    entMRho.grid(row=0, column=3, padx=4, pady=3)

    ttk.Label(matForm, text='Molar Mass (g/mol):').grid(row=0, column=4, sticky='w', padx=4, pady=3)
    entMMol = ttk.Entry(matForm, width=10)
    entMMol.insert(0, '18.5')
    entMMol.grid(row=0, column=5, padx=4, pady=3)

    ttk.Label(matForm, text='Nuclide properties').grid(
        row=1, column=0, columnspan=6, sticky='w', padx=4, pady=(8, 2)
    )
    nucFields = [
        ('Nuclide', 'name', 12, 'H-1'),
        ('Stoich.', 'stoich', 8, '2'),
        ('Mass (amu)', 'mass', 10, '0.999'),
        ('σₛ (barns)', 'scatter', 10, '20.5'),
        ('σₐ (barns)', 'absorb', 10, '0.332'),
        ('Abs. exp.', 'exp', 9, '0.5'),
    ]
    nucEntries = {}
    for column, (label, key, width, default) in enumerate(nucFields):
        ttk.Label(matForm, text=label).grid(row=2, column=column, sticky='w', padx=4)
        entry = ttk.Entry(matForm, width=width)
        entry.insert(0, default)
        entry.grid(row=3, column=column, sticky='ew', padx=4, pady=(0, 4))
        nucEntries[key] = entry

    nucTable = ttk.Treeview(
        matForm,
        columns=('name', 'stoich', 'mass', 'scatter', 'absorb', 'exp'),
        show='headings',
        height=5,
        selectmode='browse',
    )
    for column, (label, key, width, _default) in enumerate(nucFields):
        nucTable.heading(key, text=label)
        nucTable.column(key, width=max(70, width * 8), anchor='w' if column == 0 else 'e')
    nucTable.grid(row=4, column=0, columnspan=6, sticky='ew', padx=4, pady=4)

    nucButtons = ttk.Frame(matForm)
    nucButtons.grid(row=5, column=0, columnspan=6, sticky='w', padx=4, pady=(2, 4))

    matListBox = tk.Text(tabMats, height=14, font=('Consolas', 9))
    matListBox.pack(fill=tk.BOTH, expand=True)

    state = {'last_res': None, 'history_map': {}}

    def RefreshMaterials():
        cmbMat['values'] = list(materials)
        cmbMat2['values'] = list(materials)
        if cmbMat.get() not in materials and materials:
            cmbMat.set(next(iter(materials)))
        if cmbMat2.get() not in materials and materials:
            cmbMat2.set(next((name for name in materials if name != cmbMat.get()), cmbMat.get()))
        lines = []
        for mname, (rho, mm, nucs) in materials.items():
            lines.append(f"{mname}  |  rho={rho} g/cm3, M={mm} g/mol")
            for nuc, st, mass, ssB, saB, exp in nucs:
                lines.append(f"    - {nuc}: stoich={st}, A={mass}, sig_s={ssB} b, sig_a={saB} b, exp={exp}")
            lines.append('')
        matListBox.delete('1.0', tk.END)
        matListBox.insert('1.0', '\n'.join(lines))
        UpdateSummary()

    def SaveCustomMaterial():
        mname = entMName.get().strip()
        try:
            rho = float(entMRho.get())
            mm = float(entMMol.get())
            if not mname or rho <= 0 or mm <= 0:
                raise ValueError
            parsedNucs = []
            for row in nucTable.get_children():
                nucId, stV, massV, ssV, saV, expV = nucTable.item(row, 'values')
                stV, massV, ssV, saV, expV = map(float, (stV, massV, ssV, saV, expV))
                if not nucId.strip() or stV <= 0 or massV <= 0 or ssV < 0 or saV < 0:
                    raise ValueError
                parsedNucs.append((nucId, stV, massV, ssV, saV, expV))
            if not parsedNucs:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                'Invalid Material',
                'Enter a material name, positive density and molar mass, and at least one valid nuclide row.',
            )
            return

        materials[mname] = (rho, mm, parsedNucs)
        # TODO: persist custom materials to a local JSON file
        cmbMat.set(mname)
        RefreshMaterials()
        statusVar.set(f'Saved material "{mname}".')

    def ClearCustomMaterial():
        for entry in nucEntries.values():
            entry.delete(0, tk.END)
        nucTable.selection_remove(nucTable.selection())
        nucEntries['name'].focus_set()

    def UpdateNuclide():
        name = nucEntries['name'].get().strip()
        try:
            values = (
                name,
                f"{float(nucEntries['stoich'].get()):g}",
                f"{float(nucEntries['mass'].get()):g}",
                f"{float(nucEntries['scatter'].get()):g}",
                f"{float(nucEntries['absorb'].get()):g}",
                f"{float(nucEntries['exp'].get()):g}",
            )
            if not name or float(values[1]) <= 0 or float(values[2]) <= 0 or float(values[3]) < 0 or float(values[4]) < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror('Invalid Nuclide', 'Enter a nuclide name, positive stoichiometry/mass, and non-negative cross sections.')
            return

        selected = nucTable.selection()
        if selected:
            nucTable.item(selected[0], values=values)
        else:
            nucTable.insert('', tk.END, values=values)
        ClearCustomMaterial()

    def LoadNuclide(_event=None):
        selected = nucTable.selection()
        if not selected:
            return
        values = nucTable.item(selected[0], 'values')
        for key, value in zip(('name', 'stoich', 'mass', 'scatter', 'absorb', 'exp'), values):
            entry = nucEntries[key]
            entry.delete(0, tk.END)
            entry.insert(0, value)

    def RemoveNuclide():
        for row in nucTable.selection():
            nucTable.delete(row)
        ClearCustomMaterial()

    nucTable.bind('<<TreeviewSelect>>', LoadNuclide)
    ttk.Button(nucButtons, text='Add / Update Nuclide', command=UpdateNuclide).pack(side=tk.LEFT, padx=(0, 5))
    ttk.Button(nucButtons, text='Remove Selected', command=RemoveNuclide).pack(side=tk.LEFT, padx=5)
    ttk.Button(nucButtons, text='Clear Fields', command=ClearCustomMaterial).pack(side=tk.LEFT, padx=5)
    ttk.Button(nucButtons, text='Save Material', command=SaveCustomMaterial).pack(side=tk.LEFT, padx=(12, 4))

    for values in (
        ('H-1', '2', '0.999', '20.5', '0.332', '0.5'),
        ('O-16', '1', '15.858', '3.76', '0.00019', '0.5'),
        ('B-10', '0.02', '9.927', '2.2', '3835', '0.5'),
    ):
        nucTable.insert('', tk.END, values=values)

    def SourceEnergy():
        srcChoice = cmbSource.get()
        if srcChoice == 'Custom (eV)':
            try:
                val = float(entries['E_custom'].get())
                return val if val > 0 else 1e6
            except ValueError:
                return 1e6
        return sources[srcChoice]

    def UpdateSummary(*_args):
        mname = cmbMat.get()
        if mname not in materials:
            xsVar.set('Σs: — | Σa: — | Σt: — | λ: —')
            return
        e0 = SourceEnergy()
        ss, sa, st, _ = CrossSections(StandardiseMaterial(mname), e0)
        mfp = (1.0 / st) if st > 0 else float('inf')
        mfpStr = f'{mfp:.3f} cm' if math.isfinite(mfp) else '∞'
        xsVar.set(f'Σs: {ss:.3e} cm⁻¹ | Σa: {sa:.3e} cm⁻¹ | Σt: {st:.3e} cm⁻¹ | λ: {mfpStr}')

    def SyncState(*_args):
        kind = cmbGeom.get()
        src = cmbSource.get()
        useLayer2 = multiMatVar.get()
        entries['sy'].config(state='normal' if kind in ('Cuboid', 'Ellipsoid') else 'disabled')
        entries['sz'].config(state='normal' if kind in ('Cuboid', 'Ellipsoid', 'Cylinder', 'Cone') else 'disabled')
        # entries['sy'].config(state='normal' if kind != '1D Slab' else 'disabled')
        entries['E_custom'].config(state='normal' if src == 'Custom (eV)' else 'disabled')
        cmbMat2.config(state='readonly' if useLayer2 else 'disabled')
        entLayer2.config(state='normal' if useLayer2 else 'disabled')
        UpdateSummary()

    cmbGeom.bind('<<ComboboxSelected>>', SyncState)
    cmbMat.bind('<<ComboboxSelected>>', SyncState)
    cmbSource.bind('<<ComboboxSelected>>', SyncState)
    entries['E_custom'].bind('<KeyRelease>', UpdateSummary)

    def FillInspector(res):
        histTree.delete(*histTree.get_children())
        eventTxt.delete('1.0', tk.END)
        state['history_map'] = {}
        if not res:
            return
        flt = cmbFilter.get()
        for h in res['neutron_histories']:
            if flt != 'all' and h['outcome'] != flt:
                continue
            finalE = h['energy_ev'][-1] if h['energy_ev'] else 0.0
            iid = str(h['id'])
            state['history_map'][iid] = h
            histTree.insert('', tk.END, iid=iid, values=(h['id'], h['outcome'], h['collision_count'], f'{finalE:.4e}'))

    def SelectedHistory(_event=None):
        sel = histTree.selection()
        eventTxt.delete('1.0', tk.END)
        if not sel:
            return
        h = state['history_map'].get(sel[0])
        if not h:
            return
        lines = [f"Neutron #{h['id']} | Outcome: {h['outcome']} | Collisions: {h['collision_count']}", '-' * 68]
        for idx, (evType, x, y, z, evE, info) in enumerate(h['events']):
            lines.append(f"{idx:02d}  {evType:<11s}  E={evE:.4e} eV  pos=({x:6.2f}, {y:6.2f}, {z:6.2f})  [{info}]")
        eventTxt.insert('1.0', '\n'.join(lines))

    histTree.bind('<<TreeviewSelect>>', SelectedHistory)
    cmbFilter.bind('<<ComboboxSelected>>', lambda _e: FillInspector(state['last_res']))

    def Export():
        res = state['last_res']
        if not res:
            messagebox.showinfo('No Data', 'Run a simulation before exporting CSV.')
            return
        path = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV Files', '*.csv')],
            initialfile='neutron_transport_histories.csv',
        )
        if not path:
            return
        try:
            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['neutron_id', 'outcome', 'collisions', 'final_energy_ev', 'steps'])
                for h in res['neutron_histories']:
                    fe = h['energy_ev'][-1] if h['energy_ev'] else 0.0
                    writer.writerow([h['id'], h['outcome'], h['collision_count'], f'{fe:.6e}', len(h['events'])])
            statusVar.set(f'Exported {len(res["neutron_histories"])} histories to {path}')
        except OSError as exc:
            messagebox.showerror('Export Error', f'Could not write CSV: {exc}')

    def RenderTracks(res):
        figTracks.clear()
        if res is None:
            axTrack = figTracks.add_subplot(111, projection='3d')
            axTrack.set_xlabel('x (cm)')
            axTrack.set_ylabel('y (cm)')
            axTrack.set_zlabel('z (cm)')
            figTracks.tight_layout()
            canvasTracks.draw_idle()
            return

        try:
            trackCount = max(1, int(trackCountVar.get()))
        except ValueError:
            trackCount = 35
        tracks = res['neutron_histories'][:trackCount]

        if res['geometry_kind'] == '3D':
            axTrack = figTracks.add_subplot(111, projection='3d')
            DrawGeometry(axTrack, res['geometry'], regions=res.get('regions'))
            for h in tracks:
                axTrack.plot(h['x'], h['y'], h['z'], lw=0.85, alpha=0.7)
            axTrack.set_title(f"3D {res['geometry']['kind']} — {res['material']}")
            axTrack.set_xlabel('x (cm)')
            axTrack.set_ylabel('y (cm)')
            axTrack.set_zlabel('z (cm)')
        else:
            ax1d = figTracks.add_subplot(111)
            L = max(res['total_thickness_cm'], 1e-3)
            ax1d.axvspan(0.0, L, color='#e2e8f0', alpha=0.45, label='Slab domain')
            ax1d.axvline(0.0, color='#475569', ls='--', lw=1.2)
            ax1d.axvline(L, color='#475569', ls='--', lw=1.2)

            if len(res.get('layers', [])) > 1:
                cum = 0.0
                for _m, thick in res['layers'][:-1]:
                    cum += thick
                    ax1d.axvline(cum, color='#334155', ls=':', lw=1.2)

            for idx, h in enumerate(tracks):
                yLane = idx + 1
                ax1d.plot(h['x'], [yLane] * len(h['x']), lw=0.9, alpha=0.65, color='#334155')
                for evType, ex, _ey, _ez, _evE, _info in h['events']:
                    if evType in ('scatter', 'upscat'):
                        ax1d.scatter([ex], [yLane], color='#2563eb', s=14, zorder=3)
                    elif evType == 'absorbed':
                        ax1d.scatter([ex], [yLane], color='#dc2626', marker='x', s=24, zorder=4)
                    elif evType in ('transmitted', 'reflected'):
                        ax1d.scatter([ex], [yLane], color='#059669', marker='o', s=20, zorder=4)

            ax1d.set_xlim(-0.05 * L, 1.05 * L)
            ax1d.set_ylim(0, max(len(tracks) + 1, 2))
            ax1d.set_yticks([])
            ax1d.set_xlabel('Depth x (cm)')
            ax1d.set_ylabel('Sample history')
            ax1d.set_title(f"1D Slab Event & Depth View — {res['material']}")
            ax1d.grid(True, axis='x', ls='--', alpha=0.35)

        figTracks.tight_layout()
        canvasTracks.draw_idle()

    def RefreshTrackCount(*_args):
        if state['last_res'] is None:
            return
        RenderTracks(state['last_res'])

    trackCountVar.trace_add('write', RefreshTrackCount)
    spnTrackCount.configure(command=RefreshTrackCount)
    spnTrackCount.bind('<Return>', RefreshTrackCount)
    spnTrackCount.bind('<FocusOut>', RefreshTrackCount)

    def Render(res):
        state['last_res'] = res
        is3d = res['geometry_kind'] == '3D'
        histories = res['neutron_histories']
        bins = 24
        # bins = 40  # too noisy on 1000-neutron runs; 24 keeps 10-90% bands legible

        nTot = max(1, len(histories))
        mfp = res['mfp_init_cm']
        for kCnt, kKey in [('transmitted', 'trans'), ('reflected', 'refl'), ('absorbed', 'abs'), ('thermalized_neutrons', 'therm')]:
            cnt = res[kCnt]
            pct = 100.0 * cnt / nTot
            se = BinUncertainty(cnt, nTot)
            kpiVars[kKey].set(f'{cnt} ({pct:.1f}% ± {se:.1f}%)')
        kpiVars['mfp'].set(f'{mfp:.2f}' if math.isfinite(mfp) else '∞')

        if is3d:
            maxPos = max(
                (math.sqrt(x * x + y * y + z * z) for h in histories for x, y, z in zip(h['x'], h['y'], h['z'])),
                default=10.0,
            )
            maxPos = max(maxPos, 1e-3)
            posLabel = 'Radius r (cm)'
        else:
            maxPos = max(res['total_thickness_cm'], 1e-3)
            posLabel = 'Depth x (cm)'

        width = maxPos / bins
        centers = [(i + 0.5) * width for i in range(bins)]
        scatterBins = [0] * bins
        absorbBins = [0] * bins
        energyByPos = [[] for _ in range(bins)]
        energyByColl = {}

        for h in histories:
            for cIdx, (x, y, z, ev) in enumerate(zip(h['x'], h['y'], h['z'], h['energy_ev'])):
                pos = math.sqrt(x * x + y * y + z * z) if is3d else x
                bi = min(bins - 1, max(0, int(pos / width)))
                energyByPos[bi].append(max(1e-5, ev))
                if cIdx <= 40:
                    energyByColl.setdefault(cIdx, []).append(max(1e-5, ev))

            for evType, x, y, z, _ev, _nuc in h['events']:
                if evType in ('scatter', 'upscat', 'absorbed'):
                    pos = math.sqrt(x * x + y * y + z * z) if is3d else x
                    bi = min(bins - 1, max(0, int(pos / width)))
                    if evType in ('scatter', 'upscat'):
                        scatterBins[bi] += 1
                    else:
                        absorbBins[bi] += 1

        fig.clear()
        axPos = fig.add_subplot(221)
        axE = fig.add_subplot(222)
        axEd = fig.add_subplot(223)
        axEc = fig.add_subplot(224)

        # 1. Reactions vs. Depth / Radius
        axPos.bar(centers, scatterBins, width=width * 0.85, color='#3182ce', alpha=0.85, label='Scatter')
        axPos.bar(centers, absorbBins, width=width * 0.85, bottom=scatterBins, color='#c53030', alpha=0.85, label='Absorb')
        if not is3d and len(res['layers']) > 1:
            cum = 0.0
            for _m, thick in res['layers'][:-1]:
                cum += thick
                axPos.axvline(cum, color='#334155', ls=':', lw=1.1)
        axPos.set_title(f'Reactions vs. {posLabel}')
        axPos.set_xlabel(posLabel)
        axPos.set_ylabel('Event count')
        axPos.legend(fontsize=8)
        axPos.grid(True, ls='--', alpha=0.35)

        # 2. Terminal Energy Distribution
        loge = [math.log10(max(1e-5, e)) for e in res['final_energies_ev']]
        if loge:
            axE.hist(loge, bins=25, color='#2f855a', edgecolor='#1c4532', alpha=0.85)
        axE.axvline(math.log10(thermalCutoff), color='#d69e2e', ls='--', lw=1.2, label='1 eV cutoff')
        axE.set_title('Terminal Energy Distribution')
        axE.set_xlabel(r'$\log_{10}(E / \mathrm{eV})$')
        axE.set_ylabel('Neutrons')
        axE.legend(fontsize=8)
        axE.grid(True, ls='--', alpha=0.35)

        # 3. Energy vs. Depth / Radius (log10 eV)
        logPosBuckets = [[math.log10(v) for v in b] for b in energyByPos]
        xsP, meanP, p10P, p90P = Percentile(logPosBuckets, centers)
        if xsP:
            axEd.plot(xsP, meanP, color='#2b6cb0', lw=1.8, marker='o', markersize=3.5, label=r'Mean $\log_{10} E$')
            axEd.fill_between(xsP, p10P, p90P, color='#3182ce', alpha=0.18, label='10–90% spread')
        if not is3d and len(res['layers']) > 1:
            cum = 0.0
            for _m, thick in res['layers'][:-1]:
                cum += thick
                axEd.axvline(cum, color='#334155', ls=':', lw=1.1)
        axEd.set_title(f'Energy vs. {posLabel}')
        axEd.set_xlabel(posLabel)
        axEd.set_ylabel(r'$\log_{10}(E / \mathrm{eV})$')
        axEd.legend(fontsize=8)
        axEd.grid(True, ls='--', alpha=0.35)

        # 4. Energy vs. Collision Index
        collIndices = sorted(energyByColl)
        logCollBuckets = [[math.log10(v) for v in energyByColl[k]] for k in collIndices]
        xsC, meanC, p10C, p90C = Percentile(logCollBuckets, collIndices)
        if xsC:
            axEc.plot(xsC, meanC, color='#805ad5', lw=1.8, marker='o', markersize=3.5, label=r'Mean $\log_{10} E$')
            axEc.fill_between(xsC, p10C, p90C, color='#9f7aea', alpha=0.18, label='10–90% spread')
        axEc.set_title('Energy vs. Collision Number')
        axEc.set_xlabel('Collision index')
        axEc.set_ylabel(r'$\log_{10}(E / \mathrm{eV})$')
        axEc.legend(fontsize=8)
        axEc.grid(True, ls='--', alpha=0.35)

        fig.tight_layout()
        canvas.draw_idle()
        RenderTracks(res)
        FillInspector(res)

    def ClearPlots():
        state['last_res'] = None
        fig.clear()
        canvas.draw_idle()
        RenderTracks(None)
        FillInspector(None)
        for var in kpiVars.values():
            var.set('—')
        statusVar.set('Cleared results.')

    def Run():
        mat = cmbMat.get()
        srcChoice = cmbSource.get()
        kind = cmbGeom.get()

        try:
            n = int(float(entries['N'].get()))
            T = float(entries['T'].get())
            bias = float(entBias.get())
            seedRaw = entSeed.get().strip()
            seed = int(seedRaw) if seedRaw != '' else None
            useLayer2 = multiMatVar.get()
            layer2Mat = cmbMat2.get()
            layer2Thickness = float(entLayer2.get()) if useLayer2 else 0.0
            if n <= 0 or T <= 0 or not (-0.85 <= bias <= 0.85):
                raise ValueError
            if useLayer2 and (layer2Mat not in materials or layer2Thickness <= 0.0):
                raise ValueError
            if srcChoice == 'Custom (eV)':
                E0 = float(entries['E_custom'].get())
                if E0 <= 0:
                    raise ValueError
            else:
                E0 = sources[srcChoice]

            if kind == '1D Slab':
                layer1Thickness = float(entries['sx'].get())
                if layer1Thickness <= 0.0:
                    raise ValueError
                layers = [(mat, layer1Thickness)]
                if useLayer2:
                    layers.append((layer2Mat, layer2Thickness))
            else:
                sx = float(entries['sx'].get())
                sy = float(entries['sy'].get()) if kind in ('Cuboid', 'Ellipsoid') else sx
                sz = float(entries['sz'].get()) if kind in ('Cuboid', 'Ellipsoid', 'Cylinder', 'Cone') else sx
                if min(sx, sy, sz) <= 0:
                    raise ValueError
                g = {'kind': kind, 'center': (0.0, 0.0, 0.0)}
                if kind == 'Sphere':
                    g['radius'] = sx / 2.0
                elif kind == 'Cuboid':
                    g['half'] = (sx / 2.0, sy / 2.0, sz / 2.0)
                elif kind == 'Ellipsoid':
                    g['radii'] = (sx / 2.0, sy / 2.0, sz / 2.0)
                elif kind in ('Cylinder', 'Cone'):
                    g['radius'] = sx / 2.0
                    g['half_height'] = sz / 2.0
                regions = BuildRegions(
                    g,
                    mat,
                    multiMat=useLayer2,
                    shellCount=2,
                    outerMaterial=layer2Mat,
                    shellThickness=layer2Thickness if useLayer2 else None,
                )
        except ValueError:
            messagebox.showerror(
                'Invalid Input',
                'Enter positive simulation values. Layer 2 thickness must be positive and leave a non-zero 3D core.',
            )
            return

        btnRun.config(state='disabled')
        statusVar.set(f'Simulating {n} neutrons ({kind}, {mat})...')
        root.update_idletasks()
        # t0 = time.perf_counter()

        try:
            if kind == '1D Slab':
                res = SimulateSlab(
                    n,
                    layers,
                    E0,
                    isotropicSource=iso.get(),
                    T=T,
                    seed=seed,
                    forwardBias=bias,
                )
            else:
                res = SimulateGeometry(
                    n,
                    g,
                    mat,
                    E0,
                    isotropicSource=iso.get(),
                    T=T,
                    seed=seed,
                    forwardBias=bias,
                    regions=regions,
                )
            Render(res)
            # elapsed = time.perf_counter() - t0
            statusVar.set(f'Completed {n} neutrons | {res["material"]} | E0={E0:.3e} eV')
        finally:
            btnRun.config(state='normal')

    btnRun = ttk.Button(btnFrame, text='Run Simulation', command=Run)
    btnRun.pack(side=tk.LEFT, padx=(0, 4))
    ttk.Button(btnFrame, text='Clear', command=ClearPlots).pack(side=tk.LEFT)

    SyncState()
    RefreshMaterials()
    root.mainloop()


if __name__ == '__main__':
    RunGUI()