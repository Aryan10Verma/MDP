"""Decorative SVG illustrations (hero, cards, empty states).

These are artwork generated from simple closed-form functions, not simulation
output, and are never presented as results.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_VIRIDIS = ["#440154", "#482878", "#3E4A89", "#31688E", "#26828E", "#1F9E89", "#35B779", "#6ECE58", "#B5DE2B", "#FDE725"]
_INFERNO = ["#000004", "#1B0C41", "#4A0C6B", "#781C6D", "#A52C60", "#CF4446", "#ED6925", "#FB9B06", "#F7D13D", "#FCFFA4"]


def _cmap(colors, t):
    t = min(max(t, 0.0), 0.9999)
    return colors[int(t * len(colors))]


@lru_cache
def logo(size: int = 38) -> str:
    return f"""<svg width="{size}" height="{size}" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg">
<rect x="1" y="1" width="38" height="38" rx="7" fill="#142B43" stroke="#21405E"/>
<g stroke="#55C6DD" stroke-width="1.3" fill="none" stroke-linejoin="round">
<path d="M8 31 L20 9 L32 31 Z"/><path d="M14 20 L26 20 M20 31 L14 20 M20 31 L26 20" stroke-opacity=".7"/></g>
<circle cx="20" cy="9" r="2.3" fill="#F59A38"/><circle cx="8" cy="31" r="2" fill="#77A8E8"/>
<circle cx="32" cy="31" r="2" fill="#77A8E8"/><circle cx="20" cy="31" r="1.6" fill="#55C6DD"/>
</svg>"""


@lru_cache
def hero_mesh(w: int = 760, h: int = 420) -> str:
    rng = np.random.default_rng(7)
    nx, ny = 15, 9
    pts = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            jx = (rng.random() - 0.5) * 0.55 if 0 < i < nx and 0 < j < ny else 0
            jy = (rng.random() - 0.5) * 0.55 if 0 < i < nx and 0 < j < ny else 0
            pts.append(((i + jx + (0.5 if j % 2 else 0)) * w / nx, (j + jy) * h / ny))
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b = j * (nx + 1) + i, j * (nx + 1) + i + 1
            c, d = (j + 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1
            tris += [(a, b, d), (a, d, c)]
    out = [f'<svg class="pl-hero-art" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">',
           '<defs><linearGradient id="fade" x1="0" x2="1"><stop offset="0" stop-color="#0B1728" stop-opacity="1"/>'
           '<stop offset=".45" stop-color="#0B1728" stop-opacity="0"/></linearGradient></defs>']
    for t in tris:
        xs = [pts[k][0] for k in t]
        ys = [pts[k][1] for k in t]
        cx, cy = sum(xs) / 3 / w, sum(ys) / 3 / h
        val = 0.5 + 0.5 * math.sin(3.2 * cx + 0.6) * math.cos(2.6 * cy - 0.4)
        r = math.hypot(cx - 0.78, cy - 0.38)
        alpha = max(0.0, 0.85 - 1.6 * r)
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        out.append(f'<polygon points="{poly}" fill="{_cmap(_VIRIDIS, val)}" fill-opacity="{alpha:.2f}" '
                   f'stroke="#77A8E8" stroke-opacity="0.22" stroke-width="0.8"/>')
    for x, y in pts:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" fill="#55C6DD" fill-opacity="0.45"/>')
    out.append(f'<rect width="{w}" height="{h}" fill="url(#fade)"/></svg>')
    return "".join(out)


@lru_cache
def card_laplace(w=360, h=170) -> str:
    n = 18
    out = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg"><rect width="{w}" height="{h}" fill="#0B1728"/>']
    for j in range(n // 2):
        for i in range(n):
            x0, y0 = i * w / n, j * h / (n // 2)
            dx, dy = w / n, h / (n // 2)
            for tri in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
                cx = (x0 + dx * sum(p[0] for p in tri) / 3) / w
                cy = (y0 + dy * sum(p[1] for p in tri) / 3) / h
                val = math.sin(math.pi * cx) * math.sinh(math.pi * (1 - cy)) / math.sinh(math.pi)
                poly = " ".join(f"{x0 + p[0] * dx:.1f},{y0 + p[1] * dy:.1f}" for p in tri)
                out.append(f'<polygon points="{poly}" fill="{_cmap(_VIRIDIS, val)}" stroke="#0B1728" stroke-opacity=".35" stroke-width=".6"/>')
    for k in range(1, 6):
        lvl = k / 6
        path = []
        for i in range(61):
            x = i / 60
            s = math.sin(math.pi * x)
            if s <= lvl * 1.0001:
                continue
            y = 1 - math.asinh(lvl / s * math.sinh(math.pi)) / math.pi
            path.append(f"{x * w:.1f},{y * h:.1f}")
        if len(path) > 2:
            out.append(f'<polyline points="{" ".join(path)}" fill="none" stroke="#F5F7FA" stroke-opacity=".6" stroke-width="1"/>')
    out.append("</svg>")
    return "".join(out)


@lru_cache
def card_heat(w=360, h=170) -> str:
    nx, ny = 36, 17
    out = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">']
    for j in range(ny):
        for i in range(nx):
            x, y = (i + 0.5) / nx, (j + 0.5) / ny
            val = 0.18 + 0.8 * math.exp(-((x - 0.32) ** 2 / 0.06 + (y - 0.55) ** 2 / 0.14)) + 0.12 * (1 - x)
            out.append(f'<rect x="{i * w / nx:.1f}" y="{j * h / ny:.1f}" width="{w / nx + .4:.1f}" height="{h / ny + .4:.1f}" '
                       f'fill="{_cmap(_INFERNO, val)}"/>')
    for k in range(1, 5):
        r = 0.08 + 0.08 * k
        out.append(f'<ellipse cx="{0.3 * w:.1f}" cy="{0.55 * h:.1f}" rx="{r * w * 0.9:.1f}" ry="{r * h * 1.4:.1f}" '
                   f'fill="none" stroke="#FCFFA4" stroke-opacity="{0.55 - 0.1 * k:.2f}" stroke-width="1"/>')
    out.append("</svg>")
    return "".join(out)


@lru_cache
def card_fluid(w=360, h=170) -> str:
    out = [f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg"><rect width="{w}" height="{h}" fill="#0B1728"/>']
    n = 40
    for j in range(n // 2):
        for i in range(n):
            x, y = (i + 0.5) / n, (j + 0.5) / (n // 2)
            sp = abs(math.sin(math.pi * x) ** 2 * math.sin(2 * math.pi * (1 - y)) * 2 * math.pi) / 6.3
            out.append(f'<rect x="{i * w / n:.1f}" y="{j * h / (n // 2):.1f}" width="{w / n + .4:.1f}" '
                       f'height="{h / (n // 2) + .4:.1f}" fill="#31688E" fill-opacity="{0.15 + 0.6 * sp:.2f}"/>')
    for level in (0.15, 0.35, 0.55, 0.75, 0.92):
        pts = []
        for k in range(121):
            th = 2 * math.pi * k / 120
            r = 0.5 * (1 - level) ** 0.8
            x = 0.5 + r * 0.95 * math.cos(th)
            y = 0.42 + r * 0.8 * math.sin(th) * (1 + 0.25 * math.cos(th))
            pts.append(f"{x * w:.1f},{y * h:.1f}")
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#55C6DD" stroke-opacity=".85" stroke-width="1.3"/>')
    for x in np.linspace(0.08, 0.92, 9):
        out.append(f'<line x1="{x * w - 9:.1f}" y1="4" x2="{x * w + 9:.1f}" y2="4" stroke="#F59A38" stroke-width="2.5"/>')
    out.append(f'<path d="M{0.62 * w:.1f},{0.1 * h:.1f} l9,0 l-4,-3 m4,3 l-4,3" stroke="#F59A38" fill="none" stroke-width="1.5"/>')
    out.append("</svg>")
    return "".join(out)


EMPTY = """<svg width="120" height="80" viewBox="0 0 120 80" xmlns="http://www.w3.org/2000/svg">
<g fill="none" stroke="#77A8E8" stroke-opacity=".5"><path d="M10 70 L40 15 L70 70 Z M40 15 L100 15 L70 70 M100 15 L110 70 L70 70"/>
<path d="M25 42 L55 42 M55 42 L85 42" stroke-dasharray="3 3"/></g>
<circle cx="40" cy="15" r="3" fill="#F59A38"/><circle cx="70" cy="70" r="3" fill="#55C6DD"/><circle cx="100" cy="15" r="3" fill="#55C6DD"/></svg>"""
