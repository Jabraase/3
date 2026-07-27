#!/usr/bin/env python3
"""
"The Source of All" — a video meditation on Marcus Aurelius, Meditations VI.36.

Asia, Europe are corners of the universe: all the sea a drop in the universe;
Athos a little clod of the universe: all the present time is a point in
eternity. All things are little, changeable, perishable. All things come from
thence... form a just opinion of the source of all.

Procedurally rendered with numpy, captioned with PIL, encoded with ffmpeg.

Usage:
    python3 render.py preview  t0 t1 ...   # write preview PNGs at given times
    python3 render.py video                # render full mp4 (silent)
"""

import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 30
OVERLAP = 1.6  # crossfade seconds between scenes

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
CX, CY = W / 2.0, H / 2.0

rng = np.random.default_rng(7)

# ---------------------------------------------------------------- helpers


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease_io(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def gauss_kernel(size, sigma):
    ax = np.arange(size) - size // 2
    k = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma * sigma))
    return (k / k.max()).astype(np.float32)


KER7 = gauss_kernel(7, 1.15)


def splat(buf, xs, ys, cols):
    """Additively stamp small glowing points (cols: (N,3) premultiplied)."""
    xi = np.round(xs).astype(np.int64)
    yi = np.round(ys).astype(np.int64)
    m = (xi >= 3) & (xi < W - 3) & (yi >= 3) & (yi < H - 3)
    if not np.any(m):
        return
    xi, yi, c = xi[m], yi[m], cols[m]
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            w = KER7[dy + 3, dx + 3]
            if w < 0.02:
                continue
            np.add.at(buf, (yi + dy, xi + dx), c * w)


def add_glow(buf, x, y, radius, color, inten):
    """Large soft radial glow."""
    d2 = (XX - x) ** 2 + (YY - y) ** 2
    g = np.exp(-d2 / (2.0 * radius * radius)) * inten
    buf += g[..., None] * np.asarray(color, dtype=np.float32)


def star_field(seed, n):
    r = np.random.default_rng(seed)
    xs = r.uniform(0, W, n).astype(np.float32)
    ys = r.uniform(0, H, n).astype(np.float32)
    mag = (r.uniform(0.08, 1.0, n) ** 2.6).astype(np.float32)
    phase = r.uniform(0, 2 * np.pi, n).astype(np.float32)
    speed = r.uniform(0.4, 1.4, n).astype(np.float32)
    # slight color variety: cool white / warm white / faint blue
    tint = r.uniform(0, 1, n)
    cols = np.empty((n, 3), dtype=np.float32)
    cols[:] = (1.0, 1.0, 1.0)
    cols[tint < 0.25] = (0.75, 0.82, 1.0)
    cols[tint > 0.8] = (1.0, 0.9, 0.75)
    return xs, ys, mag, phase, speed, cols


STARS_A = star_field(11, 420)
STARS_B = star_field(23, 300)  # second layer for parallax


def draw_stars(buf, t, alpha=1.0, zoom=1.0, drift=(0.0, 0.0), layers=(STARS_A, STARS_B)):
    if alpha <= 0.003:
        return
    for li, (xs, ys, mag, phase, speed, cols) in enumerate(layers):
        z = 1.0 + (zoom - 1.0) * (0.55 if li else 1.0)
        px = CX + (xs - CX + drift[0] * (0.5 if li else 1.0) * t) * z
        py = CY + (ys - CY + drift[1] * (0.5 if li else 1.0) * t) * z
        px = np.mod(px, W)
        py = np.mod(py, H)
        tw = 0.72 + 0.28 * np.sin(t * speed * 1.8 + phase)
        b = (mag * tw * alpha)[:, None] * cols
        splat(buf, px, py, b * 0.9)


def nebula(t, hue_a, hue_b, scale=1.0, drift=0.06):
    """Very soft large-scale colour wash from layered sines."""
    x = XX * (0.004 / scale)
    y = YY * (0.004 / scale)
    v = (np.sin(x * 1.3 + t * drift + np.sin(y * 1.1 + t * drift * 0.7))
         + np.sin(y * 1.7 - t * drift * 0.8 + np.sin(x * 0.9))
         + np.sin((x + y) * 0.8 + t * drift * 0.5))
    v = (v + 3.0) / 6.0
    a = np.asarray(hue_a, dtype=np.float32)
    b = np.asarray(hue_b, dtype=np.float32)
    return v[..., None] * a + (1.0 - v[..., None]) * b


VIGNETTE = (1.0 - 0.55 * ((((XX - CX) / (0.72 * W)) ** 2
                           + ((YY - CY) / (0.62 * H)) ** 2)) ** 1.2).clip(0.25, 1.0)[..., None].astype(np.float32)


# ---------------------------------------------------------------- scene 1: globe -> speck

def continents(nx, ny, nz, rot):
    lat = np.arcsin(np.clip(ny, -1, 1))
    lon = np.arctan2(nx, nz) + rot
    v = (np.sin(lon * 2.0 + 1.2 * np.sin(lat * 3.0))
         + 0.75 * np.sin(lat * 4.0 + np.sin(lon * 3.0 + 1.0))
         + 0.5 * np.sin(lon * 5.0 + lat * 2.0 + 2.2)
         + 0.35 * np.sin(lat * 9.0 - lon * 3.0))
    return v


def scene_globe(t, d):
    buf = np.zeros((H, W, 3), dtype=np.float32)

    hold = 3.0
    zt = smoothstep(hold, d - 0.8, t)
    R = 235.0 * (2.0 / 235.0) ** (zt ** 1.25)
    gx, gy = CX, CY - 14

    star_a = 0.25 + 0.75 * smoothstep(0.1, 0.75, zt)
    buf += nebula(t, (0.028, 0.020, 0.052), (0.010, 0.008, 0.022)) * (0.35 + 0.65 * zt)
    draw_stars(buf, t, alpha=star_a, zoom=1.0 + 0.12 * zt)

    dx = (XX - gx) / R
    dy = (YY - gy) / R
    r2 = dx * dx + dy * dy

    if R > 3.0:
        inside = r2 < 1.0
        nz = np.sqrt(np.clip(1.0 - r2, 0, 1))
        rot = 0.35 + t * 0.05
        land = continents(dx, dy, nz, rot) > 0.55
        shade = np.clip(nz * 0.85 + 0.15, 0, 1) ** 1.4
        light = np.clip(0.35 + 0.65 * (dx * -0.45 + dy * -0.25 + nz * 0.85), 0.05, 1)
        sea_c = np.array([0.10, 0.22, 0.45], dtype=np.float32)
        land_c = np.array([0.22, 0.38, 0.24], dtype=np.float32)
        col = np.where(land[..., None], land_c, sea_c) * (shade * light)[..., None]
        buf[inside] += col[inside] * 1.5
        # atmosphere rim
        rim = np.exp(-((np.sqrt(r2) - 1.0) * R / 9.0) ** 2) * 0.55
        buf += rim[..., None] * np.array([0.35, 0.55, 1.0], dtype=np.float32)
    # as it shrinks to a speck, keep a soft blue point
    speck = smoothstep(0.75, 1.0, zt)
    if speck > 0:
        add_glow(buf, gx, gy, max(R, 2.2) * 1.6, (0.45, 0.62, 1.0), 0.8 * speck)
        add_glow(buf, gx, gy, 2.0, (0.8, 0.9, 1.0), 1.4 * speck)
    return buf


# ---------------------------------------------------------------- scene 2: sea -> drop

def ocean_shade(t, sx, sy, scale=1.0):
    x = sx * 0.011 / scale
    y = sy * 0.02 / scale
    v = (np.sin(x * 1.0 + t * 1.1 + 0.8 * np.sin(y * 1.3 + t * 0.6))
         + 0.7 * np.sin(x * 2.3 - t * 0.9 + y * 0.7)
         + 0.5 * np.sin(y * 3.1 + t * 1.4 + np.sin(x * 1.7))
         + 0.3 * np.sin(x * 5.2 + y * 2.2 - t * 1.9))
    base = np.array([0.05, 0.16, 0.34], dtype=np.float32)
    deep = np.array([0.02, 0.06, 0.16], dtype=np.float32)
    m = (v + 2.5) / 5.0
    col = m[..., None] * base + (1 - m[..., None]) * deep
    crest = np.clip(v - 1.55, 0, None) * 0.9
    col += crest[..., None] * np.array([0.55, 0.75, 0.9], dtype=np.float32)
    return col


def scene_drop(t, d):
    buf = np.zeros((H, W, 3), dtype=np.float32)
    hold = 2.6
    zt = smoothstep(hold, d - 1.2, t)
    R = 950.0 * (26.0 / 950.0) ** (zt ** 1.15)
    dcx, dcy = CX, CY - 10 + 26 * np.sin(zt * np.pi) * 0  # steady centre

    star_a = smoothstep(0.05, 0.6, zt)
    buf += nebula(t + 40, (0.030, 0.016, 0.050), (0.008, 0.010, 0.026)) * (0.2 + 0.8 * zt)
    draw_stars(buf, t, alpha=star_a, zoom=1.0 + 0.1 * zt)

    dx = XX - dcx
    dy = YY - dcy
    rr = np.sqrt(dx * dx + dy * dy)
    inside = rr < R
    # sea texture compressed as the "camera" pulls back
    comp = 950.0 / R
    sea = ocean_shade(t, dx * comp * 0.35 + 900, dy * comp * 0.35, 1.0)
    edge = smoothstep(R, R - np.maximum(3.0, R * 0.08), rr)[..., None]
    buf += sea * edge * (1.0 + 0.6 * zt)
    # droplet rim + specular highlight once it reads as a drop
    dropness = smoothstep(0.55, 0.95, zt)
    if dropness > 0:
        rim = np.exp(-((rr - R) / (R * 0.16 + 1.5)) ** 2)
        buf += rim[..., None] * np.array([0.35, 0.55, 0.95], dtype=np.float32) * 0.8 * dropness
        add_glow(buf, dcx - R * 0.35, dcy - R * 0.4, R * 0.22, (0.9, 0.97, 1.0), 1.5 * dropness)
        add_glow(buf, dcx, dcy, R * 3.2, (0.2, 0.35, 0.7), 0.25 * dropness)
    return buf


# ---------------------------------------------------------------- scene 3: point in eternity

def scene_eternity(t, d):
    buf = np.zeros((H, W, 3), dtype=np.float32)
    buf += nebula(t + 80, (0.016, 0.012, 0.036), (0.004, 0.005, 0.014)) * 0.8
    draw_stars(buf, t, alpha=0.55, layers=(STARS_B,))

    appear = smoothstep(0.4, 2.2, t)
    y0 = CY
    dy = YY - y0
    # the line of eternity — infinite, softly shimmering
    shimmer = 0.75 + 0.25 * np.sin(XX * 0.018 - t * 1.6) * np.sin(XX * 0.0041 + t * 0.7)
    line = np.exp(-(dy / 2.1) ** 2) * shimmer * appear
    halo = np.exp(-(dy / 26.0) ** 2) * 0.16 * appear
    buf += line[..., None] * np.array([0.55, 0.62, 0.85], dtype=np.float32)
    buf += halo[..., None] * np.array([0.30, 0.36, 0.62], dtype=np.float32)

    # faint moments streaming past along the line
    n = 34
    idx = np.arange(n)
    mx = np.mod(idx * (W * 1.9 / n) - t * 46.0, W * 1.9) - W * 0.45
    on = (mx > -20) & (mx < W + 20)
    mcol = np.tile(np.array([[0.28, 0.32, 0.52]], dtype=np.float32), (n, 1))
    fade = (1.0 - np.abs(mx - CX) / (W * 0.75)).clip(0, 1) ** 1.5 * 0.5 * appear
    splat(buf, mx[on], np.full(on.sum(), y0, dtype=np.float32), (mcol * fade[:, None])[on])

    # the present — one burning point
    pt = smoothstep(1.4, 3.2, t)
    pulse = 1.0 + 0.18 * np.sin(t * 2.4)
    add_glow(buf, CX, y0, 58.0 * pulse, (0.55, 0.45, 0.25), 0.55 * pt)
    add_glow(buf, CX, y0, 13.0, (1.0, 0.85, 0.55), 2.2 * pt * pulse)
    add_glow(buf, CX, y0, 3.2, (1.0, 0.95, 0.85), 3.0 * pt)
    return buf


# ---------------------------------------------------------------- scene 4: perishable forms

N_FORMS = 13
F_RNG = np.random.default_rng(31)
F_POS = np.stack([F_RNG.uniform(0.12, 0.88, N_FORMS) * W,
                  F_RNG.uniform(0.18, 0.78, N_FORMS) * H], axis=1).astype(np.float32)
F_T0 = F_RNG.uniform(-1.5, 4.2, N_FORMS).astype(np.float32)
F_LIFE = F_RNG.uniform(3.2, 4.6, N_FORMS).astype(np.float32)
F_HUE = F_RNG.uniform(0, 1, N_FORMS).astype(np.float32)
F_PART = F_RNG.normal(0, 1, (N_FORMS, 90, 2)).astype(np.float32)
F_DRIFT = F_RNG.uniform(0.5, 1.4, (N_FORMS, 90)).astype(np.float32)


def scene_perish(t, d):
    buf = np.zeros((H, W, 3), dtype=np.float32)
    buf += nebula(t + 120, (0.020, 0.014, 0.038), (0.006, 0.006, 0.016)) * 0.9
    draw_stars(buf, t, alpha=0.5, layers=(STARS_B,))

    warm = np.array([0.85, 0.62, 0.32], dtype=np.float32)
    cool = np.array([0.35, 0.60, 0.72], dtype=np.float32)
    for i in range(N_FORMS):
        a = (t - F_T0[i]) / F_LIFE[i]
        if a <= 0 or a >= 1.35:
            continue
        col = F_HUE[i] * warm + (1 - F_HUE[i]) * cool
        px, py = F_POS[i]
        grow = smoothstep(0.0, 0.35, a)
        gone = 1.0 - smoothstep(0.45, 0.95, a)
        if gone > 0.01:
            add_glow(buf, px, py, 26.0 + 16.0 * grow, col, 1.1 * grow * gone)
            add_glow(buf, px, py, 7.0, col * 1.2, 1.4 * grow * gone)
        # dissolution into rising motes
        dis = smoothstep(0.4, 1.0, a)
        if dis > 0.01:
            spread = 12.0 + 130.0 * dis
            ox = px + F_PART[i, :, 0] * spread
            oy = py + F_PART[i, :, 1] * spread * 0.7 - dis * 90.0 * F_DRIFT[i]
            fade = (1.0 - smoothstep(0.5, 1.3, a)) * 0.5
            cols = np.tile(col[None, :], (90, 1)) * fade
            splat(buf, ox, oy, cols)
    return buf


# ---------------------------------------------------------------- scene 5: the source

N_P = 2400
P_RNG = np.random.default_rng(5)
P_ANG = P_RNG.uniform(0, 2 * np.pi, N_P).astype(np.float32)
P_SPD = P_RNG.uniform(28.0, 95.0, N_P).astype(np.float32)
P_OFF = P_RNG.uniform(0, 1, N_P).astype(np.float32)   # phase offset in loop
P_KIND = P_RNG.uniform(0, 1, N_P).astype(np.float32)  # high values become "harsh"
P_PERIOD = 9.0
GOLD = np.array([1.0, 0.82, 0.5], dtype=np.float32)
CRIM = np.array([1.05, 0.13, 0.08], dtype=np.float32)
MUD = np.array([0.5, 0.33, 0.17], dtype=np.float32)


def source_particles(t, inward=False, conv=0.0):
    age = np.mod(t / P_PERIOD + P_OFF, 1.0)
    r = age * P_SPD * P_PERIOD * 0.62
    if inward:
        r = (1.0 - age) * P_SPD * P_PERIOD * 0.62 * (1.0 - 0.85 * conv)
    ang = P_ANG + age * 1.1  # gentle spiral
    px = CX + np.cos(ang) * r
    py = CY + np.sin(ang) * r * 0.86
    fade_in = np.clip(age * 12.0, 0, 1)
    fade_out = np.clip(1.25 - age * 1.25, 0, 1)
    b = fade_in * fade_out
    # colour: born gold; harsh ones turn crimson or mud as they age
    harsh = np.clip((P_KIND - 0.62) / 0.2, 0, 1)
    to_mud = (P_KIND > 0.88).astype(np.float32)
    target = CRIM[None, :] * (1 - to_mud[:, None]) + MUD[None, :] * to_mud[:, None]
    mix = (harsh * smoothstep(0.18, 0.6, age))[:, None]
    cols = GOLD[None, :] * (1 - mix) + target * mix
    # harsh things stay visible further out, so their change of nature reads
    b = b * (1.0 + 0.7 * harsh * smoothstep(0.3, 0.8, age))
    return px, py, cols * (b * 0.55)[:, None]


def scene_source(t, d):
    buf = np.zeros((H, W, 3), dtype=np.float32)
    buf += nebula(t + 200, (0.045, 0.030, 0.020), (0.010, 0.007, 0.016), scale=1.4) * 0.9
    draw_stars(buf, t, alpha=0.4, layers=(STARS_B,))

    up = smoothstep(0.2, 2.0, t)
    pulse = 1.0 + 0.10 * np.sin(t * 1.7) + 0.05 * np.sin(t * 4.3)
    add_glow(buf, CX, CY, 170.0, (0.55, 0.38, 0.16), 0.5 * up * pulse)
    add_glow(buf, CX, CY, 52.0, (1.0, 0.75, 0.38), 1.5 * up * pulse)
    add_glow(buf, CX, CY, 12.0, (1.0, 0.92, 0.75), 3.0 * up)

    px, py, cols = source_particles(t)
    splat(buf, px, py, cols * up)
    return buf


# ---------------------------------------------------------------- scene 6: return to the source

def scene_return(t, d):
    buf = np.zeros((H, W, 3), dtype=np.float32)
    conv = smoothstep(0.0, d * 0.62, t)
    end = smoothstep(d * 0.62, d * 0.95, t)

    buf += nebula(t + 200, (0.045, 0.030, 0.020), (0.010, 0.007, 0.016), scale=1.4) * 0.9 * (1 - end)
    draw_stars(buf, t, alpha=0.4 * (1 - end), layers=(STARS_B,))

    px, py, cols = source_particles(t, inward=True, conv=conv)
    splat(buf, px, py, cols * (1.0 - end))

    pulse = 1.0 + 0.08 * np.sin(t * 1.7)
    inten = (0.6 + 1.2 * conv) * (1.0 - 0.85 * end)
    add_glow(buf, CX, CY, 150.0 * (1 - 0.5 * end), (0.55, 0.38, 0.16), 0.45 * inten * pulse)
    add_glow(buf, CX, CY, 46.0 * (1 - 0.6 * end), (1.0, 0.75, 0.38), 1.4 * inten * pulse)
    add_glow(buf, CX, CY, 9.0, (1.0, 0.92, 0.78), 3.2 * (1.0 - 0.55 * end))
    # a single quiet star remains
    add_glow(buf, CX, CY, 2.4, (1.0, 0.97, 0.9), 2.2)
    return buf


# ---------------------------------------------------------------- timeline

SCENES = [
    (scene_globe, 9.0),
    (scene_drop, 9.0),
    (scene_eternity, 8.0),
    (scene_perish, 7.0),
    (scene_source, 11.0),
    (scene_return, 9.5),
]
STARTS = []
_acc = 0.0
for _f, _d in SCENES:
    STARTS.append(_acc)
    _acc += _d - OVERLAP
TOTAL = STARTS[-1] + SCENES[-1][1]


# ---------------------------------------------------------------- captions

FONT_Q = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf", 33)
FONT_S = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 22)
FONT_L = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 20)

_scene_t0 = dict(zip(range(len(SCENES)), STARTS))

CAPTIONS = [
    # (start, dur, text, font, y_frac, tracking)
    (_scene_t0[0] + 0.8, 5.6, "Asia and Europe are corners of the universe.", FONT_Q, 0.86, None),
    (_scene_t0[1] + 1.2, 6.0, "All the sea, a drop in the universe;\nAthos, a little clod of it.", FONT_Q, 0.84, None),
    (_scene_t0[2] + 1.4, 5.4, "All the present time is a point in eternity.", FONT_Q, 0.86, None),
    (_scene_t0[3] + 1.0, 5.0, "All things are little, changeable, perishable.", FONT_Q, 0.86, None),
    (_scene_t0[4] + 1.0, 4.6, "All things come from that universal ruling power —", FONT_Q, 0.84, None),
    (_scene_t0[4] + 5.4, 4.8, "even the lion's jaws, the thorn, the mud:\nafter-products of the grand and beautiful.", FONT_Q, 0.84, None),
    (_scene_t0[5] + 1.6, 5.2, "Do not imagine them of another kind.\nForm a just opinion of the source of all.", FONT_Q, 0.5 - 0.22, None),
    (_scene_t0[5] + 3.2, 5.2, "MARCUS AURELIUS · MEDITATIONS VI", FONT_L, 0.5 + 0.18, 6),
    # globe labels during scene 1 hold
    (0.9, 2.6, "E U R O P E", FONT_S, None, "europe"),
    (0.9, 2.6, "A S I A", FONT_S, None, "asia"),
]

_caption_cache = {}


def caption_layer(text, font, y_frac, tag):
    key = (text, id(font), y_frac, tag)
    if key in _caption_cache:
        return _caption_cache[key]
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    lines = text.split("\n")
    line_h = int(font.size * 1.42)
    if tag == "europe":
        cx, cy = CX - 148, CY - 132
    elif tag == "asia":
        cx, cy = CX + 132, CY - 44
    else:
        cx = CX
        cy = y_frac * H - (len(lines) - 1) * line_h / 2
    for i, ln in enumerate(lines):
        bbox = dr.textbbox((0, 0), ln, font=font)
        tw = bbox[2] - bbox[0]
        x = cx - tw / 2
        y = cy + i * line_h - font.size / 2
        dr.text((x + 1, y + 2), ln, font=font, fill=(0, 0, 0, 210))
        dr.text((x, y), ln, font=font, fill=(232, 228, 218, 255))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    out = (arr[..., :3], arr[..., 3:4])
    _caption_cache[key] = out
    return out


def apply_captions(rgb, t):
    for (t0, dur, text, font, y_frac, tag) in CAPTIONS:
        if not (t0 <= t <= t0 + dur):
            continue
        a = min(smoothstep(0.0, 0.9, t - t0), smoothstep(0.0, 0.9, t0 + dur - t))
        if a <= 0.004:
            continue
        col, alpha = caption_layer(text, font, y_frac, tag)
        m = alpha * a
        rgb *= (1.0 - m)
        rgb += col * m
    return rgb


# ---------------------------------------------------------------- compositor

def render_frame(t):
    buf = np.zeros((H, W, 3), dtype=np.float32)
    n = len(SCENES)
    for i, (fn, dur) in enumerate(SCENES):
        s = STARTS[i]
        if not (s <= t < s + dur or (i == n - 1 and t >= s)):
            continue
        local = t - s
        w = 1.0
        if i > 0:
            w *= smoothstep(0.0, OVERLAP, local)
        if i < n - 1:
            w *= smoothstep(0.0, OVERLAP, s + dur - t)
        if w <= 0.002:
            continue
        buf += fn(local, dur) * w

    # opening fade-in, closing fade-out
    buf *= smoothstep(0.0, 2.0, t) * smoothstep(0.0, 2.5, TOTAL - t)
    buf *= VIGNETTE

    # filmic-ish tonemap
    rgb = 1.0 - np.exp(-1.55 * buf)
    rgb = rgb ** (1.0 / 1.28)

    rgb = apply_captions(rgb, t)

    # fine grain
    g = np.random.default_rng(int(t * FPS)).normal(0, 0.008, (H, W, 1)).astype(np.float32)
    rgb = np.clip(rgb + g, 0, 1)
    return (rgb * 255).astype(np.uint8)


# ---------------------------------------------------------------- entry points

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "video"
    if mode == "preview":
        for ts in sys.argv[2:]:
            t = float(ts)
            img = render_frame(t)
            path = os.path.join(OUT_DIR, f"preview_{t:05.1f}.png")
            Image.fromarray(img).save(path)
            print("wrote", path)
        return

    out = os.path.join(OUT_DIR, "source_of_all_silent.mp4")
    n_frames = int(TOTAL * FPS)
    print(f"rendering {n_frames} frames ({TOTAL:.1f}s) ...")
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
         "-preset", "medium", out],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in range(n_frames):
        proc.stdin.write(render_frame(f / FPS).tobytes())
        if f % 150 == 0:
            print(f"  frame {f}/{n_frames}", flush=True)
    proc.stdin.close()
    proc.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
