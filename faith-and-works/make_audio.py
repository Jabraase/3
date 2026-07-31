"""Synthesizes the ambient score for the Faith & Works animation.

Warm pad chords + sparse piano-like plucks + low root swells,
fed through a soft feedback delay. Deterministic (seeded).
Usage: python make_audio.py <out.wav>
"""
import sys
import wave

import numpy as np

SR = 44100
DUR = 156.0
N = int(SR * DUR)
t_all = np.arange(N) / SR
rng = np.random.default_rng(7013)

L = np.zeros(N)
R = np.zeros(N)

A4 = 440.0
def hz(semitones_from_a4):
    return A4 * 2 ** (semitones_from_a4 / 12)

# D major-ish modal palette (semitones from A4): D=-7, E=-5, F#=-3, G=-2, A=0, B=2
D3, E3, Fs3, G3, A3, B3 = -19, -17, -15, -14, -12, -10
D4, E4, Fs4, G4, A4_, B4 = -7, -5, -3, -2, 0, 2

# chord voicings (pad), one per ~9.75s: root(low), fifth, ninth/third color tones
CHORDS = [
    [D3, A3, E4, Fs4],   # D add9
    [D3, A3, E4, Fs4],
    [B3-12, Fs3, D4, E4],  # Bm add11
    [G3-12, D3, B3, E4],   # G add9-ish
    [D3, A3, Fs4, E4],
    [A3-12, E3, A3, B3],   # A sus2
    [B3-12, Fs3, D4, Fs4],
    [G3-12, D3, A3, B3],
    [D3, A3, E4, Fs4],
    [A3-12, E3, G3, B3],   # A7sus-ish color
    [B3-12, Fs3, D4, E4],
    [G3-12, D3, B3, D4],
    [D3, A3, E4, Fs4],
    [G3-12, D3, A3, B3],
    [A3-12, E3, A3, E4],
    [D3, A3, Fs4, A4_],    # final D, brighter
]
SEG = DUR / len(CHORDS)

def env_ar(n, attack, release, sustain_level=1.0):
    e = np.full(n, sustain_level)
    na = int(attack * SR)
    nr = int(release * SR)
    if na > 0:
        e[:na] = np.linspace(0, sustain_level, na)
    if nr > 0:
        e[-nr:] = np.minimum(e[-nr:], np.linspace(sustain_level, 0, nr))
    return e

# ---------- pads ----------
for ci, chord in enumerate(CHORDS):
    t0 = ci * SEG
    n0 = int(t0 * SR)
    n1 = min(N, int((t0 + SEG + 2.5) * SR))  # overlap into next chord
    n = n1 - n0
    t = np.arange(n) / SR
    env = env_ar(n, 3.2, 3.4, 1.0)
    # slow shimmer
    shimmer = 1 + 0.10 * np.sin(2 * np.pi * 0.11 * t + ci)
    seg = np.zeros(n)
    for k, note in enumerate(chord):
        f = hz(note)
        det = 1 + (rng.random() - 0.5) * 0.0026
        w = 2 * np.pi * t
        v = (np.sin(w * f) + np.sin(w * f * det) +
             0.35 * np.sin(w * f * 2 * det) + 0.12 * np.sin(w * f * 3))
        amp = 0.16 if k == 0 else 0.11
        seg += amp * v / (1 + k * 0.25)
    seg *= env * shimmer
    pan = 0.5 + 0.16 * np.sin(ci * 1.7)
    L[n0:n1] += seg * (1 - pan) * 1.4
    R[n0:n1] += seg * pan * 1.4

# ---------- low root swell at each chord change ----------
for ci, chord in enumerate(CHORDS):
    t0 = ci * SEG
    n0 = int(t0 * SR)
    n1 = min(N, int((t0 + SEG) * SR))
    n = n1 - n0
    t = np.arange(n) / SR
    f = hz(chord[0]) / 2
    env = env_ar(n, 4.5, 4.0, 1.0)
    v = 0.11 * np.sin(2 * np.pi * f * t) * env
    L[n0:n1] += v
    R[n0:n1] += v

# ---------- piano-like plucks (D major pentatonic) ----------
PENTA = [D4, E4, Fs4, A4_, B4, D4 + 12, E4 + 12, Fs4 + 12, A4_ - 12, B3]
t_next = 6.0
side = 1
while t_next < DUR - 10:
    note = PENTA[int(rng.integers(0, len(PENTA)))]
    f = hz(note)
    dur = 4.0
    n0 = int(t_next * SR)
    n1 = min(N, n0 + int(dur * SR))
    n = n1 - n0
    t = np.arange(n) / SR
    decay = np.exp(-t * 1.9)
    strike = np.exp(-t * 26)  # attack transient body
    v = (np.sin(2 * np.pi * f * t) * 1.0 +
         np.sin(2 * np.pi * f * 2 * t) * 0.42 * np.exp(-t * 3.2) +
         np.sin(2 * np.pi * f * 3 * t) * 0.18 * np.exp(-t * 5.0) +
         np.sin(2 * np.pi * f * 4.02 * t) * 0.07 * np.exp(-t * 7.0))
    amp = 0.10 + 0.05 * rng.random()
    v = amp * v * (decay + 0.35 * strike)
    # short fade-in to avoid clicks
    nfi = int(0.004 * SR)
    v[:nfi] *= np.linspace(0, 1, nfi)
    pan = 0.5 + side * (0.13 + 0.12 * rng.random())
    side = -side
    L[n0:n1] += v * (1 - pan)
    R[n0:n1] += v * pan
    t_next += 2.1 + 2.6 * rng.random()

# ---------- soft feedback delay ----------
def delay_fx(x, dt=0.42, fb=0.30, mix=0.26):
    d = int(dt * SR)
    y = x.copy()
    buf = np.zeros_like(x)
    buf[d:] = x[:-d]
    acc = np.zeros_like(x)
    g = mix
    for _ in range(4):
        # one-pole lowpass on each echo tap
        b = buf.copy()
        alpha = 0.18
        for _ in range(1):
            b = np.concatenate(([b[0]], alpha * b[1:] + (1 - alpha) * b[:-1]))
        acc += g * b
        g *= fb
        nxt = np.zeros_like(x)
        nxt[d:] = b[:-d]
        buf = nxt
    return y + acc

L = delay_fx(L)
R = delay_fx(R)

# ---------- gentle global lowpass (warmth) ----------
def soften(x):
    k = np.array([0.25, 0.5, 0.25])
    for _ in range(3):
        x = np.convolve(x, k, mode='same')
    return x

L = soften(L)
R = soften(R)

# ---------- master envelope ----------
master = np.ones(N)
nfi = int(3.0 * SR)
master[:nfi] = np.linspace(0, 1, nfi) ** 1.5
nfo = int(8.0 * SR)
master[-nfo:] = np.linspace(1, 0, nfo) ** 1.2
L *= master
R *= master

peak = max(np.abs(L).max(), np.abs(R).max())
L = L / peak * 0.44
R = R / peak * 0.44

data = np.empty((N, 2))
data[:, 0] = L
data[:, 1] = R
pcm = (np.clip(data, -1, 1) * 32767).astype('<i2')

out = sys.argv[1] if len(sys.argv) > 1 else 'score.wav'
with wave.open(out, 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print('wrote', out, f'{DUR}s')
