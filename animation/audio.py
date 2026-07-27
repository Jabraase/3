#!/usr/bin/env python3
"""Ambient drone soundtrack for "The Source of All" — layered slow sines
and FFT-lowpassed noise shimmer, written as a 16-bit WAV."""

import os
import wave

import numpy as np

SR = 44100
DUR = 45.5
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(3)

out = np.zeros(N)

# deep drone: D2 and A2 with slow detune beating
for f, amp, lfo in [(73.42, 0.30, 0.031), (73.42 * 1.003, 0.22, 0.043),
                    (110.0, 0.16, 0.021), (146.83, 0.10, 0.017),
                    (220.0, 0.05, 0.049)]:
    env = 0.75 + 0.25 * np.sin(2 * np.pi * lfo * t + rng.uniform(0, 6.28))
    out += amp * env * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))

# high shimmer: airy fifth, very quiet, swelling in the "source" section
shimmer_env = 0.35 + 0.65 * np.clip((t - 24.0) / 10.0, 0, 1) * np.clip((43.0 - t) / 5.0, 0, 1)
for f, amp in [(440.0, 0.020), (659.25, 0.014), (880.0, 0.010)]:
    vib = np.sin(2 * np.pi * (f + 0.7 * np.sin(2 * np.pi * 0.11 * t)) * t)
    out += amp * shimmer_env * vib * (0.7 + 0.3 * np.sin(2 * np.pi * 0.07 * t + f))

# ocean-like filtered noise bed
noise = rng.normal(0, 1, N)
spec = np.fft.rfft(noise)
freqs = np.fft.rfftfreq(N, 1 / SR)
spec *= 1.0 / (1.0 + (freqs / 320.0) ** 2)
noise_lp = np.fft.irfft(spec, N)
noise_lp /= np.abs(noise_lp).max()
swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.055 * t - 1.2)
out += 0.11 * noise_lp * swell

# global envelope: slow fade in / long fade out
env = np.clip(t / 4.0, 0, 1) * np.clip((DUR - t) / 5.0, 0, 1) ** 1.5
out *= env

out /= np.abs(out).max() * 1.15
pcm = (out * 32767).astype(np.int16)

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ambience.wav")
with wave.open(path, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print("wrote", path)
