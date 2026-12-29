"""Makes paintdrop/chime.wav, the sound Paintdrop plays after a change (numpy; Blender's Python has it).

  "<Blender>/5.3/python/bin/python.exe" make_chime.py

A water drop on warm glass: a soft low note that glides up into pitch, and a
quieter fifth above it a moment later. Only run it to change the sound.
"""
import wave
from pathlib import Path

import numpy as np

RATE = 48000
LENGTH = 0.8   # seconds
PEAK = 0.5     # of full scale (the volume preference comes on top)


def note(t, start, pitch, attack, decay, partials):
	"""One struck note: (ratio, level, how much faster it fades) for each partial."""
	s = np.maximum(t - start, 0.0)
	# The drop: from 18% below up into pitch within some 30 ms
	phase = 2 * np.pi * pitch * (s + 0.18 * 0.012 * (np.exp(-s / 0.012) - 1))
	rise = np.where(s < attack, 0.5 - 0.5 * np.cos(np.pi * s / attack), 1.0)
	return rise * sum(level * np.exp(-s * faster / decay) * np.sin(phase * ratio) for ratio, level, faster in partials)


def chime():
	t = np.arange(int(RATE * LENGTH)) / RATE
	# 1.003 beats slowly against the note (glass shimmers), 2.76 is a bell's own overtone
	sound = note(t, 0.0, 587.33, 0.012, 0.17, [(1, 1, 1), (1.003, 0.35, 1), (2, 0.10, 2.2), (2.76, 0.05, 4)])
	sound += note(t, 0.07, 880.0, 0.014, 0.19, [(1, 0.55, 1), (1.003, 0.2, 1), (2, 0.07, 2.2), (2.76, 0.06, 4)])
	fade = int(RATE * 0.25)
	sound[-fade:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fade))
	return sound * PEAK / np.abs(sound).max()


if __name__ == "__main__":
	path = Path(__file__).resolve().parent / "paintdrop" / "chime.wav"
	with wave.open(str(path), "wb") as file:
		file.setnchannels(1)
		file.setsampwidth(2)
		file.setframerate(RATE)
		file.writeframes(np.round(chime() * 32767).astype("<i2").tobytes())
	print("Made", path)
