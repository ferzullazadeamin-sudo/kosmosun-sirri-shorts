#!/usr/bin/env python3
"""
Builds:
1. Trimmed, tightly paced Azerbaijani narration track (voiceover_raw.wav) with exact word timestamps
2. Cinema-grade procedural stereo cosmic soundtrack + frame-synced SFX (cosmic_score.wav)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000
ROOT = Path("/home/antigravity/cosmos_star_birth")
AUDIO_DIR = ROOT / "audio"


def read_audio_mono_48k(mp3_path: Path) -> np.ndarray:
    """Decode any audio file to float32 mono 48kHz via ffmpeg."""
    wav_tmp = mp3_path.with_suffix(".tmp.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(mp3_path),
            "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16",
            str(wav_tmp),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    _, data = wavfile.read(wav_tmp)
    wav_tmp.unlink(missing_ok=True)
    return data.astype(np.float32) / 32768.0


def trim_silence(x: np.ndarray, thresh: float = 0.008, pad_ms: float = 35.0) -> tuple[np.ndarray, float]:
    """Trim leading and trailing silence, returning trimmed audio and trimmed lead seconds."""
    abs_x = np.abs(x)
    idx = np.where(abs_x > thresh)[0]
    if len(idx) == 0:
        return x, 0.0
    pad = int(SR * pad_ms / 1000.0)
    start = max(0, int(idx[0]) - pad)
    end = min(len(x), int(idx[-1]) + pad)
    return x[start:end], start / SR


def soft_fade(x: np.ndarray, ms: float = 12.0) -> np.ndarray:
    n = min(int(SR * ms / 1000.0), len(x) // 4)
    if n <= 0:
        return x
    out = x.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def apply_lowpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    cutoff = float(np.clip(cutoff, 40.0, SR * 0.45))
    sos = butter(order, cutoff, btype="low", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def apply_highpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    cutoff = float(np.clip(cutoff, 20.0, SR * 0.45))
    sos = butter(order, cutoff, btype="high", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def apply_bandpass(x: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
    low = float(np.clip(low, 25.0, SR * 0.4))
    high = float(np.clip(high, low + 50.0, SR * 0.45))
    sos = butter(order, [low, high], btype="band", fs=SR, output="sos")
    return sosfilt(sos, x, axis=0)


def make_stereo_pad_voice(freq: float, n_samples: int, phase_seed: int, brightness: float = 0.35) -> np.ndarray:
    """Rich detuned analog-style warm string/space pad voice in stereo."""
    rng = np.random.default_rng(phase_seed)
    t = np.arange(n_samples, dtype=np.float32) / SR
    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # 3 slightly detuned oscillators per stereo side for lush chorus width
    detunes_l = [-0.0045, 0.0, 0.0038]
    detunes_r = [-0.0039, 0.0005, 0.0046]
    for dl, dr in zip(detunes_l, detunes_r):
        pl = rng.uniform(0, 2 * np.pi)
        pr = rng.uniform(0, 2 * np.pi)
        # Slow organic vibrato
        vib = 0.0012 * np.sin(2 * np.pi * rng.uniform(0.18, 0.34) * t + rng.uniform(0, 6.28))
        arg_l = 2 * np.pi * freq * (1.0 + dl + vib) * t + pl
        arg_r = 2 * np.pi * freq * (1.0 + dr - vib) * t + pr
        # Warm harmonic blend (fundamental + soft 2nd + gentle 3rd + faint 4th)
        left += np.sin(arg_l) + 0.32 * brightness * np.sin(2 * arg_l) + 0.14 * brightness * np.sin(3 * arg_l)
        right += np.sin(arg_r) + 0.32 * brightness * np.sin(2 * arg_r) + 0.14 * brightness * np.sin(3 * arg_r)

    return np.stack([left, right], axis=1) / 3.0


def add_shimmer_reverb(stereo: np.ndarray, mix: float = 0.38) -> np.ndarray:
    """Lush cinematic multi-tap stereo cosmic reverb tail."""
    delays_ms = [
        (89, 127, 0.34),
        (173, 211, 0.28),
        (293, 337, 0.23),
        (461, 521, 0.18),
        (719, 787, 0.14),
        (1103, 1217, 0.10),
        (1699, 1847, 0.07),
    ]
    wet = np.zeros_like(stereo)
    for dl_ms, dr_ms, g in delays_ms:
        dl = int(SR * dl_ms / 1000.0)
        dr = int(SR * dr_ms / 1000.0)
        if dl < len(stereo):
            wet[dl:, 0] += stereo[:-dl, 0] * g + stereo[:-dl, 1] * (g * 0.35)
        if dr < len(stereo):
            wet[dr:, 1] += stereo[:-dr, 1] * g + stereo[:-dr, 0] * (g * 0.35)
    wet = apply_lowpass(wet, 3600.0, order=2)
    wet = apply_highpass(wet, 110.0, order=1)
    return stereo * (1.0 - mix * 0.45) + wet * mix


def make_sub_boom(duration: float = 3.2, f_start: float = 95.0, f_end: float = 34.0, amp: float = 0.72) -> np.ndarray:
    """Deep IMAX sub-bass impact boom."""
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float32) / SR
    # Exponential frequency sweep
    f_t = f_end + (f_start - f_end) * np.exp(-t * 4.2)
    phase = 2 * np.pi * np.cumsum(f_t) / SR
    env = (1.0 - np.exp(-t * 65.0)) * np.exp(-t * 1.45)
    sub = np.sin(phase) * env
    # Subtle warm harmonic crunch on attack
    grit = np.tanh(np.sin(phase * 2.0) * 1.4) * np.exp(-t * 6.5) * 0.22
    rng = np.random.default_rng(101)
    air = apply_lowpass(rng.standard_normal(n).astype(np.float32), 280.0, 2) * np.exp(-t * 2.8) * 0.35
    mono = (sub + grit + air) * amp
    # Slight stereo spread on air tail
    left = mono + apply_highpass(rng.standard_normal(n).astype(np.float32), 90.0, 1) * np.exp(-t * 3.8) * 0.04
    right = mono + apply_highpass(rng.standard_normal(n).astype(np.float32), 90.0, 1) * np.exp(-t * 3.8) * 0.04
    return np.stack([left, right], axis=1)


def make_whoosh(duration: float = 1.6, direction: str = "LR", amp: float = 0.22) -> np.ndarray:
    """Silky low-pass cosmic transition whoosh."""
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(42 if direction == "LR" else 84)
    noise = rng.standard_normal(n).astype(np.float32)
    # Two-layer resonant sweep emulated via blended bands
    low_band = apply_bandpass(noise, 90.0, 380.0, 2)
    mid_band = apply_bandpass(noise, 320.0, 1200.0, 2)
    hi_band = apply_bandpass(noise, 900.0, 2800.0, 2)
    bell = np.maximum(0.0, np.sin(np.pi * (t / duration))) ** 1.8
    mid_bell = np.maximum(0.0, np.sin(np.pi * np.clip((t / duration - 0.1) / 0.85, 0.0, 1.0))) ** 2.6
    sig = low_band * bell * 0.65 + mid_band * mid_bell * 0.45 + hi_band * (mid_bell ** 1.8) * 0.22
    pan = np.linspace(0.2, 0.8, n, dtype=np.float32)
    if direction == "RL":
        pan = pan[::-1]
    l_gain = np.cos(pan * np.pi / 2)
    r_gain = np.sin(pan * np.pi / 2)
    return np.stack([sig * l_gain, sig * r_gain], axis=1) * amp * 1.8


def make_riser(duration: float = 4.2, amp: float = 0.34) -> np.ndarray:
    """Emotional accelerating tension riser before star ignition."""
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float32) / SR
    u = t / duration
    env = (u ** 2.4) * np.exp(-np.maximum(0.0, u - 0.96) * 60.0)
    # Rising harmonic fifth drone
    f1 = 55.0 * (2.0 ** (u * 2.1))
    f2 = f1 * 1.498
    ph1 = 2 * np.pi * np.cumsum(f1) / SR
    ph2 = 2 * np.pi * np.cumsum(f2) / SR
    tonal = (0.65 * np.sin(ph1) + 0.35 * np.sin(ph2) + 0.18 * np.sin(ph1 * 2.0)) * env
    rng = np.random.default_rng(777)
    n_l = apply_bandpass(rng.standard_normal(n).astype(np.float32), 200.0, 2600.0, 2)
    n_r = apply_bandpass(rng.standard_normal(n).astype(np.float32), 220.0, 2800.0, 2)
    air = np.stack([n_l, n_r], axis=1) * ((u ** 3.2)[:, None]) * 0.55
    stereo = np.stack([tonal * 0.95, tonal * 1.05], axis=1) + air
    return stereo * amp


def make_chime(midi_note: float, duration: float = 3.6, amp: float = 0.16, pan: float = 0.5) -> np.ndarray:
    """Crystalline celestial glass/piano chime."""
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float32) / SR
    f = midi_to_hz(midi_note)
    # Delicate bell harmonics
    env1 = (1.0 - np.exp(-t * 140.0)) * np.exp(-t * 1.35)
    env2 = (1.0 - np.exp(-t * 220.0)) * np.exp(-t * 3.1)
    env3 = (1.0 - np.exp(-t * 300.0)) * np.exp(-t * 5.2)
    sig = (
        np.sin(2 * np.pi * f * t) * env1
        + 0.32 * np.sin(2 * np.pi * f * 2.0 * t) * env2
        + 0.14 * np.sin(2 * np.pi * f * 3.005 * t) * env3
    ) * amp
    l_g = np.cos(pan * np.pi / 2)
    r_g = np.sin(pan * np.pi / 2)
    return np.stack([sig * l_g, sig * r_g], axis=1)


def mix_at(buf: np.ndarray, clip: np.ndarray, t_sec: float) -> None:
    i0 = int(round(t_sec * SR))
    if i0 < 0:
        clip = clip[-i0:]
        i0 = 0
    if i0 >= len(buf):
        return
    i1 = min(len(buf), i0 + len(clip))
    buf[i0:i1] += clip[: i1 - i0]


def main() -> None:
    meta = json.loads((AUDIO_DIR / "beats_meta.json").read_text(encoding="utf-8"))

    # 1. Build tightly trimmed narration track with accurate timeline
    lead_in = 0.30  # small cinematic boom lead-in before first word
    cursor = lead_in
    chunks: list[np.ndarray] = [np.zeros(int(SR * lead_in), dtype=np.float32)]
    timeline = []

    for m in meta:
        mp3 = AUDIO_DIR / f"beat_{m['id']}.mp3"
        raw = read_audio_mono_48k(mp3)
        trimmed, lead_cut = trim_silence(raw, thresh=0.008, pad_ms=32.0)
        trimmed = soft_fade(trimmed, ms=14.0)
        clip_dur = len(trimmed) / SR

        beat_start = cursor
        beat_end = beat_start + clip_dur

        # Adjust word timestamps relative to global timeline
        adj_words = []
        for w in m["words"]:
            w_start = beat_start + max(0.0, w["offset"] - lead_cut)
            w_end = w_start + max(0.06, w["duration"])
            adj_words.append({
                "text": w["text"],
                "start": round(w_start, 3),
                "end": round(min(beat_end, w_end), 3),
            })

        timeline.append({
            "id": m["id"],
            "text": m["text"],
            "start": round(beat_start, 3),
            "speech_end": round(beat_end, 3),
            "scene_end": round(beat_end + float(m["pause_after"]), 3),
            "pause_after": float(m["pause_after"]),
            "words": adj_words,
        })

        chunks.append(trimmed)
        pause_n = int(round(SR * float(m["pause_after"])))
        chunks.append(np.zeros(pause_n, dtype=np.float32))
        cursor = beat_end + float(m["pause_after"])

    total_dur = cursor + 0.55  # gentle reverb ring tail at end
    chunks.append(np.zeros(int(SR * 0.55), dtype=np.float32))

    vo = np.concatenate(chunks)
    vo_peak = float(np.max(np.abs(vo))) or 1.0
    vo = vo / vo_peak * 0.90
    vo_wav = AUDIO_DIR / "voiceover_raw.wav"
    wavfile.write(vo_wav, SR, np.clip(vo * 32767, -32768, 32767).astype(np.int16))

    # Save exact timeline
    timeline_data = {
        "total_duration": round(total_dur, 3),
        "beats": timeline,
    }
    (AUDIO_DIR / "timeline.json").write_text(json.dumps(timeline_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Narration built: {total_dur:.2f}s across {len(timeline)} beats")
    for b in timeline:
        print(f"  Beat {b['id']}: {b['start']:5.2f}s -> {b['scene_end']:5.2f}s | {b['text'][:42]}")

    # 2. Synthesize stereo cinematic score locked to story beats!
    n_total = len(vo)
    score = np.zeros((n_total, 2), dtype=np.float32)

    # Helper lookup by beat id
    bmap = {b["id"]: b for b in timeline}
    t_hook = 0.0
    t_cradle = bmap["03"]["start"]
    t_birth = bmap["05"]["start"]
    t_proto = bmap["06"]["start"]
    t_fusion = bmap["07"]["start"]
    t_ignite = bmap["08"]["start"]
    t_finale = bmap["09"]["start"]
    t_earth = bmap["10"]["start"]
    t_outro = bmap["11"]["start"]
    t_brand = bmap["12"]["start"]

    # Chord progression segments: (start_s, end_s, midi_notes, brightness, gain)
    chords = [
        # Hook — Mysterious cosmic awe (D minor 9)
        (0.0, t_cradle + 1.5, [38, 45, 50, 53, 57, 64], 0.28, 0.26),
        # Cradle / Nebulae — Vast wonder (F Major 7 -> Bb Major 7)
        (t_cradle - 0.8, t_birth + 1.2, [41, 48, 53, 57, 60, 64], 0.34, 0.28),
        # Gravitational collapse — Deepening tension (Bb -> G minor)
        (t_birth - 0.6, t_proto + 0.8, [34, 41, 46, 50, 57], 0.38, 0.31),
        # Protostar heating up — Rising dramatic suspense (A7sus4 -> A7)
        (t_proto - 0.6, t_fusion + 1.0, [33, 40, 45, 50, 52, 57], 0.48, 0.35),
        # Nuclear fusion buildup (C -> Dsus4)
        (t_fusion - 0.6, t_ignite + 0.25, [36, 43, 48, 55, 62], 0.62, 0.40),
        # STAR IGNITION! Glorious radiant D Major uplift!
        (t_ignite - 0.15, t_finale + 1.2, [38, 45, 50, 54, 57, 62, 66, 69], 0.72, 0.48),
        # Finale — Warm, luminous wonder (G Major 9)
        (t_finale - 0.8, t_earth + 1.0, [43, 50, 55, 59, 62, 66], 0.45, 0.34),
        # Earth night sky — Nostalgic emotional perspective (B minor 7 -> A)
        (t_earth - 0.8, t_outro + 1.2, [35, 42, 47, 50, 54, 62], 0.36, 0.30),
        # Outro — Deep serene D Major Add9 resolution
        (t_outro - 0.8, total_dur, [38, 45, 50, 54, 57, 64, 69], 0.32, 0.31),
    ]

    pad_bus = np.zeros_like(score)
    for idx, (s, e, notes, bright, gain) in enumerate(chords):
        dur_seg = max(1.0, min(total_dur, e) - max(0.0, s))
        n_seg = int(dur_seg * SR)
        seg_buf = np.zeros((n_seg, 2), dtype=np.float32)
        for j, note in enumerate(notes):
            # Subtle octave drop gain on lowest bass note
            w = 0.75 if j == 0 else (0.55 if j == 1 else 0.40)
            seg_buf += make_stereo_pad_voice(midi_to_hz(note), n_seg, idx * 31 + j * 7, brightness=bright) * w
        # Smooth long fade-in / fade-out crossfade
        fi = min(n_seg // 2, int(SR * 1.4))
        fo = min(n_seg // 2, int(SR * 1.8))
        env = np.ones(n_seg, dtype=np.float32)
        env[:fi] = np.sin(np.linspace(0, np.pi / 2, fi)) ** 1.5
        env[-fo:] = np.cos(np.linspace(0, np.pi / 2, fo)) ** 1.5
        seg_buf *= env[:, None] * gain * 0.45
        mix_at(pad_bus, seg_buf, max(0.0, s))

    # Warm analog lowpass on pad bed so voice stays ultra clear
    pad_bus = apply_lowpass(pad_bus, 2200.0, order=2)
    # Softly carve subtle vocal space later in ffmpeg too, plus gentle lush reverb here
    pad_bus = add_shimmer_reverb(pad_bus, mix=0.42)
    score += pad_bus

    # Delicate ethereal starlight arpeggios / crystalline notes
    arp_bus = np.zeros_like(score)
    arp_events = [
        # Hook sparkles
        (0.55, 74, 0.085, 0.30), (1.85, 81, 0.070, 0.72), (3.40, 77, 0.075, 0.40),
        (5.10, 76, 0.065, 0.65),
        # Cradle shimmer
        (t_cradle + 0.4, 72, 0.08, 0.28), (t_cradle + 1.9, 76, 0.075, 0.75),
        (t_cradle + 3.6, 79, 0.075, 0.42), (t_cradle + 5.2, 84, 0.065, 0.68),
        (t_cradle + 7.2, 77, 0.075, 0.35), (t_cradle + 8.8, 81, 0.07, 0.65),
        # Gravity pulse chimes
        (t_birth + 0.5, 70, 0.08, 0.35), (t_birth + 2.1, 74, 0.08, 0.68),
        (t_birth + 3.7, 79, 0.07, 0.30),
        # Protostar heat pulse
        (t_proto + 0.6, 69, 0.085, 0.60), (t_proto + 2.2, 73, 0.085, 0.38),
        (t_proto + 3.8, 76, 0.09, 0.66), (t_proto + 5.3, 81, 0.08, 0.45),
        # Star ignition sparkling radiant cascade!
        (t_ignite + 0.05, 74, 0.14, 0.30), (t_ignite + 0.22, 78, 0.13, 0.70),
        (t_ignite + 0.40, 81, 0.12, 0.45), (t_ignite + 0.60, 86, 0.11, 0.62),
        (t_ignite + 1.10, 90, 0.085, 0.25),
        # Finale warm bell shimmer
        (t_finale + 0.4, 79, 0.09, 0.62), (t_finale + 2.0, 74, 0.085, 0.36),
        (t_finale + 3.6, 78, 0.08, 0.68),
        # Earth awe chimes ("milyardlarla il əvvəl")
        (t_earth + 0.5, 81, 0.09, 0.30), (t_earth + 2.3, 74, 0.09, 0.72),
        (t_earth + 4.1, 78, 0.08, 0.48),
        # Outro serene resolution
        (t_outro + 0.6, 74, 0.09, 0.32), (t_outro + 2.4, 78, 0.085, 0.68),
        (t_outro + 4.2, 81, 0.08, 0.45),
        # Brand signature ascending fifth chime: KOSMOSUN SİRRİ!
        (t_brand + 0.05, 62, 0.14, 0.50),
        (t_brand + 0.45, 69, 0.14, 0.35),
        (t_brand + 0.85, 74, 0.15, 0.65),
        (t_brand + 1.40, 78, 0.12, 0.50),
        (t_brand + 2.00, 86, 0.10, 0.50),
    ]
    for ts, note, amp, pan in arp_events:
        mix_at(arp_bus, make_chime(note, duration=3.8, amp=amp, pan=pan), ts)
    arp_bus = add_shimmer_reverb(arp_bus, mix=0.52)
    score += arp_bus

    # Cinematic heartbeat sub-pulse during gravity collapse & protostar (builds real tension!)
    t_hb = t_birth + 0.8
    hb_idx = 0
    while t_hb < t_fusion - 0.5:
        interval = max(0.72, 1.35 - (t_hb - t_birth) * 0.055)
        amp_hb = 0.18 + 0.12 * min(1.0, (t_hb - t_birth) / max(1.0, t_fusion - t_birth))
        mix_at(score, make_sub_boom(duration=0.75, f_start=64.0, f_end=36.0, amp=amp_hb), t_hb)
        t_hb += interval
        hb_idx += 1

    # Frame-accurate cinematic SFX hits & transitions!
    sfx_bus = np.zeros_like(score)
    # 0.0s Hook sub-bass boom!
    mix_at(sfx_bus, make_sub_boom(duration=3.4, f_start=92.0, f_end=32.0, amp=0.68), 0.0)
    mix_at(sfx_bus, make_chime(86, duration=3.2, amp=0.11, pan=0.5), 0.04)

    # Smooth cosmic whooshes across major scene shifts
    transition_times = [
        (bmap["02"]["start"] - 0.6, "LR", 0.20),
        (bmap["03"]["start"] - 0.7, "RL", 0.23),
        (bmap["04"]["start"] - 0.6, "LR", 0.18),
        (bmap["05"]["start"] - 0.7, "RL", 0.24),
        (bmap["06"]["start"] - 0.6, "LR", 0.25),
        (bmap["09"]["start"] - 0.6, "LR", 0.22),
        (bmap["10"]["start"] - 0.6, "RL", 0.20),
        (bmap["11"]["start"] - 0.7, "LR", 0.23),
    ]
    for ts, direction, amp in transition_times:
        mix_at(sfx_bus, make_whoosh(duration=1.6, direction=direction, amp=amp), ts)

    # Nuclear fusion riser swelling up RIGHT into "Yeni ulduz artıq parlayır!"
    mix_at(sfx_bus, make_riser(duration=4.6, amp=0.38), t_ignite - 4.45)
    # MASSIVE radiant star ignition boom!
    mix_at(sfx_bus, make_sub_boom(duration=4.2, f_start=110.0, f_end=30.0, amp=0.80), t_ignite - 0.05)

    # Protostar reveal gentle low boom
    mix_at(sfx_bus, make_sub_boom(duration=2.4, f_start=72.0, f_end=34.0, amp=0.36), t_proto - 0.1)

    # KOSMOSUN SİRRİ brand signature sting boom!
    mix_at(sfx_bus, make_sub_boom(duration=4.0, f_start=88.0, f_end=31.0, amp=0.62), t_brand - 0.08)

    score += sfx_bus

    # Master fade-out on score tail
    fo_n = int(SR * 1.4)
    score[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]

    # Soft limiter / peak safety
    score = np.tanh(score * 0.95)
    score_wav = AUDIO_DIR / "cosmic_score.wav"
    wavfile.write(score_wav, SR, np.clip(score * 32767, -32768, 32767).astype(np.int16))
    print(f"Cosmic score built: {score_wav} (peak={np.max(np.abs(score)):.3f})")


if __name__ == "__main__":
    main()
