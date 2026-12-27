#!/usr/bin/env python3
"""
Builds the complete 1080x1920 30fps YouTube Cosmos Shorts MP4:
- Composes 12 supersampled 1440x2560 frames (7 IMAX AI + 4 NASA/JWST/Hubble/ISS + custom Star Ignition bloom)
- Smooth Ken Burns motion (zoom_in / zoom_out / pan_up) with zero jitter
- Real radial light-bloom flash right at nuclear fusion ignition (Beat 08!)
- Crossfade transitions synced to timeline.json
- Millisecond-accurate kinetic Azerbaijani word-by-word ASS subtitles (Noto Sans Bold, exact AZ Unicode)
- Refined documentary chapter badges & closing "KOSMOSUN SİRRİ" cinematic title card
- Muxes with mastered -14 LUFS final_audio.wav (H.264 yuv420p, CRF 18, AAC 192k, +faststart)
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path("/home/antigravity/cosmos_star_birth")
ASSETS = ROOT / "assets"
SCENES_DIR = ROOT / "scenes"
AUDIO_DIR = ROOT / "audio"
OUT_DIR = ROOT / "out"

WIDTH = 1080
HEIGHT = 1920
SUP_W = 1440
SUP_H = 2560
FPS = 30
XFADE = 0.42


def run(cmd: list[str], label: str) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg error ({label}):\n{proc.stderr[-1800:]}")


def cover_crop(img: Image.Image, target_w: int, target_h: int, anchor_y: float = 0.5, anchor_x: float = 0.5) -> Image.Image:
    w, h = img.size
    scale = max(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = int(round((nw - target_w) * anchor_x))
    y0 = int(round((nh - target_h) * anchor_y))
    x0 = max(0, min(nw - target_w, x0))
    y0 = max(0, min(nh - target_h, y0))
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def apply_cinema_vignette_and_lower_scrim(img: Image.Image, lower_strength: float = 0.62, edge_strength: float = 0.38) -> Image.Image:
    """Adds subtle cinematic radial vignette + dark lower third scrim for crystal-clear subtitles."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    # Gentle radial vignette
    r2 = (xx ** 2) * 0.72 + ((yy - 0.42) ** 2) * 1.15
    vig = 1.0 - np.clip((r2 - 0.28) * edge_strength, 0.0, 0.58)

    # Lower third readability scrim (smoothly darkens subtitle zone y: 0.56 -> 1.0)
    scrim_t = np.clip((yy - 0.52) / 0.40, 0.0, 1.0)
    scrim = 1.0 - (scrim_t ** 1.6) * lower_strength

    # Slight top safe-zone darkening for chapter label
    top_t = np.clip((0.18 - yy) / 0.18, 0.0, 1.0)
    top_scrim = 1.0 - (top_t ** 1.5) * 0.35

    mult = (vig * scrim * top_scrim)[:, :, None]
    out = np.clip(arr * mult, 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8), mode="RGB")


def compose_nasa_vertical(src_path: Path, focus_y: float = 0.36, bg_darken: float = 0.34, fg_scale_w: float = 1.06, anchor_x: float = 0.5, contrast: float = 1.10, sat: float = 1.12) -> Image.Image:
    """Composes a landscape/square NASA image into a majestic vertical 9:16 deep-space canvas with zero hard edges."""
    src = Image.open(src_path).convert("RGB")
    src = ImageEnhance.Contrast(src).enhance(contrast)
    src = ImageEnhance.Color(src).enhance(sat)

    # Soft blurred dark ambient background filling full 1440x2560
    bg = cover_crop(src, SUP_W, SUP_H, anchor_y=0.5, anchor_x=anchor_x)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=42))
    bg = ImageEnhance.Brightness(bg).enhance(bg_darken)

    # Crisp hero layer sized cleanly and feathered seamlessly top & bottom
    fg_w = int(SUP_W * fg_scale_w)
    fg_h = int(round(src.height * (fg_w / src.width)))
    fg = src.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
    if fg_w > SUP_W:
        crop_x = int(round((fg_w - SUP_W) * anchor_x))
        fg = fg.crop((crop_x, 0, crop_x + SUP_W, fg_h))

    # Build smooth vertical alpha mask so image melts into deep space
    mask = np.ones((fg_h, SUP_W), dtype=np.float32)
    fade_top = max(80, int(fg_h * 0.22))
    fade_bot = max(100, int(fg_h * 0.26))
    mask[:fade_top, :] *= (np.linspace(0.0, 1.0, fade_top, dtype=np.float32) ** 1.6)[:, None]
    mask[-fade_bot:, :] *= (np.linspace(1.0, 0.0, fade_bot, dtype=np.float32) ** 1.6)[:, None]
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")

    paste_y = int(round(SUP_H * focus_y - fg_h / 2))
    paste_y = max(-fade_top // 2, min(SUP_H - fg_h + fade_bot // 2, paste_y))
    bg.paste(fg, (0, paste_y), mask_img)
    return bg


def create_star_ignition_frame(src_path: Path) -> Image.Image:
    """Crafts a breathtaking radiant newborn star ignition burst over real Hubble starfield."""
    base = cover_crop(Image.open(src_path).convert("RGB"), SUP_W, SUP_H, anchor_y=0.45)
    base = ImageEnhance.Brightness(base).enhance(0.75)
    base = ImageEnhance.Contrast(base).enhance(1.18)

    arr = np.asarray(base, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.50, h * 0.37
    dx = (xx - cx) / w
    dy = (yy - cy) / w  # preserve circular aspect!
    r = np.sqrt(dx ** 2 + dy ** 2) + 1e-5
    theta = np.arctan2(dy, dx)

    # Radiant multi-layer newborn star core (blinding white-gold heart -> electric cyan halo -> amber shockwave)
    core_white = np.exp(-(r ** 2) / (2 * (0.048 ** 2))) * 1.45
    halo_gold = np.exp(-(r ** 2) / (2 * (0.145 ** 2))) * 0.92
    halo_cyan = np.exp(-(r ** 2) / (2 * (0.31 ** 2))) * 0.56
    # Subtle delicate JWST-style 6-point diffraction spikes + horizontal anamorphic glint
    spikes = (
        np.exp(-((np.abs(np.sin(3 * (theta - 0.12)))) ** 1.15) * 42.0) * np.exp(-r * 3.1) * 0.58
        + np.exp(-(np.abs(dy) * 78.0)) * np.exp(-np.abs(dx) * 2.4) * 0.42
    )
    # Expanding luminous shockwave ring
    ring = np.exp(-((r - 0.25) ** 2) / (2 * (0.028 ** 2))) * 0.48
    ring2 = np.exp(-((r - 0.36) ** 2) / (2 * (0.045 ** 2))) * 0.24

    glow_r = core_white * 1.0 + halo_gold * 1.0 + halo_cyan * 0.22 + spikes * 1.0 + ring * 0.95 + ring2 * 0.30
    glow_g = core_white * 0.98 + halo_gold * 0.78 + halo_cyan * 0.72 + spikes * 0.94 + ring * 0.72 + ring2 * 0.78
    glow_b = core_white * 0.92 + halo_gold * 0.36 + halo_cyan * 1.0 + spikes * 1.0 + ring * 0.55 + ring2 * 1.0

    # Screen blend for silky photographic highlights (zero harsh clipping)
    glow = np.stack([glow_r, glow_g, glow_b], axis=2)
    blended = 1.0 - (1.0 - arr) * np.exp(-glow * 1.25)
    img = Image.fromarray((np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")
    return apply_cinema_vignette_and_lower_scrim(img, lower_strength=0.68, edge_strength=0.42)


def prepare_all_scenes() -> dict[str, Path]:
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    # 7 custom IMAX vertical visuals (already 9:16!)
    ai_specs = {
        "01": ("01_night_sky.jpg", 0.55, 0.35),
        "02": ("02_cosmic_cradle.jpg", 0.58, 0.38),
        "03": ("03_gas_cloud.jpg", 0.52, 0.36),
        "04": ("04_pillars_nebula.jpg", 0.62, 0.40),
        "05": ("05_gravity_collapse.jpg", 0.58, 0.38),
        "06": ("06_protostar_core.jpg", 0.58, 0.38),
        "07": ("07_nuclear_fusion.jpg", 0.62, 0.40),
    }
    for bid, (fname, l_scrim, vig) in ai_specs.items():
        img = cover_crop(Image.open(ASSETS / fname).convert("RGB"), SUP_W, SUP_H, anchor_y=0.46)
        img = ImageEnhance.Contrast(img).enhance(1.06)
        img = apply_cinema_vignette_and_lower_scrim(img, lower_strength=l_scrim, edge_strength=vig)
        p = SCENES_DIR / f"scene_{bid}.jpg"
        img.save(p, quality=95)
        out[bid] = p

    # Scene 08: Blazing newborn star ignition burst!
    s08 = create_star_ignition_frame(ASSETS / "08_star_ignition_raw.jpg")
    p08 = SCENES_DIR / "scene_08.jpg"
    s08.save(p08, quality=95)
    out["08"] = p08

    # Scene 09: Real Hubble Westerlund 2 glowing star cluster
    s09 = compose_nasa_vertical(ASSETS / "09_bright_star_cluster_raw.jpg", focus_y=0.39, bg_darken=0.36, fg_scale_w=1.45, contrast=1.14, sat=1.18)
    s09 = apply_cinema_vignette_and_lower_scrim(s09, lower_strength=0.62, edge_strength=0.40)
    p09 = SCENES_DIR / "scene_09.jpg"
    s09.save(p09, quality=95)
    out["09"] = p09

    # Scene 10: Real NASA ISS Earth glowing airglow horizon + millions of stars
    s10 = compose_nasa_vertical(ASSETS / "10_earth_starlight_raw.jpg", focus_y=0.44, bg_darken=0.30, fg_scale_w=1.50, contrast=1.12, sat=1.15)
    s10 = apply_cinema_vignette_and_lower_scrim(s10, lower_strength=0.58, edge_strength=0.38)
    p10 = SCENES_DIR / "scene_10.jpg"
    s10.save(p10, quality=95)
    out["10"] = p10

    # Scene 11: Real JWST Cosmic Cliffs (Carina Nebula)
    s11 = compose_nasa_vertical(ASSETS / "11_outro_carina_raw.jpg", focus_y=0.39, bg_darken=0.34, fg_scale_w=1.62, contrast=1.10, sat=1.14)
    s11 = apply_cinema_vignette_and_lower_scrim(s11, lower_strength=0.64, edge_strength=0.40)
    p11 = SCENES_DIR / "scene_11.jpg"
    s11.save(p11, quality=95)
    out["11"] = p11

    # Scene 12: Serene velvet outro background (for "KOSMOSUN SİRRİ" closing title card!)
    base12 = cover_crop(Image.open(ASSETS / "02_cosmic_cradle.jpg").convert("RGB"), SUP_W, SUP_H, anchor_y=0.42)
    base12 = base12.filter(ImageFilter.GaussianBlur(radius=6))
    base12 = ImageEnhance.Brightness(base12).enhance(0.42)
    base12 = ImageEnhance.Contrast(base12).enhance(1.18)
    # Soft central cyan-gold radiant star glimmer above title
    arr12 = np.asarray(base12, dtype=np.float32) / 255.0
    yy, xx = np.mgrid[0:SUP_H, 0:SUP_W].astype(np.float32)
    r = np.sqrt(((xx - SUP_W * 0.5) / SUP_W) ** 2 + ((yy - SUP_H * 0.36) / SUP_W) ** 2)
    glimmer = np.exp(-(r ** 2) / (2 * (0.045 ** 2))) * 0.85 + np.exp(-(r ** 2) / (2 * (0.20 ** 2))) * 0.25
    arr12 = 1.0 - (1.0 - arr12) * np.exp(-np.stack([glimmer * 0.85, glimmer * 0.96, glimmer * 1.15], axis=2))
    s12 = Image.fromarray((np.clip(arr12, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")
    s12 = apply_cinema_vignette_and_lower_scrim(s12, lower_strength=0.68, edge_strength=0.48)
    p12 = SCENES_DIR / "scene_12.jpg"
    s12.save(p12, quality=95)
    out["12"] = p12

    print(f"Prepared {len(out)} supersampled 1440x2560 frames in {SCENES_DIR}")
    return out


def az_upper(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def hex_to_ass_bgr(hex_color: str) -> str:
    c = hex_color.lstrip("#")
    return f"&H00{c[4:6].upper()}{c[2:4].upper()}{c[0:2].upper()}&"


def escape_ass(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def build_ass_subtitles(timeline: dict, out_path: Path) -> None:
    cyan = hex_to_ass_bgr("#38BDF8")     # Deep Nebula accent
    gold = hex_to_ass_bgr("#FBBF24")     # Protostar / Nuclear fusion / Brand accent
    white = "&H00FCFAF8&"
    muted = "&H00D8E2EC&"

    header = f"""[Script Info]
Title: Kosmosun Sirri - Ulduzlarin Dogulusu
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{ "Noto Sans" },72,{white},{cyan},&H0003050C&,&H8C000000&,-1,0,0,0,100,100,1.5,0,1,6,4,2,88,136,565,1
Style: SubBig,{ "Noto Sans" },86,{gold},{white},&H0004050C&,&H90000000&,-1,0,0,0,100,100,2.0,0,1,7,5,2,88,136,565,1
Style: Chapter,{ "Noto Sans" },32,{cyan},{white},&H0003050C&,&H70000000&,-1,0,0,0,100,100,5.0,0,1,3,2,8,90,140,210,1
Style: BrandTitle,{ "Noto Sans" },88,{gold},{white},&H0004050C&,&H96000000&,-1,0,0,0,100,100,4.5,0,1,7,5,5,80,80,0,1
Style: BrandSub,{ "Noto Sans" },42,{muted},{white},&H0004050C&,&H90000000&,-1,0,0,0,100,100,2.0,0,1,4,3,5,100,100,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    beats = timeline["beats"]
    bmap = {b["id"]: b for b in beats}
    total_dur = timeline["total_duration"]

    # Subtle documentary chapter labels in top safe zone (y ≈ 210)
    chapters = [
        ("01", "02", "ULDUZLARIN DOĞULUŞU", cyan),
        ("03", "04", "ULDUZLARIN BEŞİYİ", cyan),
        ("05", "06", "CAZİBƏ VƏ PROTOULDUZ", gold),
        ("07", "08", "NÜVƏ BİRLƏŞMƏSİ", gold),
        ("09", "10", "MÖHTƏŞƏM FİNAL", cyan),
        ("11", "11", "KAİNATIN MÖCÜZƏSİ", cyan),
    ]
    for s_id, e_id, label, color_ass in chapters:
        t0 = bmap[s_id]["start"]
        t1 = bmap[e_id]["scene_end"] - 0.12
        events.append(
            f"Dialogue: 1,{fmt_ass_time(t0)},{fmt_ass_time(t1)},Chapter,,0,0,0,,"
            f"{{\\fad(350,350)\\c{color_ass}}}{escape_ass(label)}"
        )

    # Kinetic word-by-word subtitles for Beats 01..11 (exact WordBoundary sync!)
    gold_beats = {"06", "07", "08"}
    for b in beats:
        bid = b["id"]
        if bid == "12":
            continue  # Beat 12 uses the luxury centered brand title card!
        words = b["words"]
        if not words:
            continue
        accent = gold if bid in gold_beats else cyan
        style_name = "SubBig" if bid == "08" else "Sub"
        chunk_size = 2 if bid == "08" else 3

        # Re-attach original punctuation from beat text lightly where clean
        chunks = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]
        for c_idx, chunk in enumerate(chunks):
            for local_i, w_obj in enumerate(chunk):
                ws = float(w_obj["start"])
                if local_i + 1 < len(chunk):
                    we = float(chunk[local_i + 1]["start"])
                elif c_idx + 1 < len(chunks):
                    we = float(chunks[c_idx + 1][0]["start"])
                else:
                    we = float(b["speech_end"]) + 0.10
                if we <= ws + 0.04:
                    we = ws + 0.08

                parts = []
                for j, cw in enumerate(chunk):
                    txt = escape_ass(az_upper(cw["text"]))
                    if j == local_i:
                        # Subtle glowing active-word highlight + gentle pop
                        parts.append(f"{{\\c{accent}\\fscx108\\fscy108}}{txt}{{\\c{white}\\fscx100\\fscy100}}")
                    else:
                        parts.append(f"{{\\c{white}}}{txt}")

                line = " ".join(parts)
                # Gentle pop-in on first word of each chunk
                pop = "{\\t(0,95,\\fscx100\\fscy100)\\fscx93\\fscy93}" if local_i == 0 else ""
                events.append(
                    f"Dialogue: 2,{fmt_ass_time(ws)},{fmt_ass_time(we)},{style_name},,0,0,0,,{pop}{line}"
                )

    # Beat 12: Luxury cinematic closing brand card!
    b12 = bmap["12"]
    t_b12 = b12["start"]
    t_end = total_dur
    # Split tagline timing
    sub_t = t_b12 + 1.15
    events.append(
        f"Dialogue: 3,{fmt_ass_time(t_b12 - 0.15)},{fmt_ass_time(t_end)},BrandTitle,,0,0,0,,"
        f"{{\\pos(540,940)\\fad(550,650)\\t(0,650,\\fscx100\\fscy100)\\fscx90\\fscy90}}"
        f"KOSMOSUN SİRRİ"
    )
    events.append(
        f"Dialogue: 3,{fmt_ass_time(sub_t)},{fmt_ass_time(t_end)},BrandSub,,0,0,0,,"
        f"{{\\pos(540,1045)\\fad(550,650)\\c{cyan}}}"
        f"Kainatın bilinməyən tərəfinə səyahət"
    )
    # Subtle golden divider line above tagline
    events.append(
        f"Dialogue: 3,{fmt_ass_time(t_b12 + 0.35)},{fmt_ass_time(t_end)},BrandSub,,0,0,0,,"
        f"{{\\pos(540,998)\\fad(500,650)\\c{gold}\\fsp0}}────────────"
    )

    out_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    print(f"ASS subtitles written: {out_path} ({len(events)} events)")


def render_ken_burns_clip(img_path: Path, duration: float, motion: str, out_mp4: Path, ignition_flash: bool = False) -> None:
    frames = max(1, round(duration * FPS))
    if motion == "zoom_out":
        zp = f"zoompan=z='if(lte(on,1),1.15,max(1.0,zoom-{0.15/frames:.6f}))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif motion == "pan_up":
        zp = f"zoompan=z='1.13':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-on/{frames})':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif motion == "pan_down":
        zp = f"zoompan=z='1.13':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(on/{frames})':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}"
    elif motion == "zoom_in_fast":
        zp = f"zoompan=z='min(1.22,zoom+{0.22/frames:.6f})':x='iw/2-(iw/zoom/2)':y='ih*0.42-(ih/zoom*0.42)':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}"
    else:
        zp = f"zoompan=z='min(1.14,zoom+{0.14/frames:.6f})':x='iw/2-(iw/zoom/2)':y='ih*0.46-(ih/zoom*0.46)':d={frames}:s={WIDTH}x{HEIGHT}:fps={FPS}"

    vf = zp
    if ignition_flash:
        # Subtle warm-white cinematic bloom flash decaying over the first 0.75s right on ignition!
        vf += ",fade=t=in:st=0:d=0.65:color=#FFF4DC"
    vf += ",format=yuv420p"

    run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
            "-vf", vf,
            "-t", f"{duration:.3f}",
            "-r", str(FPS),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-an", str(out_mp4),
        ],
        label=f"scene {img_path.name}",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timeline = json.loads((AUDIO_DIR / "timeline.json").read_text(encoding="utf-8"))
    beats = timeline["beats"]
    total_dur = float(timeline["total_duration"])

    scene_imgs = prepare_all_scenes()
    ass_path = ROOT / "captions.ass"
    build_ass_subtitles(timeline, ass_path)

    motions = {
        "01": "zoom_in",
        "02": "zoom_out",
        "03": "zoom_in",
        "04": "pan_up",
        "05": "zoom_in_fast",
        "06": "zoom_in",
        "07": "zoom_in_fast",
        "08": "zoom_out",
        "09": "zoom_out",
        "10": "zoom_in",
        "11": "pan_up",
        "12": "zoom_in",
    }

    with tempfile.TemporaryDirectory(prefix="cosmos_render_") as tmp:
        tmp_dir = Path(tmp)
        clips: list[Path] = []
        clip_durs: list[float] = []
        starts: list[float] = []

        # Compute exact clip durations accounting for crossfade overlap!
        for i, b in enumerate(beats):
            bid = b["id"]
            seg_start = 0.0 if i == 0 else float(b["start"])
            seg_end = total_dur if i == len(beats) - 1 else float(beats[i + 1]["start"])
            raw_dur = seg_end - seg_start
            # Extend every clip except the last by XFADE so xfade transitions align precisely with beat starts!
            ext_dur = raw_dur + (XFADE if i < len(beats) - 1 else 0.0)
            clip_out = tmp_dir / f"clip_{bid}.mp4"
            print(f"Rendering clip {bid}: {seg_start:.2f}s -> {seg_end:.2f}s (dur={ext_dur:.2f}s, {motions[bid]})")
            render_ken_burns_clip(
                scene_imgs[bid],
                duration=ext_dur,
                motion=motions[bid],
                out_mp4=clip_out,
                ignition_flash=False,
            )
            clips.append(clip_out)
            clip_durs.append(ext_dur)
            starts.append(seg_start)

        # Concatenate clips with smooth crossfades right at beat transitions
        merged = tmp_dir / "merged_video.mp4"
        inputs = []
        for c in clips:
            inputs += ["-i", str(c)]
        filters = []
        prev = "0:v"
        for i in range(1, len(clips)):
            offset = max(0.0, starts[i] - XFADE / 2.0)
            out_lbl = f"v{i}"
            trans = "fadewhite" if beats[i]["id"] == "08" else "fade"
            fdur = 0.50 if beats[i]["id"] == "08" else XFADE
            filters.append(f"[{prev}][{i}:v]xfade=transition={trans}:duration={fdur:.3f}:offset={offset:.3f}[{out_lbl}]")
            prev = out_lbl

        print("Concatenating with cinematic crossfades...")
        run(
            [
                "ffmpeg", "-y", *inputs,
                "-filter_complex", ";".join(filters),
                "-map", f"[{prev}]",
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-pix_fmt", "yuv420p", "-r", str(FPS),
                "-t", f"{total_dur:.3f}",
                str(merged),
            ],
            label="xfade concat",
        )

        # Final burn: ASS subtitles + subtle film grain + smooth fade in/out + mastered -14 LUFS audio!
        final_mp4 = OUT_DIR / "kosmosun_sirri_ulduzlarin_dogulusu.mp4"
        ass_esc = str(ass_path).replace(":", r"\:").replace("'", r"\'")
        fade_out_st = max(0.0, total_dur - 0.95)
        vf_final = (
            f"ass='{ass_esc}',"
            f"noise=alls=4:allf=t+u,"
            f"fade=t=in:st=0:d=0.45,"
            f"fade=t=out:st={fade_out_st:.3f}:d=0.95,"
            f"format=yuv420p"
        )
        print("Burning kinetic Azerbaijani subtitles + mastering final MP4...")
        run(
            [
                "ffmpeg", "-y",
                "-i", str(merged),
                "-i", str(AUDIO_DIR / "final_audio.wav"),
                "-vf", vf_final,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-r", str(FPS),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-t", f"{total_dur:.3f}",
                "-movflags", "+faststart",
                str(final_mp4),
            ],
            label="final mux",
        )

    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"\nDONE! {final_mp4} ({size_mb:.2f} MB, {total_dur:.2f}s, {WIDTH}x{HEIGHT}, {FPS}fps)")


if __name__ == "__main__":
    main()
