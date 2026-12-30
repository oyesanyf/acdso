#!/usr/bin/env python3
"""Generate crisp, studio-grade ACDSO application icons (.ico, .png, .svg).

Uses analytical Signed Distance Field (SDF) rendering in NumPy at 1024x1024
downsampled via Lanczos into multi-resolution Windows .ico (16..256 px),
high-DPI PNGs, and a matching vector SVG for the WebUI and desktop launchers.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "packaging" / "assets"
WEBUI_STATIC = REPO_ROOT / "src" / "acdso" / "webui" / "static"

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" role="img" aria-label="ACDSO Icon">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0B1428"/>
      <stop offset="55%" stop-color="#13294B"/>
      <stop offset="100%" stop-color="#08101E"/>
    </linearGradient>
    <radialGradient id="starGrad" cx="38%" cy="35%" r="65%">
      <stop offset="0%" stop-color="#FFFBEB"/>
      <stop offset="38%" stop-color="#FCD34D"/>
      <stop offset="78%" stop-color="#F59E0B"/>
      <stop offset="100%" stop-color="#D97706"/>
    </radialGradient>
    <radialGradient id="starHalo" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FBBF24" stop-opacity="0.65"/>
      <stop offset="55%" stop-color="#F59E0B" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="ringGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="50%" stop-color="#22D3EE"/>
      <stop offset="100%" stop-color="#818CF8"/>
    </linearGradient>
    <linearGradient id="paretoGrad" x1="0%" y1="100%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#34D399"/>
      <stop offset="55%" stop-color="#22D3EE"/>
      <stop offset="100%" stop-color="#F8FAFC"/>
    </linearGradient>
  </defs>
  <rect x="20" y="20" width="472" height="472" rx="112" fill="url(#bg)" stroke="#38BDF8" stroke-opacity="0.45" stroke-width="8"/>
  <circle cx="256" cy="206" r="145" fill="url(#starHalo)"/>
  <ellipse cx="256" cy="208" rx="184" ry="64" transform="rotate(-18 256 208)" fill="none" stroke="url(#ringGrad)" stroke-width="18" stroke-linecap="round"/>
  <circle cx="256" cy="206" r="68" fill="url(#starGrad)"/>
  <circle cx="384" cy="186" r="24" fill="#0B1428" stroke="#22D3EE" stroke-width="7"/>
  <path d="M 114 396 C 185 384 232 346 286 322 C 334 301 368 290 404 282" fill="none" stroke="url(#paretoGrad)" stroke-width="18" stroke-linecap="round"/>
  <circle cx="116" cy="396" r="17" fill="#34D399" stroke="#0B1428" stroke-width="6"/>
  <circle cx="268" cy="330" r="17" fill="#22D3EE" stroke="#0B1428" stroke-width="6"/>
  <circle cx="404" cy="282" r="19" fill="#F8FAFC" stroke="#22D3EE" stroke-width="6"/>
</svg>
"""


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _over(dst: np.ndarray, src_rgb: np.ndarray, src_alpha: np.ndarray) -> np.ndarray:
    """Porter-Duff alpha-over blend onto premultiplied/straight float32 RGBA canvas."""
    a = np.clip(src_alpha, 0.0, 1.0)[..., None]
    out_rgb = src_rgb * a + dst[..., :3] * (1.0 - a)
    out_a = a + dst[..., 3:4] * (1.0 - a)
    return np.concatenate([out_rgb, out_a], axis=-1)


def _sd_rounded_box(px: np.ndarray, py: np.ndarray, bx: float, by: float, r: float) -> np.ndarray:
    qx = np.abs(px) - (bx - r)
    qy = np.abs(py) - (by - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - r


def _render_icon_rgba(size: int = 1024) -> Image.Image:
    """Render an analytically anti-aliased 1024x1024 RGBA ACDSO emblem via NumPy SDFs."""
    # Normalized coordinates in [0, 512]
    coords = (np.arange(size, dtype=np.float32) + 0.5) * (512.0 / float(size))
    xx, yy = np.meshgrid(coords, coords)
    aa = 512.0 / float(size) * 1.15  # ~0.58 units at 1024px for crisp anti-aliasing

    canvas = np.zeros((size, size, 4), dtype=np.float32)

    # 1. Rounded squircle background (centered at 256, 256, half-extent 236, radius 110)
    sd_box = _sd_rounded_box(xx - 256.0, yy - 256.0, 236.0, 236.0, 110.0)
    box_alpha = 1.0 - _smoothstep(-aa, aa, sd_box)

    # Rich deep obsidian-navy gradient with subtle cosmic nebula sheen
    u = np.clip((0.55 * (xx / 512.0) + 0.45 * (yy / 512.0)), 0.0, 1.0)
    bg_r = np.where(u < 0.55, 10.0 + (20.0 - 10.0) * (u / 0.55), 20.0 + (8.0 - 20.0) * ((u - 0.55) / 0.45))
    bg_g = np.where(u < 0.55, 18.0 + (44.0 - 18.0) * (u / 0.55), 44.0 + (15.0 - 44.0) * ((u - 0.55) / 0.45))
    bg_b = np.where(u < 0.55, 36.0 + (86.0 - 36.0) * (u / 0.55), 86.0 + (32.0 - 86.0) * ((u - 0.55) / 0.45))

    # Subtle radial nebula highlight behind star center
    d_star = np.hypot(xx - 256.0, yy - 206.0)
    nebula = np.exp(-((d_star / 165.0) ** 2))
    bg_rgb = np.stack(
        [
            np.clip(bg_r + nebula * 26.0, 0.0, 255.0),
            np.clip(bg_g + nebula * 40.0, 0.0, 255.0),
            np.clip(bg_b + nebula * 58.0, 0.0, 255.0),
        ],
        axis=-1,
    )
    canvas = _over(canvas, bg_rgb, box_alpha)

    # Crisp glass inner rim along squircle border
    rim_alpha = (1.0 - _smoothstep(0.0, aa * 1.5, np.abs(sd_box + 5.5) - 3.6)) * box_alpha * 0.55
    rim_rgb = np.stack(
        [
            56.0 + 40.0 * (1.0 - yy / 512.0),
            189.0 + 35.0 * (1.0 - yy / 512.0),
            248.0 * np.ones_like(xx),
        ],
        axis=-1,
    )
    canvas = _over(canvas, rim_rgb, rim_alpha)

    # 2. Warm golden host-star outer corona glow
    halo_a = (0.52 * np.exp(-((d_star / 108.0) ** 2)) + 0.16 * np.exp(-((d_star / 155.0) ** 2))) * box_alpha
    halo_rgb = np.broadcast_to(np.array([251.0, 191.0, 36.0], dtype=np.float32), (size, size, 3))
    canvas = _over(canvas, halo_rgb, halo_a)

    # 3. Analytical tilted orbital transit ring (ellipse rx=184, ry=64, angle=-18 deg)
    ang = math.radians(-18.0)
    ca, sa = math.cos(ang), math.sin(ang)
    dx_r = xx - 256.0
    dy_r = yy - 208.0
    ex = dx_r * ca + dy_r * sa
    ey = -dx_r * sa + dy_r * ca

    rx, ry = 184.0, 64.0
    # Accurate first-order Euclidean distance to ellipse F(x,y) = (x/rx)^2 + (y/ry)^2 - 1
    f_ell = (ex / rx) ** 2 + (ey / ry) ** 2 - 1.0
    grad_ell = np.hypot(2.0 * ex / (rx * rx), 2.0 * ey / (ry * ry))
    dist_ell = np.abs(f_ell) / np.maximum(grad_ell, 1e-6)

    # Gradient color along ring (sky blue -> cyan -> soft indigo)
    ring_t = np.clip((ex + rx) / (2.0 * rx), 0.0, 1.0)
    ring_rgb = np.stack(
        [
            34.0 + (129.0 - 34.0) * (ring_t**1.4),
            211.0 + (140.0 - 211.0) * (ring_t**1.6),
            248.0 * np.ones_like(xx),
        ],
        axis=-1,
    )

    # Back half of orbital ring (ey <= 0) goes BEHIND the star
    back_mask = _smoothstep(4.0, -4.0, ey)
    back_glow_a = 0.35 * np.exp(-((dist_ell / 18.0) ** 2)) * back_mask * box_alpha
    back_ring_a = (1.0 - _smoothstep(8.2 - aa, 8.2 + aa, dist_ell)) * back_mask * box_alpha * 0.90
    canvas = _over(canvas, ring_rgb, back_glow_a)
    canvas = _over(canvas, ring_rgb, back_ring_a)

    # 4. Smooth limb-darkened golden host star sphere (radius 68)
    star_r = 68.0
    star_alpha = (1.0 - _smoothstep(star_r - aa, star_r + aa, d_star)) * box_alpha
    # Offset specular center toward upper-left for smooth 3D illumination
    d_spec = np.hypot(xx - (256.0 - 20.0), yy - (206.0 - 22.0)) / (star_r * 1.45)
    t_s = np.clip(d_spec, 0.0, 1.0)
    # Limb darkening near outer edge
    limb = np.clip(1.0 - (d_star / star_r) ** 3 * 0.25, 0.65, 1.0)
    sr = np.clip((255.0 * (1.0 - 0.14 * t_s)) * limb, 0.0, 255.0)
    sg = np.clip((250.0 - 115.0 * (t_s**1.15)) * limb, 0.0, 255.0)
    sb = np.clip((225.0 - 210.0 * (t_s**0.85)) * limb, 0.0, 255.0)
    canvas = _over(canvas, np.stack([sr, sg, sb], axis=-1), star_alpha)

    # 5. Front half of orbital ring (ey >= 0) goes IN FRONT of the star
    front_mask = _smoothstep(-4.0, 4.0, ey)
    front_glow_a = 0.45 * np.exp(-((dist_ell / 18.0) ** 2)) * front_mask * box_alpha
    front_ring_a = (1.0 - _smoothstep(9.0 - aa, 9.0 + aa, dist_ell)) * front_mask * box_alpha
    canvas = _over(canvas, ring_rgb, front_glow_a)
    canvas = _over(canvas, ring_rgb, front_ring_a)

    # 6. Transiting exoplanet sphere positioned cleanly on the front-right orbital arc
    # Exact point on ellipse at theta = 0.34 rad (front-right, clear of star center)
    th_p = 0.36
    ex_p, ey_p = rx * math.cos(th_p), ry * math.sin(th_p)
    px_c = 256.0 + ex_p * ca - ey_p * sa
    py_c = 208.0 + ex_p * sa + ey_p * ca
    d_planet = np.hypot(xx - px_c, yy - py_c)
    # Soft cyan atmospheric halo + crisp obsidian planet body + cyan crescent rim
    p_halo = 0.55 * np.exp(-((d_planet / 36.0) ** 2)) * box_alpha
    canvas = _over(
        canvas,
        np.broadcast_to(np.array([34.0, 211.0, 238.0], dtype=np.float32), (size, size, 3)),
        p_halo,
    )
    p_rim_a = (1.0 - _smoothstep(27.0 - aa, 27.0 + aa, d_planet)) * box_alpha
    canvas = _over(
        canvas,
        np.broadcast_to(np.array([34.0, 211.0, 238.0], dtype=np.float32), (size, size, 3)),
        p_rim_a,
    )
    p_core_a = (1.0 - _smoothstep(20.5 - aa, 20.5 + aa, d_planet)) * box_alpha
    # Subtle star-facing crescent glow on left side of planet
    p_lit = np.clip((px_c - xx + 12.0) / 36.0, 0.0, 1.0) ** 2
    p_rgb = np.stack(
        [
            10.0 + p_lit * 26.0,
            20.0 + p_lit * 85.0,
            42.0 + p_lit * 115.0,
        ],
        axis=-1,
    )
    canvas = _over(canvas, p_rgb, p_core_a)

    # 7. Smooth analytical Pareto frontier curve underneath (cubic Bezier distance field)
    p0 = (116.0, 396.0)
    p1 = (195.0, 382.0)
    p2 = (288.0, 314.0)
    p3 = (404.0, 282.0)
    n_seg = 64
    ts = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)
    mt = 1.0 - ts
    bx = (mt**3) * p0[0] + 3 * (mt**2) * ts * p1[0] + 3 * mt * (ts**2) * p2[0] + (ts**3) * p3[0]
    by = (mt**3) * p0[1] + 3 * (mt**2) * ts * p1[1] + 3 * mt * (ts**2) * p2[1] + (ts**3) * p3[1]

    min_d2 = np.full((size, size), 1e12, dtype=np.float32)
    best_u = np.zeros((size, size), dtype=np.float32)
    for i in range(n_seg):
        ax, ay = float(bx[i]), float(by[i])
        vx, vy = float(bx[i + 1] - ax), float(by[i + 1] - ay)
        vv = max(vx * vx + vy * vy, 1e-6)
        proj = np.clip(((xx - ax) * vx + (yy - ay) * vy) / vv, 0.0, 1.0)
        cx_s = ax + proj * vx
        cy_s = ay + proj * vy
        d2 = (xx - cx_s) ** 2 + (yy - cy_s) ** 2
        closer = d2 < min_d2
        min_d2 = np.where(closer, d2, min_d2)
        u_seg = (float(i) + proj) / float(n_seg)
        best_u = np.where(closer, u_seg, best_u)

    dist_curve = np.sqrt(min_d2)
    cr = np.where(best_u < 0.5, 52.0 + (34.0 - 52.0) * (best_u * 2.0), 34.0 + (248.0 - 34.0) * ((best_u - 0.5) * 2.0))
    cg = np.where(best_u < 0.5, 211.0, 211.0 + (250.0 - 211.0) * ((best_u - 0.5) * 2.0))
    cb = np.where(best_u < 0.5, 153.0 + (238.0 - 153.0) * (best_u * 2.0), 238.0 + (252.0 - 238.0) * ((best_u - 0.5) * 2.0))
    curve_rgb = np.stack([cr, cg, cb], axis=-1)

    curve_glow_a = 0.42 * np.exp(-((dist_curve / 19.0) ** 2)) * box_alpha
    curve_a = (1.0 - _smoothstep(8.8 - aa, 8.8 + aa, dist_curve)) * box_alpha
    canvas = _over(canvas, curve_rgb, curve_glow_a)
    canvas = _over(canvas, curve_rgb, curve_a)

    # 3 crisp Pareto frontier nodes
    mid_idx = n_seg // 2
    nodes = [
        ((p0[0], p0[1]), 18.0, (52.0, 211.0, 153.0), (11.0, 20.0, 40.0)),
        ((float(bx[mid_idx]), float(by[mid_idx])), 18.0, (34.0, 211.0, 238.0), (11.0, 20.0, 40.0)),
        ((p3[0], p3[1]), 20.0, (248.0, 250.0, 252.0), (34.0, 211.0, 238.0)),
    ]
    for (nx, ny), nr, fill_c, rim_c in nodes:
        dn = np.hypot(xx - nx, yy - ny)
        n_rim = (1.0 - _smoothstep(nr + 5.5 - aa, nr + 5.5 + aa, dn)) * box_alpha
        n_fill = (1.0 - _smoothstep(nr - aa, nr + aa, dn)) * box_alpha
        canvas = _over(canvas, np.broadcast_to(np.array(rim_c, dtype=np.float32), (size, size, 3)), n_rim)
        canvas = _over(canvas, np.broadcast_to(np.array(fill_c, dtype=np.float32), (size, size, 3)), n_fill)

    # Final hard clip to squircle mask
    canvas[..., 3] = np.clip(canvas[..., 3] * box_alpha, 0.0, 1.0)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(np.round(canvas[..., :3]), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.round(canvas[..., 3] * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def generate_all_icons() -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    WEBUI_STATIC.mkdir(parents=True, exist_ok=True)

    master = _render_icon_rgba(1024)

    png_512 = ASSETS_DIR / "acdso-512.png"
    png_256 = ASSETS_DIR / "acdso-256.png"
    ico_path = ASSETS_DIR / "acdso.ico"
    svg_path = ASSETS_DIR / "acdso.svg"

    master.resize((512, 512), Image.Resampling.LANCZOS).save(png_512, format="PNG")
    master.resize((256, 256), Image.Resampling.LANCZOS).save(png_256, format="PNG")
    master.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    svg_path.write_text(ICON_SVG, encoding="utf-8")

    # Sync to WebUI static assets
    shutil.copy2(ico_path, WEBUI_STATIC / "acdso.ico")
    shutil.copy2(png_256, WEBUI_STATIC / "acdso-icon.png")
    shutil.copy2(svg_path, WEBUI_STATIC / "acdso-icon.svg")

    return {
        "ico": ico_path,
        "png_256": png_256,
        "png_512": png_512,
        "svg": svg_path,
        "webui_ico": WEBUI_STATIC / "acdso.ico",
        "webui_png": WEBUI_STATIC / "acdso-icon.png",
        "webui_svg": WEBUI_STATIC / "acdso-icon.svg",
    }


if __name__ == "__main__":
    written = generate_all_icons()
    for k, p in written.items():
        print(f"[generate_icons] {k}: {p} ({p.stat().st_size:,} bytes)")
