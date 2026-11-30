#!/usr/bin/env python3
"""
Render the folded Villin Headpiece (HP35) reference structure (PDB: 2F4K)
with the five structural observables marked for a single-column PRL figure.

Usage:
    python3 render_observables.py

Dependencies:
    - Python 3 standard library only (no third-party packages needed)
    - rsvg-convert (installed at /opt/homebrew/bin/rsvg-convert) for PDF/PNG export
"""

import math
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDB_PATH = HERE / "2F4K.pdb"
SVG_OUT = HERE / "observables.svg"
PDF_OUT = HERE / "observables.pdf"
PNG_OUT = HERE / "observables.png"

# ==============================================================================
# EDITABLE TEXT LABELS & TYPOGRAPHY (Sized for PRL single-column width ~3.375 in)
# ==============================================================================
FONT_FAMILY = "Times New Roman, Times, serif"
TITLE_SIZE = 31.0
SUBTITLE_SIZE = 23.0

LABELS = {
    "phi3": {
        "title": '<tspan font-weight="bold">Asp3</tspan><tspan dx="6.8" font-style="italic" font-weight="bold">ϕ</tspan><tspan dy="5.8" font-size="21.5" font-weight="bold">3</tspan>',
        "subtitle": 'N-cap dihedral (N<tspan dy="4.2" font-size="16.5">3</tspan><tspan dy="-4.2">–C</tspan><tspan font-style="italic">α</tspan><tspan dy="4.2" font-size="16.5">3</tspan><tspan dy="-4.2">)</tspan>',
    },
    "psi2": {
        "title": '<tspan font-weight="bold">Ser2</tspan><tspan dx="6.8" font-style="italic" font-weight="bold">ψ</tspan><tspan dy="5.8" font-size="21.5" font-weight="bold">2</tspan>',
        "subtitle": 'N-terminal dihedral (C<tspan font-style="italic">α</tspan><tspan dy="4.2" font-size="16.5">2</tspan><tspan dy="-4.2">–C</tspan><tspan dy="4.2" font-size="16.5">2</tspan><tspan dy="-4.2">)</tspan>',
    },
    "d41": {
        "title": '<tspan font-weight="bold">Glu4···Leu1 (</tspan><tspan font-style="italic" font-weight="bold">d</tspan><tspan dy="5.8" font-size="20.5">4,1</tspan><tspan dy="-5.8" font-weight="bold">)</tspan>',
        "subtitle": "N-cap distance",
    },
    "dcore": {
        "title": '<tspan font-weight="bold">Phe6, 10, 17 (</tspan><tspan font-style="italic" font-weight="bold">d</tspan><tspan dy="5.8" font-size="20.5">core</tspan><tspan dy="-5.8" font-weight="bold">)</tspan>',
        "subtitle": "Aromatic core",
    },
    "nh3": {
        "title": '<tspan font-weight="bold">C-terminal</tspan><tspan dx="6.8" font-style="italic" font-weight="bold">α</tspan><tspan font-weight="bold">-helix (</tspan><tspan font-style="italic" font-weight="bold">n</tspan><tspan dy="5.8" font-size="20.5">H3</tspan><tspan dy="-5.8" font-weight="bold">)</tspan>',
        "subtitle": "Residues 22–32",
    },
    "nterm": 'N<tspan dx="4.5" font-style="normal" font-weight="normal">(Leu1)</tspan>',
    "cterm": 'C<tspan dx="4.5" font-style="normal" font-weight="normal">(Phe35)</tspan>',
    "leu1_o": "Leu1&#160;O",
    "glu4_n": "Glu4&#160;N",
    "phe6": "Phe6",
    "phe10": "Phe10",
    "phe17": "Phe17",
    "h3": "H3",
    "panel": '<tspan font-weight="bold">b</tspan><tspan dx="22.0">Villin headpiece</tspan>',
}
# ==============================================================================


# --- 3D Vector Math ---
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a):
    return math.sqrt(max(1e-18, dot(a, a)))


def unit(a):
    n = norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def lerp3(a, b, t):
    return (
        a[0] * (1.0 - t) + b[0] * t,
        a[1] * (1.0 - t) + b[1] * t,
        a[2] * (1.0 - t) + b[2] * t,
    )


# --- Color & Lighting Utilities ---
def hex_to_rgb(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def rgb_to_hex(rgb):
    r = max(0, min(255, int(round(rgb[0] * 255))))
    g = max(0, min(255, int(round(rgb[1] * 255))))
    b = max(0, min(255, int(round(rgb[2] * 255))))
    return f"#{r:02x}{g:02x}{b:02x}"


def shade_color(base_hex, normal, is_metallic=False):
    base = hex_to_rgb(base_hex)
    L1 = unit((-0.36, 0.50, 0.79))
    L2 = unit((0.44, -0.28, 0.85))
    V = (0.0, 0.0, 1.0)
    H1 = unit(add(L1, V))
    d1 = max(0.0, dot(normal, L1))
    d2 = max(0.0, dot(normal, L2))
    spec = (max(0.0, dot(normal, H1)) ** (36.0 if is_metallic else 24.0)) * (
        0.30 if is_metallic else 0.20
    )
    amb = 0.46 + 0.05 * normal[1]
    inten = amb + 0.46 * d1 + 0.16 * d2
    out = (
        min(1.0, base[0] * inten + spec),
        min(1.0, base[1] * inten + spec),
        min(1.0, base[2] * inten + spec),
    )
    return rgb_to_hex(out)


# --- Parse heavy atoms from 2F4K.pdb (residues 42..76 -> 1..35; NLE at 24, 29) ---
pts_raw = {}
with open(PDB_PATH) as f:
    for line in f:
        if line.startswith(("ATOM  ", "HETATM")):
            rname = line[17:20].strip()
            if rname == "HOH":
                continue
            alt = line[16]
            if alt not in (" ", "A"):
                continue
            name = line[12:16].strip()
            elem = line[76:78].strip()
            if (
                elem == "H"
                or name.startswith("H")
                or (name[:1].isdigit() and "H" in name)
            ):
                continue
            resi = int(line[22:26]) - 41
            coord = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            pts_raw[(resi, name)] = coord

cas_raw = [pts_raw[(i, "CA")] for i in range(1, 36)]
centroid = tuple(sum(p[k] for p in cas_raw) / 35.0 for k in range(3))

# Intrinsic 3-helix bundle frame: C-cap left, N-cap right, Helix 2 top
c_nterm = tuple(sum(pts_raw[(i, "CA")][k] for i in range(1, 6)) / 5.0 for k in range(3))
c_cterm = tuple(
    sum(pts_raw[(i, "CA")][k] for i in range(30, 36)) / 6.0 for k in range(3)
)
c_h2 = tuple(sum(pts_raw[(i, "CA")][k] for i in range(14, 20)) / 6.0 for k in range(3))
c_bot = tuple(0.5 * (c_nterm[k] + c_cterm[k]) for k in range(3))

ex0 = unit(sub(c_nterm, c_cterm))
ey_raw = sub(c_h2, c_bot)
ey0 = unit(sub(ey_raw, scale(ex0, dot(ey_raw, ex0))))
ez0 = cross(ex0, ey0)


def apply_camera(p, pitch_deg=28.0, yaw_deg=33.0, roll_deg=-2.0):
    q = sub(p, centroid)
    x, y, z = dot(q, ex0), dot(q, ey0), dot(q, ez0)
    ry = math.radians(yaw_deg)
    x, z = math.cos(ry) * x + math.sin(ry) * z, -math.sin(ry) * x + math.cos(ry) * z
    rx = math.radians(pitch_deg)
    y, z = math.cos(rx) * y - math.sin(rx) * z, math.sin(rx) * y + math.cos(rx) * z
    rz = math.radians(roll_deg)
    x, y = math.cos(rz) * x - math.sin(rz) * y, math.sin(rz) * x + math.cos(rz) * y
    return (x, y, z)


pts = {k: apply_camera(v) for k, v in pts_raw.items()}

# Compact single-column aspect ratio matching trpcage_observables
W, H = 968, 666
CX, CY = 430.0, 321.0
SCALE = 22.8
FOCAL = 72.0


def proj(p):
    persp = FOCAL / max(24.0, FOCAL - p[2])
    sx = CX + p[0] * SCALE * persp
    sy = CY - p[1] * SCALE * persp
    return (sx, sy, persp)


def catmull_rom(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    out = []
    for k in range(3):
        v = 0.5 * (
            (2.0 * p1[k])
            + (-p0[k] + p2[k]) * t
            + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
            + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
        )
        out.append(v)
    return tuple(out)


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def helix_weight(rs):
    # H1: 4..10.2, H2: 14.0..18.8, H3: 22.0..31.6
    w1 = 1.0 - smoothstep(9.95, 10.55, rs)
    w2 = smoothstep(13.65, 14.25, rs) * (1.0 - smoothstep(18.45, 19.05, rs))
    w3 = smoothstep(21.65, 22.25, rs) * (1.0 - smoothstep(31.20, 31.85, rs))
    return max(w1, w2, w3)


ca_list = [pts[(i, "CA")] for i in range(1, 36)]
p_pre = add(ca_list[0], sub(ca_list[0], ca_list[1]))
p_post = add(ca_list[-1], sub(ca_list[-1], ca_list[-2]))
ca_ext = [p_pre] + ca_list + [p_post]

b_guides = []
for i in range(1, 36):
    co = unit(sub(pts[(i, "O")], pts[(i, "C")]))
    if b_guides and dot(co, b_guides[-1]) < 0:
        co = scale(co, -1.0)
    b_guides.append(co)

for _ in range(3):
    sm = [b_guides[0]]
    for j in range(1, 34):
        v = add(
            scale(b_guides[j - 1], 0.25),
            add(scale(b_guides[j], 0.50), scale(b_guides[j + 1], 0.25)),
        )
        sm.append(unit(v))
    sm.append(b_guides[-1])
    b_guides = sm
b_ext = [b_guides[0]] + b_guides + [b_guides[-1]]

primitives = []
svg_defs = []
grad_counter = [0]

COL_HELIX_OUT = "#395B9E"
COL_HELIX_IN = "#98BFE6"
COL_COIL = "#BDC6D1"


def build_backbone_ribbon(res_start=4, res_end=33):
    NSUB = 34
    NTHETA = 24
    s_pts, s_braw, s_res = [], [], []
    n_segs = res_end - res_start
    for seg_i in range(n_segs):
        r_curr = res_start + seg_i
        for sub_i in range(NSUB + (1 if seg_i == n_segs - 1 else 0)):
            t = sub_i / float(NSUB)
            p = catmull_rom(
                ca_ext[r_curr - 1],
                ca_ext[r_curr],
                ca_ext[r_curr + 1],
                ca_ext[r_curr + 2],
                t,
            )
            b = unit(
                catmull_rom(
                    b_ext[r_curr - 1],
                    b_ext[r_curr],
                    b_ext[r_curr + 1],
                    b_ext[r_curr + 2],
                    t,
                )
            )
            s_pts.append(p)
            s_braw.append(b)
            s_res.append(r_curr + t)

    frames = []
    N_p = len(s_pts)
    for idx in range(N_p):
        p_prev = s_pts[max(0, idx - 1)]
        p_next = s_pts[min(N_p - 1, idx + 1)]
        T = unit(sub(p_next, p_prev))
        b0 = s_braw[idx]
        B = unit(sub(b0, scale(T, dot(b0, T))))
        if frames and dot(B, frames[-1][2]) < 0:
            B = scale(B, -1.0)
        N = cross(T, B)
        frames.append((T, N, B))

    # Determine outward radial sign of N for each of the 3 helices independently
    h_centers = {
        1: tuple(sum(pts[(i, "CA")][m] for i in range(4, 11)) / 7.0 for m in range(3)),
        2: tuple(sum(pts[(i, "CA")][m] for i in range(14, 20)) / 6.0 for m in range(3)),
        3: tuple(
            sum(pts[(i, "CA")][m] for i in range(22, 33)) / 11.0 for m in range(3)
        ),
    }
    h_signs = {}
    for hid, (ra, rb) in [(1, (4.5, 9.8)), (2, (14.2, 18.8)), (3, (22.5, 31.5))]:
        ndot = 0.0
        hc = h_centers[hid]
        for idx in range(N_p):
            if ra <= s_res[idx] <= rb:
                ndot += dot(frames[idx][1], sub(s_pts[idx], hc))
        h_signs[hid] = 1.0 if ndot >= 0.0 else -1.0

    def outer_sign_at(rs):
        if rs < 12.0:
            return h_signs[1]
        elif rs < 20.6:
            return h_signs[2]
        else:
            return h_signs[3]

    rings = []
    for idx in range(N_p):
        p = s_pts[idx]
        T, N, B = frames[idx]
        rs = s_res[idx]
        hw = helix_weight(rs)
        r_coil = 0.255
        r_b = r_coil * (1.0 - hw) + 1.15 * hw
        r_n = r_coil * (1.0 - hw) + 0.21 * hw
        ring_pts, ring_nrms = [], []
        for k in range(NTHETA):
            th = 2.0 * math.pi * k / NTHETA
            ct, st = math.cos(th), math.sin(th)
            pos = add(p, add(scale(B, r_b * ct), scale(N, r_n * st)))
            nrm = unit(add(scale(B, ct / r_b), scale(N, st / r_n)))
            ring_pts.append(pos)
            ring_nrms.append(nrm)
        rings.append((rs, hw, ring_pts, ring_nrms))

    for idx in range(N_p - 1):
        rs0, hw0, rp0, rn0 = rings[idx]
        rs1, hw1, rp1, rn1 = rings[idx + 1]
        hw = 0.5 * (hw0 + hw1)
        osign = outer_sign_at(0.5 * (rs0 + rs1))
        for k in range(NTHETA):
            kn = (k + 1) % NTHETA
            q00, q10, q11, q01 = rp0[k], rp1[k], rp1[kn], rp0[kn]
            n_avg = unit(add(add(rn0[k], rn1[k]), add(rn1[kn], rn0[kn])))
            z_c = 0.25 * (q00[2] + q10[2] + q11[2] + q01[2])
            th_mid = 2.0 * math.pi * (k + 0.5) / NTHETA
            is_outer = (math.sin(th_mid) * osign) >= 0.0
            h_col = COL_HELIX_OUT if is_outer else COL_HELIX_IN
            if hw > 0.98:
                c_hex = h_col
            elif hw < 0.02:
                c_hex = COL_COIL
            else:
                c1, c2 = hex_to_rgb(COL_COIL), hex_to_rgb(h_col)
                c_hex = rgb_to_hex(
                    tuple(c1[m] * (1 - hw) + c2[m] * hw for m in range(3))
                )
            fill = shade_color(
                c_hex,
                n_avg if n_avg[2] >= 0 else scale(n_avg, -0.35),
                is_metallic=(hw > 0.5),
            )
            s00, s10, s11, s01 = proj(q00), proj(q10), proj(q11), proj(q01)
            pts_str = f"{s00[0]:.2f},{s00[1]:.2f} {s10[0]:.2f},{s10[1]:.2f} {s11[0]:.2f},{s11[1]:.2f} {s01[0]:.2f},{s01[1]:.2f}"
            if hw > 0.5 and abs(math.cos(th_mid)) > 0.95:
                poly = f'<polygon points="{pts_str}" fill="{fill}" stroke="#233863" stroke-width="0.50" stroke-linejoin="round"/>'
            else:
                poly = f'<polygon points="{pts_str}" fill="{fill}" stroke="{fill}" stroke-width="0.40" stroke-linejoin="round"/>'
            primitives.append((z_c, poly))

    # Start cap at Glu4 CA (helix ribbon cap)
    p_c0 = s_pts[0]
    n_cap0 = scale(frames[0][0], -1.0)
    fill0 = shade_color(COL_HELIX_OUT, n_cap0)
    sp0 = [proj(q) for q in rings[0][2]]
    pts_str0 = " ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in sp0)
    primitives.append(
        (
            p_c0[2],
            f'<polygon points="{pts_str0}" fill="{fill0}" stroke="#233863" stroke-width="0.6"/>',
        )
    )

    # End cap at Phe35 CA (coil cap)
    p_c1 = s_pts[-1]
    n_cap1 = frames[-1][0]
    fill1 = shade_color(COL_COIL, n_cap1)
    sp1 = [proj(q) for q in rings[-1][2]]
    pts_str1 = " ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in sp1)
    primitives.append(
        (
            p_c1[2],
            f'<polygon points="{pts_str1}" fill="{fill1}" stroke="#7B8794" stroke-width="0.5"/>',
        )
    )


build_backbone_ribbon(4, 35)


def add_sphere(
    pos, radius_ang, base_hex, outline_hex="#2D3748", outline_w=0.85, z_bias=0.0
):
    sx, sy, persp = proj(pos)
    r_px = radius_ang * SCALE * persp
    gid = f"sph_{grad_counter[0]}"
    grad_counter[0] += 1
    rgb = hex_to_rgb(base_hex)
    hi = rgb_to_hex(
        (
            min(1.0, rgb[0] * 1.35 + 0.32),
            min(1.0, rgb[1] * 1.35 + 0.32),
            min(1.0, rgb[2] * 1.35 + 0.32),
        )
    )
    mid = base_hex
    lo = rgb_to_hex((rgb[0] * 0.50, rgb[1] * 0.50, rgb[2] * 0.50))
    svg_defs.append(
        f'<radialGradient id="{gid}" cx="35%" cy="32%" r="65%">'
        f'<stop offset="0%" stop-color="{hi}"/>'
        f'<stop offset="52%" stop-color="{mid}"/>'
        f'<stop offset="100%" stop-color="{lo}"/>'
        f"</radialGradient>"
    )
    el = f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="{r_px:.2f}" fill="url(#{gid})" stroke="{outline_hex}" stroke-width="{outline_w:.2f}"/>'
    primitives.append((pos[2] + z_bias, el))


def add_cylinder(
    p1,
    p2,
    radius_ang,
    base_hex,
    r_trim1=0.0,
    r_trim2=0.0,
    nslices=7,
    nfacets=16,
    highlight_rim=None,
):
    v = sub(p2, p1)
    L = norm(v)
    if L < 1e-6:
        return
    u = scale(v, 1.0 / L)
    a = add(p1, scale(u, r_trim1))
    b = sub(p2, scale(u, r_trim2))
    if dot(sub(b, a), u) <= 0.02:
        a, b = p1, p2
    ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
    e1 = unit(cross(ref, u))
    e2 = cross(u, e1)
    for si in range(nslices):
        t0 = si / float(nslices)
        t1 = (si + 1) / float(nslices)
        c0 = lerp3(a, b, t0)
        c1 = lerp3(a, b, t1)
        for k in range(nfacets):
            th0 = 2.0 * math.pi * k / nfacets
            th1 = 2.0 * math.pi * (k + 1) / nfacets
            thm = 0.5 * (th0 + th1)
            n0 = add(scale(e1, math.cos(th0)), scale(e2, math.sin(th0)))
            n1 = add(scale(e1, math.cos(th1)), scale(e2, math.sin(th1)))
            nm = add(scale(e1, math.cos(thm)), scale(e2, math.sin(thm)))
            q00 = add(c0, scale(n0, radius_ang))
            q10 = add(c1, scale(n0, radius_ang))
            q11 = add(c1, scale(n1, radius_ang))
            q01 = add(c0, scale(n1, radius_ang))
            zc = 0.25 * (q00[2] + q10[2] + q11[2] + q01[2])
            fill = shade_color(base_hex, nm, is_metallic=True)
            s00, s10, s11, s01 = proj(q00), proj(q10), proj(q11), proj(q01)
            pts_str = f"{s00[0]:.2f},{s00[1]:.2f} {s10[0]:.2f},{s10[1]:.2f} {s11[0]:.2f},{s11[1]:.2f} {s01[0]:.2f},{s01[1]:.2f}"
            primitives.append(
                (
                    zc,
                    f'<polygon points="{pts_str}" fill="{fill}" stroke="{fill}" stroke-width="0.35"/>',
                )
            )
        if highlight_rim:
            for sgn in (-1.0, 1.0):
                qa = proj(add(c0, scale(e1, sgn * radius_ang)))
                qb = proj(add(c1, scale(e1, sgn * radius_ang)))
                z_rim = 0.5 * (c0[2] + c1[2])
                primitives.append(
                    (
                        z_rim + 0.02,
                        f'<line x1="{qa[0]:.2f}" y1="{qa[1]:.2f}" x2="{qb[0]:.2f}" y2="{qb[1]:.2f}" stroke="{highlight_rim}" stroke-width="0.85" stroke-linecap="round"/>',
                    )
                )


def add_torsion_arrow_3d(p1, p2, ring_radius, color_hex, dark_hex, flip_dir=1):
    m = lerp3(p1, p2, 0.5)
    u = unit(sub(p2, p1))
    if flip_dir < 0:
        u = scale(u, -1.0)
    z_hat = (0.0, 0.0, 1.0)
    u_tilted = u
    if abs(u[2]) < 0.46:
        u_tilted = unit(
            add(scale(u, 0.86), scale(z_hat, 0.51 * (1.0 if flip_dir > 0 else -1.0)))
        )
    zxu = cross(z_hat, u_tilted)
    e1 = unit(zxu) if norm(zxu) > 1e-4 else (1.0, 0.0, 0.0)
    e2 = cross(u_tilted, e1)

    def arc_svg_pts(th_a_deg, th_b_deg, n_steps):
        out = []
        for i in range(n_steps + 1):
            th = math.radians(th_a_deg + (th_b_deg - th_a_deg) * (i / float(n_steps)))
            c_pt = add(
                m,
                add(
                    scale(e2, ring_radius * math.cos(th)),
                    scale(e1, ring_radius * math.sin(th)),
                ),
            )
            out.append(proj(c_pt))
        return out

    back_pts = arc_svg_pts(-210.0, -88.0, 24)
    back_d = "M " + " L ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in back_pts)
    col_back = shade_color(color_hex, (0.0, 0.0, -1.0))
    primitives.append(
        (
            m[2] - 0.85,
            f'<path d="{back_d}" fill="none" stroke="{col_back}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>',
        )
    )

    front_pts = arc_svg_pts(-90.0, 56.0, 32)
    front_d = "M " + " L ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in front_pts)
    primitives.append(
        (
            m[2] + 0.82,
            f'<path d="{front_d}" fill="none" stroke="#FFFFFF" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>',
        )
    )
    primitives.append(
        (
            m[2] + 0.85,
            f'<path d="{front_d}" fill="none" stroke="{color_hex}" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>',
        )
    )

    sp_prev = front_pts[-3]
    sp_tip = front_pts[-1]
    dx, dy = sp_tip[0] - sp_prev[0], sp_tip[1] - sp_prev[1]
    L2d = math.hypot(dx, dy)
    if L2d > 1e-5:
        ux, uy = dx / L2d, dy / L2d
        nx, ny = -uy, ux
        ah_len = 9.8
        ah_wid = 5.2
        tip_x, tip_y = sp_tip[0] + ux * 3.8, sp_tip[1] + uy * 3.8
        b1x, b1y = tip_x - ux * ah_len + nx * ah_wid, tip_y - uy * ah_len + ny * ah_wid
        b2x, b2y = tip_x - ux * ah_len - nx * ah_wid, tip_y - uy * ah_len - ny * ah_wid
        primitives.append(
            (
                m[2] + 0.88,
                f'<polygon points="{tip_x:.2f},{tip_y:.2f} {b1x:.2f},{b1y:.2f} {b2x:.2f},{b2y:.2f}" fill="#FFFFFF" stroke="#FFFFFF" stroke-width="2.1" stroke-linejoin="round"/>',
            )
        )
        primitives.append(
            (
                m[2] + 0.90,
                f'<polygon points="{tip_x:.2f},{tip_y:.2f} {b1x:.2f},{b1y:.2f} {b2x:.2f},{b2y:.2f}" fill="{color_hex}" stroke="{dark_hex}" stroke-width="0.85" stroke-linejoin="round"/>',
            )
        )


COL_C_NEUT = "#94A0AD"
COL_N_ATOM = "#2B6CB0"
COL_O_ATOM = "#D63A2F"
R_BOND_BB = 0.165
R_BOND_HI = 0.255

# Accent colors matching trpcage_observables palette
COL_PHI3 = "#D97706"
COL_PHI3_DARK = "#92400E"
COL_PSI2 = "#0D9488"
COL_PSI2_DARK = "#115E59"
COL_D41 = "#7C3AED"
COL_CORE = "#C53030"
COL_PHE_RING = "#B47B7B"
COL_PHE_RIM = "#633E3E"

# --- N-terminal all-atom backbone (Leu1 - Ser2 - Asp3 - Glu4) ---
nterm_atoms = [
    ((1, "N"), COL_N_ATOM, 0.36),
    ((1, "CA"), COL_C_NEUT, 0.35),
    ((1, "C"), COL_C_NEUT, 0.35),
    ((1, "O"), COL_O_ATOM, 0.44),
    ((2, "N"), COL_N_ATOM, 0.37),
    ((2, "CA"), "#14B8A6", 0.44),
    ((2, "C"), "#14B8A6", 0.43),
    ((3, "N"), COL_N_ATOM, 0.43),
    ((3, "CA"), "#F59E0B", 0.44),
    ((3, "C"), COL_C_NEUT, 0.36),
    ((4, "N"), COL_N_ATOM, 0.44),
    ((4, "CA"), COL_C_NEUT, 0.35),
]
for k, col, rad in nterm_atoms:
    add_sphere(pts[k], rad, col)

for k1, k2 in [
    ((1, "N"), (1, "CA")),
    ((1, "CA"), (1, "C")),
    ((1, "C"), (1, "O")),
    ((1, "C"), (2, "N")),
    ((2, "N"), (2, "CA")),
    ((2, "C"), (3, "N")),
    ((3, "CA"), (3, "C")),
    ((3, "C"), (4, "N")),
    ((4, "N"), (4, "CA")),
]:
    add_cylinder(
        pts[k1], pts[k2], R_BOND_BB, COL_C_NEUT, 0.24, 0.24, highlight_rim="#4A5568"
    )

# Highlighted rotatable bonds & 3D torsion arrows
add_cylinder(
    pts[(2, "CA")],
    pts[(2, "C")],
    R_BOND_HI,
    COL_PSI2,
    0.30,
    0.30,
    highlight_rim=COL_PSI2_DARK,
)
add_torsion_arrow_3d(
    pts[(2, "CA")], pts[(2, "C")], 0.80, COL_PSI2, COL_PSI2_DARK, flip_dir=1
)

add_cylinder(
    pts[(3, "N")],
    pts[(3, "CA")],
    R_BOND_HI,
    COL_PHI3,
    0.30,
    0.30,
    highlight_rim=COL_PHI3_DARK,
)
add_torsion_arrow_3d(
    pts[(3, "N")], pts[(3, "CA")], 0.80, COL_PHI3, COL_PHI3_DARK, flip_dir=1
)

# d_{4,1} dashed arc between Leu1 O and Glu4 N (gentle inward bow for 2D separation from Ser2 C)
p_o1 = pts[(1, "O")]
p_n4 = pts[(4, "N")]
s_o1 = proj(p_o1)
s_n4 = proj(p_n4)
z_d41 = max(p_o1[2], p_n4[2]) + 0.55
dx41, dy41 = s_n4[0] - s_o1[0], s_n4[1] - s_o1[1]
L41 = math.hypot(dx41, dy41)
ux41, uy41 = dx41 / L41, dy41 / L41
# Trim endpoints to sphere rims and bow slightly left (-18 px) away from Ser2/Asp3 bonds
p41_a = (s_o1[0] + ux41 * 10.5 - 2.0, s_o1[1] + uy41 * 10.5)
p41_b = (s_n4[0] - ux41 * 10.5 - 2.0, s_n4[1] - uy41 * 10.5)
ctrl41 = (0.5 * (p41_a[0] + p41_b[0]) - 22.0, 0.5 * (p41_a[1] + p41_b[1]))
d41_path = f"M {p41_a[0]:.2f},{p41_a[1]:.2f} Q {ctrl41[0]:.2f},{ctrl41[1]:.2f} {p41_b[0]:.2f},{p41_b[1]:.2f}"
primitives.append(
    (
        z_d41 - 0.02,
        f'<path d="{d41_path}" fill="none" stroke="#FFFFFF" stroke-width="5.4" stroke-linecap="round"/>',
    )
)
primitives.append(
    (
        z_d41,
        f'<path d="{d41_path}" fill="none" stroke="{COL_D41}" stroke-width="3.2" stroke-dasharray="6.5,4.8" stroke-linecap="round"/>',
    )
)

# --- Aromatic core triad: Phe6, Phe10, Phe17 side chains & ring-centroid distances (d_{core}) ---
RING_CYCLE = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
phe_centroids = {}
for r_phe in (6, 10, 17):
    # CA-CB-CG stem
    add_sphere(pts[(r_phe, "CA")], 0.28, COL_C_NEUT)
    add_sphere(pts[(r_phe, "CB")], 0.28, COL_C_NEUT)
    add_cylinder(
        pts[(r_phe, "CA")],
        pts[(r_phe, "CB")],
        0.145,
        COL_C_NEUT,
        0.18,
        0.18,
        highlight_rim="#4A5568",
    )
    add_cylinder(
        pts[(r_phe, "CB")],
        pts[(r_phe, "CG")],
        0.145,
        COL_C_NEUT,
        0.18,
        0.18,
        highlight_rim="#4A5568",
    )

    # 6-membered phenyl ring polygon + bonds + carbon spheres
    ring_3d = [pts[(r_phe, a)] for a in RING_CYCLE]
    c_ring = tuple(sum(q[m] for q in ring_3d) / 6.0 for m in range(3))
    phe_centroids[r_phe] = c_ring

    ring_2d = [proj(q) for q in ring_3d]
    ring_pts_str = " ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in ring_2d)
    primitives.append(
        (
            c_ring[2] - 0.18,
            f'<polygon points="{ring_pts_str}" fill="#FC8181" fill-opacity="0.22" stroke="none"/>',
        )
    )

    for idx_a in range(6):
        pa = ring_3d[idx_a]
        pb = ring_3d[(idx_a + 1) % 6]
        add_sphere(pa, 0.25, COL_PHE_RING, outline_hex=COL_PHE_RIM, outline_w=0.75)
        add_cylinder(pa, pb, 0.135, COL_PHE_RING, 0.16, 0.16, highlight_rim=COL_PHE_RIM)

# Pairwise ring-centroid dashed triangle + prominent centroid markers
z_core_tri = max(c[2] for c in phe_centroids.values()) + 0.65
for ra, rb in ((6, 10), (6, 17), (10, 17)):
    sa = proj(phe_centroids[ra])
    sb = proj(phe_centroids[rb])
    dxc, dyc = sb[0] - sa[0], sb[1] - sa[1]
    Lc = math.hypot(dxc, dyc)
    uxc, uyc = dxc / Lc, dyc / Lc
    trim_px = 8.0
    x1c, y1c = sa[0] + uxc * trim_px, sa[1] + uyc * trim_px
    x2c, y2c = sb[0] - uxc * trim_px, sb[1] - uyc * trim_px
    primitives.append(
        (
            z_core_tri - 0.03,
            f'<line x1="{x1c:.2f}" y1="{y1c:.2f}" x2="{x2c:.2f}" y2="{y2c:.2f}" stroke="#FFFFFF" stroke-width="5.0" stroke-linecap="round"/>',
        )
    )
    primitives.append(
        (
            z_core_tri,
            f'<line x1="{x1c:.2f}" y1="{y1c:.2f}" x2="{x2c:.2f}" y2="{y2c:.2f}" stroke="{COL_CORE}" stroke-width="3.0" stroke-dasharray="6.0,4.4" stroke-linecap="round"/>',
        )
    )

for r_phe, c_ring in phe_centroids.items():
    add_sphere(
        c_ring,
        0.27,
        "#E53E3E",
        outline_hex="#742A2A",
        outline_w=1.05,
        z_bias=(z_core_tri - c_ring[2] + 0.10),
    )

primitives.sort(key=lambda item: item[0])

# --- 2D Overlay Annotations ---
overlays = []

if LABELS.get("panel"):
    overlays.append(
        f'<text x="19.6" y="48.0" text-anchor="start" font-family="{FONT_FAMILY}" font-size="49.0" fill="#1A202C">{LABELS["panel"]}</text>'
    )

# Terminus labels
s_n1 = proj(pts[(1, "N")])
s_c35 = proj(pts[(35, "CA")])
if LABELS["nterm"]:
    overlays.append(
        f'<text x="{s_n1[0]+14:.1f}" y="{s_n1[1]+18:.1f}" text-anchor="start" font-family="{FONT_FAMILY}" font-size="22.0" font-style="italic" font-weight="bold" fill="#64748B">{LABELS["nterm"]}</text>'
    )
if LABELS["cterm"]:
    overlays.append(
        f'<text x="{s_c35[0]+15:.1f}" y="{s_c35[1]+8:.1f}" text-anchor="start" font-family="{FONT_FAMILY}" font-size="22.0" font-style="italic" font-weight="bold" fill="#64748B">{LABELS["cterm"]}</text>'
    )

# H3 label beside the C-terminal helix
s_h3_top = proj(pts[(23, "CA")])
if LABELS["h3"]:
    overlays.append(
        f'<text x="{s_h3_top[0]+28:.1f}" y="{s_h3_top[1]-45:.1f}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="23.5" font-weight="bold" fill="#395B9E">{LABELS["h3"]}</text>'
    )


# Atom & aromatic-core residue tags
def add_outlined_label(label, x, y, anchor, size, fill, outline_width):
    if not label:
        return
    attrs = (
        f'x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="{FONT_FAMILY}" font-size="{size:.1f}" font-weight="bold"'
    )
    # Draw the halo first so it cannot obscure the letters during export.
    overlays.append(
        f'<text {attrs} fill="none" stroke="#FFFFFF" stroke-width="{outline_width:.1f}" '
        f'aria-hidden="true">{label}</text>'
    )
    overlays.append(f'<text {attrs} fill="{fill}">{label}</text>')


if LABELS["leu1_o"]:
    overlays.append(
        f'<text x="{s_o1[0]+15:.1f}" y="{s_o1[1]+22:.1f}" text-anchor="start" font-family="{FONT_FAMILY}" font-size="21.0" font-weight="bold" fill="#9B2C2C">{LABELS["leu1_o"]}</text>'
    )
add_outlined_label(
    LABELS["glu4_n"], s_n4[0] + 2, s_n4[1] - 22, "middle", 21.0, "#2C5282", 3.5
)

s_phe6_top = proj(pts[(6, "CE1")])
s_phe10_lft = proj(pts[(10, "CE1")])
s_phe17_lft = proj(pts[(17, "CE1")])
add_outlined_label(
    LABELS["phe6"],
    s_phe6_top[0] + 12,
    s_phe6_top[1] - 14,
    "middle",
    20.5,
    "#9B2C2C",
    3.8,
)
add_outlined_label(
    LABELS["phe10"],
    s_phe10_lft[0] - 10,
    s_phe10_lft[1] + 8,
    "end",
    20.5,
    "#9B2C2C",
    3.8,
)
add_outlined_label(
    LABELS["phe17"],
    s_phe17_lft[0] + 4,
    s_phe17_lft[1] - 28,
    "end",
    20.5,
    "#9B2C2C",
    3.8,
)


def add_callout(
    target_xy,
    elbow_xy,
    end_xy,
    align,
    accent_hex,
    label_cfg,
    show_bar=True,
    show_dot=True,
    extra_elbow_xy=None,
):
    tx, ty = target_xy
    ex, ey = elbow_xy
    lx, ly = end_xy
    title_svg = label_cfg["title"]
    subtitle_svg = label_cfg.get("subtitle", "")
    if extra_elbow_xy is not None:
        mx, my = extra_elbow_xy
        path_d = f"M {tx:.1f},{ty:.1f} L {mx:.1f},{my:.1f} L {ex:.1f},{ey:.1f} L {lx:.1f},{ly:.1f}"
    else:
        path_d = f"M {tx:.1f},{ty:.1f} L {ex:.1f},{ey:.1f} L {lx:.1f},{ly:.1f}"
    overlays.append(
        f'<path d="{path_d}" fill="none" stroke="#FFFFFF" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    overlays.append(
        f'<path d="{path_d}" fill="none" stroke="{accent_hex}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    if show_dot:
        overlays.append(
            f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.0" fill="{accent_hex}" stroke="#FFFFFF" stroke-width="1.3"/>'
        )
    has_sub = bool(subtitle_svg)
    if show_bar:
        bar_x = lx + (3.0 if align == "start" else -7.2)
        bar_y = (ly - 26.0) if has_sub else (ly - 20.0)
        bar_h = 58.0 if has_sub else 32.0
        overlays.append(
            f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="4.2" height="{bar_h:.1f}" rx="2.1" fill="{accent_hex}"/>'
        )
        text_x = lx + (16.5 if align == "start" else -16.5)
    else:
        text_x = lx + (11.0 if align == "start" else -11.0)
    title_y = (ly - 3.0) if has_sub else (ly + 8.0)
    overlays.append(
        f'<text x="{text_x:.1f}" y="{title_y:.1f}" text-anchor="{align}" font-family="{FONT_FAMILY}" font-size="{TITLE_SIZE}" fill="#1A202C">{title_svg}</text>'
    )
    if has_sub:
        overlays.append(
            f'<text x="{text_x:.1f}" y="{ly + 28.5:.1f}" text-anchor="{align}" font-family="{FONT_FAMILY}" font-size="{SUBTITLE_SIZE}" fill="#4A5568">{subtitle_svg}</text>'
        )


p_phi3_mid = proj(lerp3(pts[(3, "N")], pts[(3, "CA")], 0.5))
p_psi2_mid = proj(lerp3(pts[(2, "CA")], pts[(2, "C")], 0.5))
t_d41 = 0.55
p_d41_mid = (
    ((1.0 - t_d41) ** 2) * p41_a[0]
    + 2.0 * (1.0 - t_d41) * t_d41 * ctrl41[0]
    + (t_d41**2) * p41_b[0],
    ((1.0 - t_d41) ** 2) * p41_a[1]
    + 2.0 * (1.0 - t_d41) * t_d41 * ctrl41[1]
    + (t_d41**2) * p41_b[1],
)
s_c6 = proj(phe_centroids[6])

# 1) Phe6, 10, 17 (d_{core}) — Top-Right (routed cleanly from Phe6 centroid through open gap above Glu4)
add_callout(
    target_xy=(s_c6[0] + 5.0, s_c6[1] - 2.0),
    extra_elbow_xy=(622.0, 286.0),
    elbow_xy=(622.0, 148.0),
    end_xy=(644.0, 148.0),
    align="start",
    accent_hex=COL_CORE,
    label_cfg=LABELS["dcore"],
)

# 2) Asp3 phi_3 — Upper-Middle-Right
add_callout(
    target_xy=(p_phi3_mid[0] + 16.0, p_phi3_mid[1] - 8.0),
    elbow_xy=(646.0, 280.0),
    end_xy=(662.0, 280.0),
    align="start",
    accent_hex=COL_PHI3,
    label_cfg=LABELS["phi3"],
)

# 3) Ser2 psi_2 — Lower-Middle-Right
add_callout(
    target_xy=(p_psi2_mid[0] + 17.0, p_psi2_mid[1] - 2.0),
    elbow_xy=(646.0, 404.0),
    end_xy=(662.0, 404.0),
    align="start",
    accent_hex=COL_PSI2,
    label_cfg=LABELS["psi2"],
)

# 4) Glu4 N ... Leu1 O (d_{4,1}) — Bottom-Right (aligned at y=604 with C-terminal helix callout)
add_callout(
    target_xy=(p_d41_mid[0] - 2.0, p_d41_mid[1] + 2.0),
    elbow_xy=(538.0, 604.0),
    end_xy=(558.0, 604.0),
    align="start",
    accent_hex=COL_D41,
    label_cfg=LABELS["d41"],
)

# 5) C-terminal alpha-helix (n_{H3}, residues 22-32) — Full-height H3 bracket + Bottom-Left callout
s_h3_bot = proj(pts[(30, "CA")])
s_h3_lft = proj(pts[(31, "CA")])
br_x = s_h3_lft[0] - 32.0
br_y1 = s_h3_top[1] - 34.0
br_y2 = s_h3_bot[1] + 42.0
br_ym = 0.5 * (br_y1 + br_y2)
overlays.append(
    f'<path d="M {br_x+13:.1f},{br_y1:.1f} L {br_x:.1f},{br_y1:.1f} L {br_x:.1f},{br_y2:.1f} L {br_x+13:.1f},{br_y2:.1f}" '
    f'fill="none" stroke="{COL_HELIX_OUT}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
)
add_callout(
    target_xy=(br_x, br_ym),
    elbow_xy=(92.0, 604.0),
    end_xy=(110.0, 604.0),
    align="start",
    accent_hex=COL_HELIX_OUT,
    label_cfg=LABELS["nh3"],
)

# --- Write SVG and convert to PDF + PNG ---
svg_lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
    f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    "<defs>",
    *svg_defs,
    "</defs>",
    '<g id="scene3d">',
    *(el for _, el in primitives),
    "</g>",
    '<g id="annotations">',
    *overlays,
    "</g>",
    "</svg>",
]
SVG_OUT.write_text("\n".join(svg_lines), encoding="utf-8")
print(f"Wrote {SVG_OUT}")

rsvg = shutil.which("rsvg-convert") or "/opt/homebrew/bin/rsvg-convert"
if Path(rsvg).exists():
    subprocess.run([rsvg, "-f", "pdf", "-o", str(PDF_OUT), str(SVG_OUT)], check=True)
    subprocess.run(
        [
            rsvg,
            "-f",
            "png",
            "-d",
            "300",
            "-p",
            "300",
            "-w",
            str(W * 3),
            "-o",
            str(PNG_OUT),
            str(SVG_OUT),
        ],
        check=True,
    )
    print(f"Wrote {PDF_OUT}")
    print(f"Wrote {PNG_OUT}")
else:
    print("Warning: rsvg-convert not found; exported SVG only.")
