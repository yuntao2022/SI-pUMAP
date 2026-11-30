#!/usr/bin/env python3
"""
Render the folded K8A Trp-cage reference structure from trp_cage.pdb
with the five structural observables marked for a single-column PRL figure.

Usage:
    python3 render_observables.py

Dependencies:
    - Python 3 standard library only (no third-party packages needed)
    - rsvg-convert or cairosvg for PDF/PNG export
"""

import math
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDB_PATH = HERE / "trp_cage.pdb"
SVG_OUT = HERE / "observables.svg"
PDF_OUT = HERE / "observables.pdf"
PNG_OUT = HERE / "observables.png"

# ==============================================================================
# EDITABLE TEXT LABELS & TYPOGRAPHY (Sized for PRL single-column width ~3.375 in)
# ==============================================================================
FONT_FAMILY = "Times New Roman, Times, serif"
TITLE_SIZE = 29.5
SUBTITLE_SIZE = 22.0

LABELS = {
    "pro12": {
        "title": '<tspan font-weight="bold">Pro12</tspan><tspan dx="6.5" font-style="italic" font-weight="bold">ψ</tspan><tspan dy="5.5" font-size="20.5" font-weight="bold">12</tspan>',
        "subtitle": 'Turn dihedral (C<tspan font-style="italic">α</tspan><tspan dy="4.2" font-size="16">12</tspan><tspan dy="-4.2">–C</tspan><tspan dy="4.2" font-size="16">12</tspan><tspan dy="-4.2">)</tspan>',
    },
    "gly11": {
        "title": '<tspan font-weight="bold">Gly11</tspan><tspan dx="6.5" font-style="italic" font-weight="bold">ψ</tspan><tspan dy="5.5" font-size="20.5" font-weight="bold">11</tspan>',
        "subtitle": 'Hinge dihedral (C<tspan font-style="italic">α</tspan><tspan dy="4.2" font-size="16">11</tspan><tspan dy="-4.2">–C</tspan><tspan dy="4.2" font-size="16">11</tspan><tspan dy="-4.2">)</tspan>',
    },
    "helix": {
        "title": '<tspan font-weight="bold">N-terminal</tspan><tspan dx="6.5" font-style="italic" font-weight="bold">α</tspan><tspan font-weight="bold">-helix (</tspan><tspan font-style="italic" font-weight="bold">n</tspan><tspan dy="5.5" font-size="20.5">H</tspan><tspan dy="-5.5" font-weight="bold">)</tspan>',
        "subtitle": "Residues 2–8",
    },
    "ala2": {
        "title": '<tspan font-weight="bold">Ala2</tspan><tspan dx="6.5" font-style="italic" font-weight="bold">ϕ</tspan><tspan dy="5.5" font-size="20.5" font-weight="bold">2</tspan>',
        "subtitle": 'N-cap dihedral (N<tspan dy="4.2" font-size="16">2</tspan><tspan dy="-4.2">–C</tspan><tspan font-style="italic">α</tspan><tspan dy="4.2" font-size="16">2</tspan><tspan dy="-4.2">)</tspan>',
    },
    "salt_bridge": {
        "title": '<tspan font-weight="bold">Asp9···Arg16 (</tspan><tspan font-style="italic" font-weight="bold">d</tspan><tspan dy="5.5" font-size="20.5">sb</tspan><tspan dy="-5.5" font-weight="bold">)</tspan>',
        "subtitle": "Salt-bridge distance",
    },
    "nterm": 'N<tspan dx="4.5" font-style="normal" font-weight="normal">(Asp1)</tspan>',
    "cterm": 'C<tspan dx="4.5" font-style="normal" font-weight="normal">(Ser20)</tspan>',
    "asp9": "Asp9",
    "arg16": "Arg16",
    "panel": '<tspan font-weight="bold">a</tspan><tspan dx="20.0">Trp-cage</tspan>',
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


# --- Parse heavy atoms from the single structure or first PDB model ---
pts_raw = {}
with open(PDB_PATH) as f:
    for line in f:
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[16] in (" ", "A"):
            name = line[12:16].strip()
            elem = line[76:78].strip()
            if (
                elem == "H"
                or name.startswith("H")
                or (name[:1].isdigit() and "H" in name)
            ):
                continue
            resi = int(line[22:26])
            coord = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            pts_raw[(resi, name)] = coord

cas_raw = [pts_raw[(i, "CA")] for i in range(1, 21)]
centroid = tuple(sum(p[k] for p in cas_raw) / 20.0 for k in range(3))

h_start = lerp3(pts_raw[(2, "CA")], pts_raw[(3, "CA")], 0.4)
h_end = lerp3(pts_raw[(7, "CA")], pts_raw[(8, "CA")], 0.6)
ex0 = unit(sub(h_end, h_start))
c_top = tuple(sum(pts_raw[(i, "CA")][k] for i in range(3, 8)) / 5.0 for k in range(3))
c_bot = tuple(
    sum(pts_raw[(i, "CA")][k] for i in [15, 16, 17, 18, 19]) / 5.0 for k in range(3)
)
ey_raw = sub(c_top, c_bot)
ey0 = unit(sub(ey_raw, scale(ex0, dot(ey_raw, ex0))))
ez0 = cross(ex0, ey0)


def apply_camera(p, pitch_deg=-18.0, yaw_deg=160.0, roll_deg=-105.0):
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

# Compact single-column aspect ratio so protein + text are large and legible at 3.375 in
W, H = 914, 759
CX, CY = 370.0, 396.0
SCALE = 27.0
FOCAL = 58.0


def proj(p):
    persp = FOCAL / max(20.0, FOCAL - p[2])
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


ca_list = [pts[(i, "CA")] for i in range(1, 21)]
p_pre = add(ca_list[0], sub(ca_list[0], ca_list[1]))
p_post = add(ca_list[-1], sub(ca_list[-1], ca_list[-2]))
ca_ext = [p_pre] + ca_list + [p_post]

b_guides = []
for i in range(1, 21):
    co = unit(sub(pts[(i, "O")], pts[(i, "C")]))
    if b_guides and dot(co, b_guides[-1]) < 0:
        co = scale(co, -1.0)
    b_guides.append(co)

for _ in range(3):
    sm = [b_guides[0]]
    for j in range(1, 19):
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

helix_center = tuple(
    sum(pts[(i, "CA")][m] for i in range(2, 9)) / 7.0 for m in range(3)
)


def build_ribbon_span(res_start, res_end, is_helix_span=False):
    NSUB = 40
    NTHETA = 26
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

    outer_n_sign = 1.0
    if is_helix_span:
        n_dot_sum = 0.0
        for idx in range(N_p):
            if 2.5 <= s_res[idx] <= 7.5:
                n_dot_sum += dot(frames[idx][1], sub(s_pts[idx], helix_center))
        outer_n_sign = 1.0 if n_dot_sum >= 0 else -1.0

    rings = []
    for idx in range(N_p):
        p = s_pts[idx]
        T, N, B = frames[idx]
        rs = s_res[idx]
        hw = (1.0 - smoothstep(7.82, 8.42, rs)) if is_helix_span else 0.0
        r_coil = 0.255
        r_b = r_coil * (1.0 - hw) + 1.16 * hw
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
        for k in range(NTHETA):
            kn = (k + 1) % NTHETA
            q00, q10, q11, q01 = rp0[k], rp1[k], rp1[kn], rp0[kn]
            n_avg = unit(add(add(rn0[k], rn1[k]), add(rn1[kn], rn0[kn])))
            z_c = 0.25 * (q00[2] + q10[2] + q11[2] + q01[2])
            th_mid = 2.0 * math.pi * (k + 0.5) / NTHETA
            is_outer = (math.sin(th_mid) * outer_n_sign) >= 0.0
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

    if is_helix_span:
        p_c = s_pts[0]
        n_cap = scale(frames[0][0], -1.0)
        fill = shade_color(COL_HELIX_OUT, n_cap)
        sp = [proj(q) for q in rings[0][2]]
        pts_str = " ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in sp)
        primitives.append(
            (
                p_c[2],
                f'<polygon points="{pts_str}" fill="{fill}" stroke="#233863" stroke-width="0.6"/>',
            )
        )
    else:
        p_c = s_pts[-1]
        n_cap = frames[-1][0]
        fill = shade_color(COL_COIL, n_cap)
        sp = [proj(q) for q in rings[-1][2]]
        pts_str = " ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in sp)
        primitives.append(
            (
                p_c[2],
                f'<polygon points="{pts_str}" fill="{fill}" stroke="#7B8794" stroke-width="0.5"/>',
            )
        )


build_ribbon_span(2, 10, is_helix_span=True)
build_ribbon_span(13, 20, is_helix_span=False)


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
        "</radialGradient>"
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
            add(scale(u, 0.88), scale(z_hat, 0.47 * (1.0 if flip_dir > 0 else -1.0)))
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
            m[2] - 0.65,
            f'<path d="{back_d}" fill="none" stroke="{col_back}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>',
        )
    )

    front_pts = arc_svg_pts(-90.0, 56.0, 32)
    front_d = "M " + " L ".join(f"{s[0]:.2f},{s[1]:.2f}" for s in front_pts)
    primitives.append(
        (
            m[2] + 0.62,
            f'<path d="{front_d}" fill="none" stroke="#FFFFFF" stroke-width="5.4" stroke-linecap="round" stroke-linejoin="round"/>',
        )
    )
    primitives.append(
        (
            m[2] + 0.65,
            f'<path d="{front_d}" fill="none" stroke="{color_hex}" stroke-width="3.3" stroke-linecap="round" stroke-linejoin="round"/>',
        )
    )

    sp_prev = front_pts[-3]
    sp_tip = front_pts[-1]
    dx, dy = sp_tip[0] - sp_prev[0], sp_tip[1] - sp_prev[1]
    L2d = math.hypot(dx, dy)
    if L2d > 1e-5:
        ux, uy = dx / L2d, dy / L2d
        nx, ny = -uy, ux
        ah_len = 10.2
        ah_wid = 5.4
        tip_x, tip_y = sp_tip[0] + ux * 4.0, sp_tip[1] + uy * 4.0
        b1x, b1y = tip_x - ux * ah_len + nx * ah_wid, tip_y - uy * ah_len + ny * ah_wid
        b2x, b2y = tip_x - ux * ah_len - nx * ah_wid, tip_y - uy * ah_len - ny * ah_wid
        primitives.append(
            (
                m[2] + 0.68,
                f'<polygon points="{tip_x:.2f},{tip_y:.2f} {b1x:.2f},{b1y:.2f} {b2x:.2f},{b2y:.2f}" fill="#FFFFFF" stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round"/>',
            )
        )
        primitives.append(
            (
                m[2] + 0.70,
                f'<polygon points="{tip_x:.2f},{tip_y:.2f} {b1x:.2f},{b1y:.2f} {b2x:.2f},{b2y:.2f}" fill="{color_hex}" stroke="{dark_hex}" stroke-width="0.85" stroke-linejoin="round"/>',
            )
        )


COL_C_NEUT = "#94A0AD"
COL_N_ATOM = "#2B6CB0"
COL_O_ATOM = "#D63A2F"
R_BOND_BB = 0.145
R_BOND_HI = 0.22

# 1. Ala2 phi_2
COL_PHI2 = "#D97706"
COL_PHI2_DARK = "#92400E"
ncap_atoms = [
    ((1, "N"), COL_N_ATOM, 0.32),
    ((1, "CA"), COL_C_NEUT, 0.32),
    ((1, "C"), COL_C_NEUT, 0.32),
    ((2, "N"), COL_N_ATOM, 0.36),
    ((2, "CA"), "#F59E0B", 0.38),
    ((2, "CB"), COL_C_NEUT, 0.30),
    ((2, "C"), COL_C_NEUT, 0.30),
]
for k, col, rad in ncap_atoms:
    add_sphere(pts[k], rad, col)
add_cylinder(
    pts[(1, "N")],
    pts[(1, "CA")],
    R_BOND_BB,
    COL_C_NEUT,
    0.22,
    0.22,
    highlight_rim="#4A5568",
)
add_cylinder(
    pts[(1, "CA")],
    pts[(1, "C")],
    R_BOND_BB,
    COL_C_NEUT,
    0.22,
    0.22,
    highlight_rim="#4A5568",
)
add_cylinder(
    pts[(1, "C")],
    pts[(2, "N")],
    R_BOND_BB,
    COL_C_NEUT,
    0.22,
    0.25,
    highlight_rim="#4A5568",
)
add_cylinder(
    pts[(2, "CA")],
    pts[(2, "CB")],
    0.125,
    COL_C_NEUT,
    0.26,
    0.20,
    highlight_rim="#4A5568",
)
add_cylinder(
    pts[(2, "CA")],
    pts[(2, "C")],
    R_BOND_BB,
    COL_C_NEUT,
    0.26,
    0.20,
    highlight_rim="#4A5568",
)
add_cylinder(
    pts[(2, "N")],
    pts[(2, "CA")],
    R_BOND_HI,
    COL_PHI2,
    0.26,
    0.26,
    highlight_rim=COL_PHI2_DARK,
)
add_torsion_arrow_3d(
    pts[(2, "N")], pts[(2, "CA")], 0.68, COL_PHI2, COL_PHI2_DARK, flip_dir=1
)

# 2 & 3. Gly11 psi_11 and Pro12 psi_12
COL_PSI11 = "#0D9488"
COL_PSI11_DARK = "#115E59"
COL_PSI12 = "#7C3AED"
COL_PSI12_DARK = "#4C1D95"

hinge_atoms = [
    ((10, "CA"), COL_C_NEUT, 0.31),
    ((10, "C"), COL_C_NEUT, 0.31),
    ((11, "N"), COL_N_ATOM, 0.34),
    ((11, "CA"), "#14B8A6", 0.38),
    ((11, "C"), "#14B8A6", 0.37),
    ((12, "N"), COL_N_ATOM, 0.36),
    ((12, "CD"), "#A39BB5", 0.28),
    ((12, "CG"), "#A39BB5", 0.28),
    ((12, "CB"), "#A39BB5", 0.28),
    ((12, "CA"), "#9333EA", 0.38),
    ((12, "C"), "#9333EA", 0.37),
    ((13, "N"), COL_N_ATOM, 0.34),
    ((13, "CA"), COL_C_NEUT, 0.31),
]
for k, col, rad in hinge_atoms:
    add_sphere(pts[k], rad, col)

for k1, k2 in [
    ((10, "CA"), (10, "C")),
    ((10, "C"), (11, "N")),
    ((11, "N"), (11, "CA")),
    ((11, "C"), (12, "N")),
    ((12, "C"), (13, "N")),
    ((13, "N"), (13, "CA")),
]:
    add_cylinder(
        pts[k1], pts[k2], R_BOND_BB, COL_C_NEUT, 0.22, 0.22, highlight_rim="#4A5568"
    )

for k1, k2 in [
    ((12, "N"), (12, "CD")),
    ((12, "CD"), (12, "CG")),
    ((12, "CG"), (12, "CB")),
    ((12, "CB"), (12, "CA")),
    ((12, "N"), (12, "CA")),
]:
    add_cylinder(pts[k1], pts[k2], 0.12, "#9A94AB", 0.20, 0.20, highlight_rim="#5A546B")

add_cylinder(
    pts[(11, "CA")],
    pts[(11, "C")],
    R_BOND_HI,
    COL_PSI11,
    0.26,
    0.26,
    highlight_rim=COL_PSI11_DARK,
)
add_torsion_arrow_3d(
    pts[(11, "CA")], pts[(11, "C")], 0.68, COL_PSI11, COL_PSI11_DARK, flip_dir=1
)

add_cylinder(
    pts[(12, "CA")],
    pts[(12, "C")],
    R_BOND_HI,
    COL_PSI12,
    0.26,
    0.26,
    highlight_rim=COL_PSI12_DARK,
)
add_torsion_arrow_3d(
    pts[(12, "CA")], pts[(12, "C")], 0.68, COL_PSI12, COL_PSI12_DARK, flip_dir=-1
)

# 4. Asp9 ... Arg16 Salt Bridge
COL_SB = "#C53030"
asp9_atoms = [
    ((9, "CA"), COL_C_NEUT, 0.30),
    ((9, "CB"), COL_C_NEUT, 0.29),
    ((9, "CG"), COL_C_NEUT, 0.30),
    ((9, "OD1"), COL_O_ATOM, 0.36),
    ((9, "OD2"), COL_O_ATOM, 0.38),
]
arg16_atoms = [
    ((16, "CA"), COL_C_NEUT, 0.30),
    ((16, "CB"), COL_C_NEUT, 0.29),
    ((16, "CG"), COL_C_NEUT, 0.29),
    ((16, "CD"), COL_C_NEUT, 0.29),
    ((16, "NE"), COL_N_ATOM, 0.35),
    ((16, "CZ"), COL_C_NEUT, 0.30),
    ((16, "NH1"), COL_N_ATOM, 0.38),
    ((16, "NH2"), COL_N_ATOM, 0.36),
]
for k, col, rad in asp9_atoms + arg16_atoms:
    add_sphere(pts[k], rad, col)

asp9_bonds = [
    ((9, "CA"), (9, "CB")),
    ((9, "CB"), (9, "CG")),
    ((9, "CG"), (9, "OD1")),
    ((9, "CG"), (9, "OD2")),
]
arg16_bonds = [
    ((16, "CA"), (16, "CB")),
    ((16, "CB"), (16, "CG")),
    ((16, "CG"), (16, "CD")),
    ((16, "CD"), (16, "NE")),
    ((16, "NE"), (16, "CZ")),
    ((16, "CZ"), (16, "NH1")),
    ((16, "CZ"), (16, "NH2")),
]
for k1, k2 in asp9_bonds + arg16_bonds:
    add_cylinder(
        pts[k1], pts[k2], 0.135, COL_C_NEUT, 0.21, 0.21, highlight_rim="#4A5568"
    )

# The descriptor uses the closest of the six charged atom pairs.
p_asp, p_arg = min(
    ((pts[(9, o)], pts[(16, n)]) for o in ("OD1", "OD2") for n in ("NE", "NH1", "NH2")),
    key=lambda pair: math.dist(*pair),
)
s_asp, s_arg = proj(p_asp), proj(p_arg)
z_sb = max(p_asp[2], p_arg[2]) + 0.35
ux_sb = s_arg[0] - s_asp[0]
uy_sb = s_arg[1] - s_asp[1]
L_sb = math.hypot(ux_sb, uy_sb)
ux_sb, uy_sb = ux_sb / L_sb, uy_sb / L_sb
sx1, sy1 = s_asp[0] + ux_sb * 9.0, s_asp[1] + uy_sb * 9.0
sx2, sy2 = s_arg[0] - ux_sb * 9.0, s_arg[1] - uy_sb * 9.0
primitives.append(
    (
        z_sb - 0.02,
        f'<line x1="{sx1:.2f}" y1="{sy1:.2f}" x2="{sx2:.2f}" y2="{sy2:.2f}" stroke="#FFFFFF" stroke-width="5.4" stroke-linecap="round"/>',
    )
)
primitives.append(
    (
        z_sb,
        f'<line x1="{sx1:.2f}" y1="{sy1:.2f}" x2="{sx2:.2f}" y2="{sy2:.2f}" stroke="{COL_SB}" stroke-width="3.2" stroke-dasharray="6.5,4.8" stroke-linecap="round"/>',
    )
)

primitives.sort(key=lambda item: item[0])

# --- 2D Overlay Annotations ---
overlays = []

if LABELS.get("panel"):
    overlays.append(
        f'<text x="18.0" y="44.0" text-anchor="start" font-family="{FONT_FAMILY}" font-size="45.0" fill="#1A202C">{LABELS["panel"]}</text>'
    )

s_n1 = proj(pts[(1, "N")])
s_c20 = proj(pts[(20, "CA")])
if LABELS["nterm"]:
    overlays.append(
        f'<text x="{s_n1[0]+30:.1f}" y="{s_n1[1]+16:.1f}" font-family="{FONT_FAMILY}" font-size="21.5" font-style="italic" font-weight="bold" fill="#64748B">{LABELS["nterm"]}</text>'
    )
if LABELS["cterm"]:
    overlays.append(
        f'<text x="{s_c20[0]-43:.1f}" y="{s_c20[1]+34:.1f}" font-family="{FONT_FAMILY}" font-size="21.5" font-style="italic" font-weight="bold" fill="#64748B">{LABELS["cterm"]}</text>'
    )

s_asp9_od2 = proj(pts[(9, "OD2")])
s_arg16_left = min(
    (proj(pts[(16, n)]) for n in ("NE", "NH1", "NH2")), key=lambda p: p[0]
)
if LABELS["asp9"]:
    overlays.append(
        f'<text x="{s_asp9_od2[0]-10:.1f}" y="{s_asp9_od2[1]-15:.1f}" text-anchor="end" font-family="{FONT_FAMILY}" font-size="21.5" font-weight="bold" fill="#9B2C2C">{LABELS["asp9"]}</text>'
    )
if LABELS["arg16"]:
    overlays.append(
        f'<text x="{s_arg16_left[0]-15:.1f}" y="{s_arg16_left[1]+7:.1f}" text-anchor="end" font-family="{FONT_FAMILY}" font-size="21.5" font-weight="bold" fill="#2C5282">{LABELS["arg16"]}</text>'
    )


def add_callout(
    target_xy,
    elbow_xy,
    end_xy,
    accent_hex,
    label_cfg,
    show_bar=True,
    show_dot=True,
    left_text_x=None,
):
    tx, ty = target_xy
    ex, ey = elbow_xy
    lx, ly = end_xy
    title_svg = label_cfg["title"]
    subtitle_svg = label_cfg.get("subtitle", "")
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
        bar_x = lx + (3.0 if left_text_x is None else -7.2)
        bar_y = (ly - 25.0) if has_sub else (ly - 20.0)
        bar_h = 56.0 if has_sub else 32.0
        overlays.append(
            f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="4.2" height="{bar_h:.1f}" rx="2.1" fill="{accent_hex}"/>'
        )
    # Start-anchor rich text so exporters keep the subscript spans beside their symbols.
    text_x = (
        left_text_x if left_text_x is not None else lx + (16.5 if show_bar else 11.0)
    )
    title_y = (ly - 3.0) if has_sub else (ly + 8.0)
    overlays.append(
        f'<text x="{text_x:.1f}" y="{title_y:.1f}" text-anchor="start" font-family="{FONT_FAMILY}" font-size="{TITLE_SIZE}" fill="#1A202C">{title_svg}</text>'
    )
    if has_sub:
        overlays.append(
            f'<text x="{text_x:.1f}" y="{ly + 27.5:.1f}" text-anchor="start" font-family="{FONT_FAMILY}" font-size="{SUBTITLE_SIZE}" fill="#4A5568">{subtitle_svg}</text>'
        )


p_phi2_mid = proj(lerp3(pts[(2, "N")], pts[(2, "CA")], 0.5))
p_psi11_mid = proj(lerp3(pts[(11, "CA")], pts[(11, "C")], 0.5))
p_psi12_mid = proj(lerp3(pts[(12, "CA")], pts[(12, "C")], 0.5))
p_h_end = proj(pts[(8, "CA")])
p_h_outer = proj(pts[(4, "CA")])

# 1) Pro12 psi_12 (Top-Left)
add_callout(
    target_xy=(p_psi12_mid[0] - 8, p_psi12_mid[1] - 19),
    elbow_xy=(p_psi12_mid[0] - 16, 120.0),
    end_xy=(263.0, 120.0),
    left_text_x=25.0,
    accent_hex=COL_PSI12,
    label_cfg=LABELS["pro12"],
)

# 2) Gly11 psi_11 (Top-Right)
add_callout(
    target_xy=(p_psi11_mid[0] + 13, p_psi11_mid[1] - 15),
    elbow_xy=(p_psi11_mid[0] + 48, 120.0),
    end_xy=(468.0, 120.0),
    accent_hex=COL_PSI11,
    label_cfg=LABELS["gly11"],
)

# 3) N-terminal alpha-helix n_H (Right side with clean bracket)
br_x = p_h_outer[0] + 28.0
br_y1 = p_h_end[1] - 16.0
br_y2 = 550.0
br_ym = 0.5 * (br_y1 + br_y2)
overlays.append(
    f'<path d="M {br_x-10:.1f},{br_y1:.1f} L {br_x:.1f},{br_y1:.1f} L {br_x:.1f},{br_y2:.1f} L {br_x-10:.1f},{br_y2:.1f}" '
    f'fill="none" stroke="{COL_HELIX_OUT}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'
)
add_callout(
    target_xy=(br_x, br_ym),
    elbow_xy=(br_x + 10.0, br_ym),
    end_xy=(br_x + 16.0, br_ym),
    accent_hex=COL_HELIX_OUT,
    label_cfg=LABELS["helix"],
    show_bar=False,
    show_dot=False,
)

# 4) Ala2 phi_2 (Bottom-Right)
add_callout(
    target_xy=(p_phi2_mid[0] + 16, p_phi2_mid[1] - 5),
    elbow_xy=(p_phi2_mid[0] + 54, 642.0),
    end_xy=(584.0, 642.0),
    accent_hex=COL_PHI2,
    label_cfg=LABELS["ala2"],
)

# 5) Asp9...Arg16 distance d_sb (Bottom-Left, anchored near Arg16)
add_callout(
    target_xy=(sx2 + 0.11 * (sx1 - sx2), sy2 + 0.11 * (sy1 - sy2)),
    elbow_xy=(291.0, 606.0),
    end_xy=(273.0, 606.0),
    left_text_x=24.0,
    accent_hex=COL_SB,
    label_cfg=LABELS["salt_bridge"],
)

svg_lines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
    f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
    "<defs>",
    *svg_defs,
    "</defs>",
    '<g id="structure3d">',
    *[p[1] for p in primitives],
    "</g>",
    '<g id="annotations">',
    *overlays,
    "</g>",
    "</svg>",
]

SVG_OUT.write_text("\n".join(svg_lines), encoding="utf-8")

rsvg = shutil.which("rsvg-convert")
if not rsvg and Path("/opt/homebrew/bin/rsvg-convert").is_file():
    rsvg = "/opt/homebrew/bin/rsvg-convert"
cairosvg = shutil.which("cairosvg")
if rsvg:
    subprocess.run([rsvg, "-f", "pdf", str(SVG_OUT), "-o", str(PDF_OUT)], check=True)
    subprocess.run(
        [rsvg, "-f", "png", "-d", "300", "-p", "300", str(SVG_OUT), "-o", str(PNG_OUT)],
        check=True,
    )
elif cairosvg:
    subprocess.run(
        [cairosvg, str(SVG_OUT), "-f", "pdf", "-o", str(PDF_OUT)], check=True
    )
    subprocess.run(
        [cairosvg, str(SVG_OUT), "-f", "png", "--scale", "3", "-o", str(PNG_OUT)],
        check=True,
    )
else:
    raise SystemExit(
        f"Generated {SVG_OUT}. Install rsvg-convert or cairosvg to export PDF and PNG."
    )
print(f"Generated:\n  {SVG_OUT}\n  {PDF_OUT}\n  {PNG_OUT}")
