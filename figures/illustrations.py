#!/usr/bin/env python3
"""Illustrations for the paper (not experiment results).

    python figures/illustrations.py              # writes figures/fig_subspace_geometry.pdf
                                                 #    and figures/fig_systems.pdf (+ .png)

Colors follow the workflow figure: blue for the systems (A, B), cyan for the per-system unstable
representations Phi^(h), magenta for the common subspace Phi_hat (and Pi_hat).
"""
import os

import numpy as np
import scipy.linalg as sla
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402

BLUE = "#2B2BE0"      # systems (A, B)
CYAN = "#12B5CB"      # Phi^(h), per-system unstable subspaces
MAGENTA = "#E8178A"   # Phi_hat, common unstable subspace
BLACK = "#111111"
GRAY = "#8A8A8A"

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 15})
OUT = os.path.dirname(os.path.abspath(__file__))


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: geometry of the common unstable subspace
# ---------------------------------------------------------------------------

def _rot(axis, ang):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return sla.expm(ang * K)


def _toy_systems(dt=0.05):
    """H = 4 systems in R^3, each with a 2-D unstable plane (an expanding rotation) and one stable
    direction, discretized finely (A = exp(F dt)) so that trajectories look smooth. The planes are
    tilted copies of a common plane, so the heterogeneity is visible (exaggerated with respect to
    the experiments). Phi_hat and theta follow Algorithm 4: averaged projectors, top-2
    eigenvectors, and one low-dimensional controller theta for all systems."""
    tilts = [((1, 0.3, 0), 0.34), ((0, 1, 0.2), -0.32), ((1, -1, 0), 0.30), ((-0.4, 1, 0), 0.30)]
    systems = []
    for axis, ang in tilts:
        R = _rot(axis, ang)
        F = np.zeros((3, 3))
        F[:2, :2] = np.array([[0.35, -1.6], [1.6, 0.35]])   # unstable spiral in the plane
        F[2, 2] = -1.5                                     # stable direction
        A = R @ sla.expm(F * dt) @ R.T                      # normal: left = right subspaces
        B = R @ np.array([[0.6], [1.0], [0.2]]) * dt
        systems.append((A, B, R[:, :2]))
    Pi = sum(P @ P.T for _, _, P in systems) / len(systems)
    w, V = np.linalg.eigh(Pi)
    Phi = V[:, np.argsort(w)[::-1][:2]]
    Ab = sum(Phi.T @ A @ Phi for A, _, _ in systems) / len(systems)
    Bb = sum(Phi.T @ B for _, B, _ in systems) / len(systems)
    r = 0.02
    P = sla.solve_discrete_are(Ab, Bb, np.eye(2), r * np.eye(1))
    theta = -np.linalg.solve(r + Bb.T @ P @ Bb, Bb.T @ P @ Ab)
    return systems, Phi, theta


def _disc(ax, U, radius, color, alpha, lw=1.0, ls="-"):
    """Filled disc of the plane spanned by the orthonormal columns of U."""
    r = np.linspace(0, radius, 2)
    t = np.linspace(0, 2 * np.pi, 80)
    Rr, Tt = np.meshgrid(r, t)
    pts = (Rr * np.cos(Tt))[..., None] * U[:, 0] + (Rr * np.sin(Tt))[..., None] * U[:, 1]
    ax.plot_surface(pts[..., 0], pts[..., 1], pts[..., 2], color=color, alpha=alpha,
                    linewidth=0, shade=False)
    rim = radius * (np.cos(t)[:, None] * U[:, 0] + np.sin(t)[:, None] * U[:, 1])
    ax.plot(rim[:, 0], rim[:, 1], rim[:, 2], color=color, lw=lw, ls=ls)


def _frame(ax, lim):
    for v, name in ((np.array([1, 0, 0]), "x_1"), (np.array([0, 1, 0]), "x_2"), (np.array([0, 0, 1]), "x_3")):
        e = 0.95 * lim * v
        ax.quiver(0, 0, 0, *e, color=GRAY, lw=0.8, arrow_length_ratio=0.06)
        ax.text(*(1.04 * e), f"${name}$", color=GRAY, fontsize=13)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_axis_off()


def fig_subspace_geometry():
    systems, Phi, theta = _toy_systems()
    K = theta @ Phi.T
    lim = 1.45
    fig = plt.figure(figsize=(14, 6.6))

    # (left) per-system unstable subspaces, common subspace, encoding z = Phi^T x
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.view_init(elev=27, azim=-60)
    for A, B, P in systems:
        _disc(ax, P, 1.3, CYAN, 0.09, lw=1.3)
    _disc(ax, Phi, 1.3, MAGENTA, 0.20, lw=2.6)
    x = Phi @ np.array([0.55, -0.35]) + 0.95 * np.cross(Phi[:, 0], Phi[:, 1])
    xp = Phi @ (Phi.T @ x)
    ax.scatter(*x, color=BLACK, s=34, depthshade=False)
    ax.text(*(x + np.array([0.06, 0.0, 0.06])), r"$x^{(h)}_t$", fontsize=20)
    ax.plot(*np.c_[x, xp], color=BLACK, ls=":", lw=1.6)
    ax.quiver(0, 0, 0, *xp, color=MAGENTA, lw=2.6, arrow_length_ratio=0.15)
    ax.text(*(xp + np.array([0.15, -0.35, -0.05])), r"$z^{(h)}_t=\hat{\Phi}^{\top}x^{(h)}_t$",
            color=MAGENTA, fontsize=19)
    rim = 1.3 * systems[0][2] @ np.array([np.cos(2.3), np.sin(2.3)])
    ax.text(*(rim + np.array([-0.15, 0.0, 0.1])), r"$\Phi^{(h)}$", color=CYAN, fontsize=22)
    rim = 1.3 * Phi[:, 0] if Phi[0, 0] > 0 else -1.3 * Phi[:, 0]
    ax.text(*(rim + np.array([0.12, 0.0, -0.05])), r"$\hat{\Phi}$", color=MAGENTA, fontsize=24)
    _frame(ax, lim)

    # (right) open loop vs closed loop with the single lifted controller K_c = theta Phi^T
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.view_init(elev=27, azim=-60)
    _disc(ax, Phi, 1.3, MAGENTA, 0.10, lw=1.6)
    x0 = Phi @ np.array([0.5, 0.45]) + 0.8 * np.cross(Phi[:, 0], Phi[:, 1])
    for A, B, P in systems:
        xo, Xo = x0.copy(), [x0.copy()]
        for _ in range(2000):
            xo = A @ xo
            if np.linalg.norm(xo) > 1.5:
                break
            Xo.append(xo.copy())
        Xo = np.array(Xo)
        ax.plot(Xo[:, 0], Xo[:, 1], Xo[:, 2], color=BLUE, lw=1.6, ls="--", alpha=0.85)
        xc, Xc = x0.copy(), [x0.copy()]
        for _ in range(3000):
            xc = (A + B @ K) @ xc
            Xc.append(xc.copy())
        Xc = np.array(Xc)
        ax.plot(Xc[:, 0], Xc[:, 1], Xc[:, 2], color=BLACK, lw=2.0)
    ax.scatter(*x0, color=BLACK, s=36, depthshade=False)
    ax.text(*(x0 + np.array([-0.35, 0.0, 0.05])), r"$x_0$", fontsize=20)
    ax.scatter(0, 0, 0, color=BLACK, s=30, marker="*", depthshade=False)
    ax.plot([], [], color=BLUE, ls="--", lw=1.6,
            label=r"open loop: $x_{t+1}=A^{(h)}x_t$")
    ax.plot([], [], color=BLACK, lw=2.0,
            label=r"closed loop: $x_{t+1}=(A^{(h)}+B^{(h)}K_c)x_t$")
    ax.legend(loc="lower center", fontsize=17, frameon=False, bbox_to_anchor=(0.5, 0.03))
    ax.text2D(0.78, 0.26, r"$K_c=\theta\,\hat{\Phi}^{\top}$", transform=ax.transAxes,
              color=MAGENTA, fontsize=22)
    _frame(ax, lim)

    fig.subplots_adjust(wspace=0.0, left=0.0, right=1.0, top=0.95, bottom=0.02)
    _save(fig, "fig_subspace_geometry")


# ---------------------------------------------------------------------------
# Figure 2: schematics of the four systems of the numerical experiments
# ---------------------------------------------------------------------------

def _R2(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _arrow(ax, p, q, color=BLACK, lw=2.0, ms=18, rad=0.0, ls="-"):
    ax.add_patch(patches.FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color,
                                         lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))


def _angle(ax, c, r, a0, a1, label, color=BLACK, off=1.35, fs=18):
    """Arc of radius r around c from angle a0 to a1 (degrees, from the +x axis) with a label."""
    lo, hi = min(a0, a1), max(a0, a1)
    ax.add_patch(patches.Arc(c, 2 * r, 2 * r, theta1=lo, theta2=hi, color=color, lw=1.5))
    m = np.deg2rad((a0 + a1) / 2)
    ax.text(c[0] + off * r * np.cos(m), c[1] + off * r * np.sin(m), label, color=color,
            fontsize=fs, ha="center", va="center")


def _ground(ax, x0, x1, y=0.0, n=14):
    ax.plot([x0, x1], [y, y], color=BLACK, lw=2)
    for x in np.linspace(x0, x1, n):
        ax.plot([x, x - 0.15], [y, y - 0.15], color=BLACK, lw=1)


PANEL_W, PANEL_H = 5.0, 6.6          # every schematic uses the same scale


def _setup(ax, xc, y0, title, state):
    ax.set_xlim(xc - PANEL_W / 2, xc + PANEL_W / 2)
    ax.set_ylim(y0, y0 + PANEL_H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.5, -0.02, title, transform=ax.transAxes, ha="center", va="top", fontsize=19)
    ax.text(0.03, 0.98, state, transform=ax.transAxes, ha="left", va="top", fontsize=17)


def _pendulum(ax):
    _ground(ax, -1.3, 1.3)
    phi = np.deg2rad(22)
    L = 2.6
    tip = L * np.array([-np.sin(phi), np.cos(phi)])
    ax.plot([0, 0], [0, 3.0], color=GRAY, ls="--", lw=1.2)
    ax.plot([0, tip[0]], [0, tip[1]], color=BLACK, lw=4, solid_capstyle="round")
    ax.add_patch(patches.Circle(tip, 0.28, color=BLUE, zorder=3))
    ax.text(tip[0] - 0.55, tip[1] + 0.2, r"$m$", color=BLUE, fontsize=20)
    mid = tip / 2
    ax.text(mid[0] - 0.55, mid[1] - 0.1, r"$\ell$", color=BLUE, fontsize=20)
    ax.add_patch(patches.Circle((0, 0), 0.09, color=BLACK, zorder=4))
    _angle(ax, (0, 0), 1.1, 90, 90 + 22, r"$\varphi$")
    ax.add_patch(patches.FancyArrowPatch((0.42, 0.12), (-0.05, 0.45), arrowstyle="-|>",
                                         mutation_scale=16, color=BLACK, lw=1.8,
                                         connectionstyle="arc3,rad=0.6"))
    ax.text(0.55, 0.35, r"$u$", fontsize=20)
    _arrow(ax, (1.15, 2.6), (1.15, 1.9), color=GRAY, lw=1.5, ms=14)
    ax.text(1.3, 2.15, r"$g$", color=GRAY, fontsize=18)
    _setup(ax, 0.0, -0.6, "Inverted pendulum\n" + r"$(d_{\mathsf{X}}=2,\ d_{\mathsf{U}}=1,\ \ell=1)$",
           r"$x=(\varphi,\dot\varphi)$")


def _cartpole(ax):
    _ground(ax, -2.2, 2.2)
    cx, w, h = 0.2, 1.5, 0.65
    ax.add_patch(patches.FancyBboxPatch((cx - w / 2, 0.22), w, h, boxstyle="round,pad=0.03",
                                        fc="#DDE3FF", ec=BLACK, lw=1.8))
    for dx in (-0.45, 0.45):
        ax.add_patch(patches.Circle((cx + dx, 0.13), 0.13, fc="white", ec=BLACK, lw=1.6))
    ax.text(cx - 0.25, 0.42, r"$m_c$", color=BLUE, fontsize=20)
    base = np.array([cx, 0.22 + h])
    phi = np.deg2rad(20)
    L = 2.3
    tip = base + L * np.array([-np.sin(phi), np.cos(phi)])
    ax.plot([base[0], base[0]], [base[1], base[1] + 2.4], color=GRAY, ls="--", lw=1.2)
    ax.plot([base[0], tip[0]], [base[1], tip[1]], color=BLACK, lw=4, solid_capstyle="round")
    ax.add_patch(patches.Circle(tip, 0.24, color=BLUE, zorder=3))
    ax.text(tip[0] - 0.65, tip[1] + 0.1, r"$m_p$", color=BLUE, fontsize=20)
    mid = (base + tip) / 2
    ax.text(mid[0] - 0.5, mid[1] - 0.1, r"$\ell$", color=BLUE, fontsize=20)
    ax.add_patch(patches.Circle(base, 0.08, color=BLACK, zorder=4))
    _angle(ax, base, 0.9, 90, 110, r"$\varphi$")
    _arrow(ax, (cx - w / 2 - 1.1, 0.55), (cx - w / 2 - 0.05, 0.55), lw=2.2)
    ax.text(cx - w / 2 - 0.8, 0.7, r"$u$", fontsize=20)
    ax.plot([-1.9, -1.9], [-0.05, -0.45], color=BLACK, lw=1)
    _arrow(ax, (-1.9, -0.32), (cx, -0.32), lw=1.3, ms=12)
    ax.text(-0.9, -0.62, r"$p$", fontsize=19)
    _setup(ax, 0.0, -0.9, "Cart-pole\n" + r"$(d_{\mathsf{X}}=4,\ d_{\mathsf{U}}=1,\ \ell=3)$",
           r"$x=(p,\dot p,\varphi,\dot\varphi)$")


def _launch(ax):
    th = np.deg2rad(18)                  # pitch angle from the vertical
    Rb = _R2(th)                         # body frame: +y along the body axis
    g0 = np.array([0.0, 0.3])            # gimbal point
    T = lambda pts: (Rb @ np.asarray(pts, float).T).T + g0
    Lb, wb = 3.3, 0.55
    body = T([[-wb / 2, 0], [wb / 2, 0], [wb / 2, Lb], [0, Lb + 0.7], [-wb / 2, Lb]])
    ax.add_patch(patches.Polygon(body, closed=True, fc="#DDE3FF", ec=BLACK, lw=1.8))
    for sgn in (-1, 1):
        fin = T([[sgn * wb / 2, 0.0], [sgn * (wb / 2 + 0.35), -0.15], [sgn * wb / 2, 0.7]])
        ax.add_patch(patches.Polygon(fin, closed=True, fc="#B9C3F5", ec=BLACK, lw=1.4))
    # vertical reference and pitch angle theta
    ax.plot([g0[0], g0[0]], [g0[1], g0[1] + 3.9], color=GRAY, ls="--", lw=1.2)
    _angle(ax, g0, 1.9, 90, 90 + np.rad2deg(th), r"$\theta$", off=1.13)
    # thrust deflected by the gimbal angle delta = u
    dl = np.deg2rad(14)
    tdir = Rb @ _R2(-dl) @ np.array([0, 1.0])
    ax.plot(*np.c_[g0, g0 - 1.25 * (Rb @ np.array([0, 1.0]))], color=GRAY, ls=":", lw=1.2)
    _arrow(ax, g0 - 1.25 * tdir, g0 - 0.05 * tdir, color=BLUE, lw=2.4)
    ax.text(*(g0 - 1.25 * tdir + np.array([0.15, -0.1])), r"$T$", color=BLUE, fontsize=19)
    ax.text(*(g0 + np.array([-0.95, -0.85])), r"$u=\delta$", fontsize=18)
    # centre of gravity and centre of pressure
    cg, cp = T([[0, 1.4]])[0], T([[0, 2.5]])[0]
    ax.add_patch(patches.Circle(cg, 0.12, fc="white", ec=BLACK, lw=1.5, zorder=4))
    ax.add_patch(patches.Wedge(cg, 0.12, 0, 90, color=BLACK, zorder=5))
    ax.add_patch(patches.Wedge(cg, 0.12, 180, 270, color=BLACK, zorder=5))
    ax.plot(*cp, marker="P", color=BLACK, ms=9, zorder=5)
    side = Rb @ np.array([1.0, 0])
    for pt, lab, d in ((cg, r"$x_{cg}$", 0.6), (cp, r"$x_{cp}$", 1.25)):
        a, b = g0 + d * side, pt + d * side
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.3))
        ax.plot(*np.c_[pt, b], color=BLUE, lw=0.7, ls=":")
        ax.text(*((a + b) / 2 + 0.12 * side + np.array([0.05, 0.0])), lab, color=BLUE,
                fontsize=17, ha="left", va="center")
    # velocity and angle of attack
    vdir = Rb @ _R2(-np.deg2rad(28)) @ np.array([0, 1.0])
    _arrow(ax, cp, cp + 1.5 * vdir, color=BLUE, lw=2.0)
    ax.text(*(cp + 1.55 * vdir + np.array([0.08, 0.0])), r"$V$", color=BLUE, fontsize=19)
    _angle(ax, cp, 1.05, 90 + np.rad2deg(th) - 28, 90 + np.rad2deg(th), r"$\alpha$", off=0.75, fs=17)
    _arrow(ax, cp, cp - 1.0 * side, color=BLUE, lw=1.6, ms=14)
    ax.text(*(cp - 1.25 * side + np.array([-0.1, 0.1])), r"$N_\alpha$", color=BLUE, fontsize=17)
    ax.text(0.03, 0.89, r"$m,\ I_y$", transform=ax.transAxes, color=BLUE, fontsize=17, va="top")
    _setup(ax, 0.0, -1.2, "Launch vehicle\n" + r"$(d_{\mathsf{X}}=3,\ d_{\mathsf{U}}=1,\ \ell=2)$",
           r"$x=(\theta,\dot\theta,\alpha)$")


def _flexarm(ax):
    _ground(ax, -1.1, 1.1)
    n, L = 20, 0.24
    s = np.arange(n + 1) / n
    phi = 0.55 * np.sin(np.pi * s / 2) ** 1.2      # buckled shape of the lowest bending mode
    pts = [np.zeros(2)]
    for k in range(n):
        a = phi[k + 1] - phi[0] if k else phi[1]
        pts.append(pts[-1] + L * np.array([-np.sin(phi[k + 1]), np.cos(phi[k + 1])]))
    pts = np.array(pts)
    ax.plot([0, 0], [0, n * L + 0.3], color=GRAY, ls="--", lw=1.2)
    for k in range(n):
        ax.plot(*pts[k:k + 2].T, color="#3B4CC0", lw=5, solid_capstyle="butt")
    ax.scatter(pts[:-1, 0], pts[:-1, 1], s=22, color=BLACK, zorder=4)
    # torque u at every joint (a few drawn)
    for k in (0, 7, 13):
        c = pts[k]
        ax.add_patch(patches.FancyArrowPatch(c + np.array([0.4, -0.12]), c + np.array([0.36, 0.38]),
                                             arrowstyle="-|>", mutation_scale=15, color=BLACK,
                                             lw=1.7, connectionstyle="arc3,rad=0.8"))
    ax.text(pts[7][0] + 0.62, pts[7][1] + 0.05, r"$u$", fontsize=20)
    # one joint angle, section length and mass, spring
    k = 14
    ax.plot(*np.c_[pts[k], pts[k] + 0.55 * (pts[k] - pts[k - 1]) / L], color=GRAY, ls=":", lw=1.2)
    a_prev = np.rad2deg(np.arctan2(*(pts[k] - pts[k - 1])[::-1]))
    a_next = np.rad2deg(np.arctan2(*(pts[k + 1] - pts[k])[::-1]))
    _angle(ax, pts[k], 0.42, a_prev, a_next, "", fs=17)
    ax.text(pts[k][0] + 0.25, pts[k][1] + 0.35, r"$q_i$", fontsize=18)
    m = (pts[18] + pts[19]) / 2
    ax.text(m[0] - 0.75, m[1] + 0.05, r"$\bar m,\,\ell_s$", color=BLUE, fontsize=17)
    ax.text(pts[9][0] - 1.05, pts[9][1], r"$\kappa k_i$", color=BLUE, fontsize=17)
    ax.text(pts[4][0] - 1.0, pts[4][1], r"$c_0,c_1$", color=BLUE, fontsize=17)
    _arrow(ax, (1.0, 4.4), (1.0, 3.7), color=GRAY, lw=1.5, ms=14)
    ax.text(1.15, 3.95, r"$g$", color=GRAY, fontsize=18)
    _setup(ax, 0.0, -0.5, "Flexible arm (20 sections)\n" + r"$(d_{\mathsf{X}}=40,\ d_{\mathsf{U}}=1,\ \ell=1)$",
           r"$x=(q,\dot q)\in\mathbb{R}^{40}$")


def fig_systems():
    fig, axes = plt.subplots(1, 4, figsize=(20, 7.0))
    _pendulum(axes[0])
    _cartpole(axes[1])
    _launch(axes[2])
    _flexarm(axes[3])
    fig.subplots_adjust(wspace=0.05, left=0.01, right=0.99, top=0.99, bottom=0.13)
    _save(fig, "fig_systems")


if __name__ == "__main__":
    fig_subspace_geometry()
    fig_systems()
    print("written to", OUT)
