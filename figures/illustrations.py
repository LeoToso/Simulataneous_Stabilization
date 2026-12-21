#!/usr/bin/env python3
"""Illustrations for the paper (not experiment results).

    python figures/illustrations.py              # writes figures/fig_subspace_geometry.pdf
                                                 #    and figures/fig_systems.pdf (+ .png)

Colors follow the workflow figure: blue for the systems (A, B), cyan for the per-system unstable
representations Phi^(h), plum for the common subspace Phi_hat (and Pi_hat).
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
PLUM = "#92268F"      # Phi_hat, common unstable subspace (xcolor dvipsnames "Plum")
BLACK = "#111111"
GRAY = "#8A8A8A"

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.size": 15,
                     "pdf.fonttype": 42, "ps.fonttype": 42,        # embed TrueType fonts
                     "lines.antialiased": True, "patch.antialiased": True})
OUT = os.path.dirname(os.path.abspath(__file__))


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: geometry of the common unstable subspace
# ---------------------------------------------------------------------------

def _rot(axis, ang):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return sla.expm(ang * K)


GREEN = "#2BA84A"     # second per-system unstable subspace (Phi^(2))


def _toy_systems(beta=0.5, dt=0.04):
    """Two systems in R^3, each with a 2-D unstable plane (an expanding rotation) and one stable
    direction normal to it, discretized finely (A = exp(F dt)) so that trajectories look smooth.
    The planes are tilted by +-beta about the x1 axis, so their Frechet mean (top-2 eigenvectors
    of the averaged projector, as in Algorithm 4) is the plane between them. theta is one
    low-dimensional controller on that common plane for both systems."""
    systems = []
    for sgn in (1, -1):
        R = _rot((1, 0, 0), sgn * beta)
        F = np.zeros((3, 3))
        F[:2, :2] = np.array([[0.25, -1.5], [1.5, 0.25]])   # unstable spiral in the plane
        F[2, 2] = -1.2                                     # stable direction (normal)
        A = R @ sla.expm(F * dt) @ R.T                      # normal: left = right subspaces
        B = R @ np.array([[0.6], [1.0], [0.2]]) * dt
        systems.append((A, B, R[:, :2]))
    Pi = sum(P @ P.T for _, _, P in systems) / len(systems)
    w, V = np.linalg.eigh(Pi)
    Phi = V[:, np.argsort(w)[::-1][:2]]
    Ab = sum(Phi.T @ A @ Phi for A, _, _ in systems) / len(systems)
    Bb = sum(Phi.T @ B for _, B, _ in systems) / len(systems)
    r = 2.0
    P = sla.solve_discrete_are(Ab, Bb, np.eye(2), r * np.eye(1))
    theta = -np.linalg.solve(r + Bb.T @ P @ Bb, Bb.T @ P @ Ab)
    return systems, Phi, theta


def _plane(ax, U, a, b, color, alpha, lw=1.6, zorder=1):
    """Rectangle [-a, a] x [-b, b] of the plane spanned by the orthonormal columns of U."""
    s, t = np.meshgrid(np.linspace(-a, a, 2), np.linspace(-b, b, 2))
    pts = s[..., None] * U[:, 0] + t[..., None] * U[:, 1]
    ax.plot_surface(pts[..., 0], pts[..., 1], pts[..., 2], color=color, alpha=alpha,
                    linewidth=0, shade=False, zorder=zorder)
    c = np.array([[-a, -b], [a, -b], [a, b], [-a, b], [-a, -b]])
    edge = c[:, :1] * U[:, 0] + c[:, 1:] * U[:, 1]
    ax.plot(edge[:, 0], edge[:, 1], edge[:, 2], color=color, lw=lw, zorder=zorder)


class _Arrow3D(patches.FancyArrowPatch):
    """2-D arrow (regular arrowhead) between two 3-D points, projected at draw time."""

    def __init__(self, p, q, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._p3, self._q3 = np.asarray(p, float), np.asarray(q, float)

    def do_3d_projection(self, renderer=None):
        from mpl_toolkits.mplot3d import proj3d
        xs, ys, zs = proj3d.proj_transform(*np.c_[self._p3, self._q3], self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


def _frame(ax, lim):
    for v, length in ((np.array([1, 0, 0]), 1.45), (np.array([0, 1, 0]), 0.95), (np.array([0, 0, 1]), 0.95)):
        e = length * lim * v
        ax.add_artist(_Arrow3D(np.zeros(3), e, arrowstyle="-|>", mutation_scale=22, color=BLACK,
                               lw=2.0, shrinkA=0, shrinkB=0))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.35)
    ax.set_axis_off()
    ax.set_facecolor("none")          # transparent: labels may extend into the next panel


def fig_subspace_geometry():
    systems, Phi, theta = _toy_systems()
    K = theta @ Phi.T
    lim = 1.5
    view = dict(elev=24, azim=-18)
    fig = plt.figure(figsize=(14, 6.6))

    # (left) one unstable subspace Phi^(1), the common subspace Phi_hat, and the subspace distance
    # d(Phi_hat, Phi^(1)) = ||(I - Phi_hat Phi_hat^T) Phi^(1)|| = sin(alpha_max). The planes share
    # the x1 axis (principal angle 0); in the cross-section x1 = const the unit vector phi of
    # Phi^(1) orthogonal to that axis attains the largest principal angle alpha_max.
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.view_init(**view)
    P1 = systems[0][2]
    _plane(ax, P1, 1.3, 1.0, CYAN, 0.18)
    _plane(ax, Phi, 1.3, 1.0, PLUM, 0.28, lw=2.6)
    beta = np.arccos(np.clip(np.linalg.svd(Phi.T @ P1, compute_uv=False).min(), -1, 1))
    c0, L = np.array([1.3, 0.0, 0.0]), 0.78
    phi = np.array([0.0, np.cos(beta), np.sin(beta)])         # unit vector of Phi^(1)
    proj = Phi @ (Phi.T @ phi)                                 # Phi_hat Phi_hat^T phi
    ax.add_artist(_Arrow3D(c0, c0 + L * phi, arrowstyle="-|>", mutation_scale=20, color=CYAN,
                           lw=2.6, shrinkA=0, shrinkB=0, zorder=14))
    ax.add_artist(_Arrow3D(c0, c0 + L * proj, arrowstyle="-|>", mutation_scale=20, color=PLUM,
                           lw=2.6, shrinkA=0, shrinkB=0, zorder=14))
    ax.plot(*np.c_[c0 + L * proj, c0 + L * phi], color=BLACK, lw=2.2, ls="--", zorder=15)
    t = np.linspace(0, beta, 40)
    arc = c0 + 0.36 * np.c_[np.zeros_like(t), np.cos(t), np.sin(t)]
    ax.plot(*arc.T, color=BLACK, lw=1.8, zorder=15)
    m = c0 + 0.40 * np.array([0, np.cos(beta / 2), np.sin(beta / 2)])
    ax.text(*(m + np.array([0.0, -0.32, 0.02])), r"$\alpha_{\max}$", fontsize=18, zorder=16,
            ha="center", va="bottom")
    ax.text(*(c0 + 0.72 * L * phi + np.array([0.0, -0.10, 0.12])), r"$\phi$", color=CYAN,
            fontsize=21, zorder=16, ha="center", va="bottom")
    mid = c0 + L * (phi + proj) / 2
    ax.text(*(mid + np.array([0.0, 0.09, 0.0])), r"$\sin\alpha_{\max}$", fontsize=17, zorder=16,
            ha="left", va="center")
    ax.text2D(0.5, 0.02, r"$d(\widehat{\Phi},\Phi^{(1)})=\|(I-\widehat{\Phi}\widehat{\Phi}^{\top})"
              r"\Phi^{(1)}\|=\sin\alpha_{\max}$", transform=ax.transAxes, ha="center",
              va="bottom", fontsize=19)
    corners = [sa * 1.3 * P1[:, 0] + sb * 1.0 * P1[:, 1] for sa in (-1, 1) for sb in (-1, 1)]
    top = max(corners, key=lambda c: c[2])
    ax.text(*(top + np.array([0.0, 0.0, 0.1])), r"$\Phi^{(1)}$", color=CYAN, fontsize=22)
    e2 = Phi[:, 1] * (1 if Phi[1, 1] > 0 else -1)
    ax.text(*(-1.3 * Phi[:, 0] - 1.0 * e2 + np.array([0.0, -0.08, 0.0])), r"$\widehat{\Phi}$",
            color=PLUM, fontsize=24, ha="right", va="center")
    _frame(ax, lim)

    # (right) one system from one initial state: open loop vs closed loop with K = theta Phi^T
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.view_init(**view)
    A, B, P = systems[0]
    _plane(ax, Phi, 1.3, 1.0, PLUM, 0.10, lw=1.4)
    x0 = 0.75 * P[:, 0] + 0.25 * P[:, 1] + 0.45 * np.cross(P[:, 0], P[:, 1])
    xo, Xo = x0.copy(), [x0.copy()]
    for _ in range(4000):
        xo = A @ xo
        if np.linalg.norm(xo) > 1.35:
            break
        Xo.append(xo.copy())
    Xo = np.array(Xo)
    xc, Xc = x0.copy(), [x0.copy()]
    for _ in range(4000):
        xc = (A + B @ K) @ xc
        Xc.append(xc.copy())
    Xc = np.array(Xc)
    ax.plot(*Xo.T, color=BLUE, lw=2.4, ls="--", label=r"open-loop: $x_{t+1}=A^{(1)}x_t$")
    ax.plot(*Xc.T, color=BLACK, lw=2.6, label=r"closed-loop: $x_{t+1}=(A^{(1)}+B^{(1)}K)\,x_t$")
    ax.scatter(*x0, color=BLACK, s=40, depthshade=False, zorder=10)
    ax.text(*(x0 + np.array([0.0, 0.07, -0.04])), r"$x_0$", fontsize=20, ha="left", va="center")
    ax.scatter(0, 0, 0, color=BLACK, s=25, depthshade=False)
    ax.legend(loc="lower center", fontsize=17, frameon=False, bbox_to_anchor=(0.5, 0.06))
    ax.text2D(0.80, 0.80, r"$K=\theta\,\widehat{\Phi}^{\top}$", transform=ax.transAxes,
              color=BLACK, fontsize=22, ha="center")
    _frame(ax, lim)

    fig.subplots_adjust(wspace=0.0, left=0.0, right=1.0, top=1.0, bottom=0.0)
    _save(fig, "fig_subspace_geometry")


def fig_subspace_distance():
    """Single panel: two subspaces Phi_F and Phi_{>=1} (planes in R^3) and the largest principal
    angle alpha_max between them, with the unit vector of Phi_F orthogonal to their common line,
    its projection onto Phi_{>=1} and the residual, whose length is sin(alpha_max)."""
    systems, Phi, _ = _toy_systems()
    P1 = systems[0][2]
    fig = plt.figure(figsize=(7.5, 6.6))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.view_init(elev=24, azim=-18)
    _plane(ax, P1, 1.3, 1.0, CYAN, 0.18)
    _plane(ax, Phi, 1.3, 1.0, PLUM, 0.28, lw=2.6)
    beta = np.arccos(np.clip(np.linalg.svd(Phi.T @ P1, compute_uv=False).min(), -1, 1))
    c0, L = np.array([1.3, 0.0, 0.0]), 0.78
    phi = np.array([0.0, np.cos(beta), np.sin(beta)])
    proj = Phi @ (Phi.T @ phi)
    for v, col in ((phi, CYAN), (proj, PLUM)):
        ax.add_artist(_Arrow3D(c0, c0 + L * v, arrowstyle="-|>", mutation_scale=20, color=col,
                               lw=2.6, shrinkA=0, shrinkB=0, zorder=14))
    ax.plot(*np.c_[c0 + L * proj, c0 + L * phi], color=BLACK, lw=2.2, ls="--", zorder=15)
    t = np.linspace(0, beta, 40)
    ax.plot(*(c0 + 0.36 * np.c_[np.zeros_like(t), np.cos(t), np.sin(t)]).T, color=BLACK, lw=1.8,
            zorder=15)
    m = c0 + 0.40 * np.array([0, np.cos(beta / 2), np.sin(beta / 2)])
    ax.text(*(m + np.array([0.0, -0.32, 0.02])), r"$\alpha_{\max}$", fontsize=20, zorder=16,
            ha="center", va="bottom")
    corners = [sa * 1.3 * P1[:, 0] + sb * 1.0 * P1[:, 1] for sa in (-1, 1) for sb in (-1, 1)]
    top = max(corners, key=lambda c: c[2])
    ax.text(*(top + np.array([0.0, 0.0, 0.1])), r"$\Phi_F$", color=CYAN, fontsize=24)
    e2 = Phi[:, 1] * (1 if Phi[1, 1] > 0 else -1)
    ax.text(*(-1.3 * Phi[:, 0] - 1.0 * e2 + np.array([0.0, -0.08, 0.0])), r"$\Phi_{\geq 1}$",
            color=PLUM, fontsize=24, ha="right", va="center")
    _frame(ax, 1.5)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    _save(fig, "fig_subspace_distance")


# ---------------------------------------------------------------------------
# Figure 2: schematics of the four systems of the numerical experiments
# ---------------------------------------------------------------------------

def _R2(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _arrow(ax, p, q, color=BLACK, lw=2.0, ms=18, rad=0.0, ls="-"):
    ax.add_patch(patches.FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color,
                                         lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}",
                                         zorder=6))


def _angle(ax, c, r, a0, a1, label, color=BLACK, off=1.35, fs=18, zorder=1):
    """Arc of radius r around c from angle a0 to a1 (degrees, from the +x axis) with a label."""
    lo, hi = min(a0, a1), max(a0, a1)
    ax.add_patch(patches.Arc(c, 2 * r, 2 * r, theta1=lo, theta2=hi, color=color, lw=1.5,
                             zorder=zorder))
    m = np.deg2rad((a0 + a1) / 2)
    ax.text(c[0] + off * r * np.cos(m), c[1] + off * r * np.sin(m), label, color=color,
            fontsize=fs, ha="center", va="center")


def _ground(ax, x0, x1, y=0.0, n=14):
    ax.plot([x0, x1], [y, y], color=BLACK, lw=2)
    for x in np.linspace(x0, x1, n):
        ax.plot([x, x - 0.15], [y, y - 0.15], color=BLACK, lw=1)


PANEL_W, PANEL_H = 5.0, 6.6          # every schematic uses the same scale


PANEL_Y0 = -0.9                      # same for every panel: the ground (y = 0) lines up


def _setup(ax, title):
    ax.set_xlim(-PANEL_W / 2, PANEL_W / 2)
    ax.set_ylim(PANEL_Y0, PANEL_Y0 + PANEL_H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.5, -0.02, title, transform=ax.transAxes, ha="center", va="top", fontsize=19)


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
    ax.text(mid[0] - 0.6, mid[1] - 0.1, r"$L$", color=BLUE, fontsize=20)
    ax.add_patch(patches.Circle((0, 0), 0.09, color=BLACK, zorder=4))
    _angle(ax, (0, 0), 1.1, 90, 90 + 22, r"$\varphi$")
    ax.add_patch(patches.FancyArrowPatch((0.42, 0.12), (-0.05, 0.45), arrowstyle="-|>",
                                         mutation_scale=16, color=BLACK, lw=1.8,
                                         connectionstyle="arc3,rad=0.6"))
    ax.text(0.55, 0.35, r"$u$", fontsize=20)
    _arrow(ax, (1.15, 2.6), (1.15, 1.9), color=GRAY, lw=1.5, ms=14)
    ax.text(1.3, 2.15, r"$g$", color=GRAY, fontsize=18)
    _setup(ax, "Inverted pendulum\n" + r"$(d_{\mathsf{X}}=2,\ d_{\mathsf{U}}=1,\ \ell=1)$")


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
    ax.text(mid[0] - 0.55, mid[1] - 0.1, r"$L$", color=BLUE, fontsize=20)
    ax.add_patch(patches.Circle(base, 0.08, color=BLACK, zorder=4))
    _angle(ax, base, 0.9, 90, 110, r"$\varphi$")
    _arrow(ax, (cx - w / 2 - 1.1, 0.55), (cx - w / 2 - 0.05, 0.55), lw=2.2)
    ax.text(cx - w / 2 - 0.8, 0.7, r"$u$", fontsize=20)
    ax.plot([-1.9, -1.9], [-0.05, -0.45], color=BLACK, lw=1)
    _arrow(ax, (-1.9, -0.32), (cx, -0.32), lw=1.3, ms=12)
    ax.text(-0.9, -0.62, r"$p$", fontsize=19)
    _setup(ax, "Cart-pole\n" + r"$(d_{\mathsf{X}}=4,\ d_{\mathsf{U}}=1,\ \ell=3)$")


def _launch(ax):
    th = np.deg2rad(18)                  # pitch angle from the vertical
    Rb = _R2(th)                         # body frame: +y along the body axis
    g0 = np.array([0.0, 0.6])            # gimbal point
    T = lambda pts: (Rb @ np.asarray(pts, float).T).T + g0
    axis = Rb @ np.array([0, 1.0])
    side = Rb @ np.array([1.0, 0])
    Lb, wb = 3.3, 0.55
    # vertical reference and extended body axis; the pitch angle theta lies between them
    ax.plot([g0[0], g0[0]], [g0[1], g0[1] + 4.85], color=GRAY, ls="--", lw=1.2)
    ax.plot(*np.c_[g0, g0 + 4.85 * axis], color=GRAY, ls="-.", lw=1.2)
    body = T([[-wb / 2, 0], [wb / 2, 0], [wb / 2, Lb], [0, Lb + 0.7], [-wb / 2, Lb]])
    ax.add_patch(patches.Polygon(body, closed=True, fc="#DDE3FF", ec=BLACK, lw=1.8, zorder=2))
    for sgn in (-1, 1):
        fin = T([[sgn * wb / 2, 0.0], [sgn * (wb / 2 + 0.35), -0.15], [sgn * wb / 2, 0.7]])
        ax.add_patch(patches.Polygon(fin, closed=True, fc="#B9C3F5", ec=BLACK, lw=1.4, zorder=2))
    _angle(ax, g0, 4.5, 90, 90 + np.rad2deg(th), r"$\theta$", off=1.065)
    # velocity direction; the angle of attack alpha lies between it and the body axis
    a_deg = 24
    vdir = Rb @ _R2(np.deg2rad(a_deg)) @ np.array([0, 1.0])
    ax.plot(*np.c_[g0, g0 + 3.3 * vdir], color=GRAY, ls=":", lw=1.6)
    _angle(ax, g0, 3.0, 90 + np.rad2deg(th), 90 + np.rad2deg(th) + a_deg, r"$\alpha$", off=1.1,
           zorder=3)
    ax.plot(*np.c_[g0, g0 + 4.85 * axis], color=GRAY, ls="-.", lw=1.0, zorder=3)   # axis on top
    # thrust deflected by the gimbal (input u)
    dl = np.deg2rad(14)
    tdir = Rb @ _R2(-dl) @ np.array([0, 1.0])
    ax.plot(*np.c_[g0, g0 - 1.25 * axis], color=GRAY, ls=":", lw=1.2)
    _arrow(ax, g0 - 1.25 * tdir, g0 - 0.05 * tdir, color=BLACK, lw=2.4)
    ax.text(*(g0 - 1.25 * tdir + np.array([-0.45, 0.05])), r"$u$", fontsize=20)
    _setup(ax, "Launch vehicle\n" + r"$(d_{\mathsf{X}}=3,\ d_{\mathsf{U}}=1,\ \ell=2)$")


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
    for k in (7,):
        c = pts[k]
        ax.add_patch(patches.FancyArrowPatch(c + np.array([0.4, -0.12]), c + np.array([0.36, 0.38]),
                                             arrowstyle="-|>", mutation_scale=15, color=BLACK,
                                             lw=1.7, connectionstyle="arc3,rad=0.8"))
    ax.text(pts[7][0] + 0.62, pts[7][1] + 0.05, r"$u$", fontsize=20)
    m = (pts[18] + pts[19]) / 2
    ax.text(m[0] - 0.8, m[1] + 0.05, r"$\bar m,\,L_s$", color=BLUE, fontsize=18)
    _arrow(ax, (1.0, 4.4), (1.0, 3.7), color=GRAY, lw=1.5, ms=14)
    ax.text(1.15, 3.95, r"$g$", color=GRAY, fontsize=18)
    _setup(ax, "Flexible arm (20 sections)\n" + r"$(d_{\mathsf{X}}=40,\ d_{\mathsf{U}}=1,\ \ell=1)$")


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
    fig_subspace_distance()
    fig_systems()
    print("written to", OUT)
