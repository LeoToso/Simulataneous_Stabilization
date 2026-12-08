#!/usr/bin/env python3
"""Subspace estimation error versus the trajectory (adjoint) horizon T for several numbers of systems H
(Algorithms 3-4, exact adjoint evaluations).

    python subspace_study.py --system pendulum
    python subspace_study.py --system pendulum --Hs 1,5,10,50 --seeds 100 --Tmax 20

For each seed, max(Hs) systems are drawn and the first H are used, so system 1 is the same for
every H. The estimate Phi_hat (m adjoint restarts of horizon T per system, averaged projectors,
top-ell eigenvectors) is compared with system 1's own left unstable subspace Phi^(1):
d(Phi_hat, Phi^(1)) (left), and with the true common subspace Phi of the H systems,
d(Phi_hat, Phi) (right). With H = 1 both coincide and decay geometrically in T (Theorem .3);
with H > 1 the left one levels off at d(Phi, Phi^(1)) (heterogeneity), while the right one
still decays geometrically.
Writes results/<system>/fig_subspace_T_H.pdf/.png and subspace_T_H.npz.
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from simstab import lqr  # noqa: E402
from simstab.algorithms import shared_representation, true_shared_representation  # noqa: E402
from simstab.configs import CONFIGS  # noqa: E402
from simstab.systems import get_family  # noqa: E402

plt.rcParams.update({"font.size": 19, "axes.grid": True, "grid.alpha": 0.4, "lines.linewidth": 4,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "savefig.bbox": "tight"})


def study(system, Hs, Ts, seeds, m):
    """Returns d(Phi_hat, Phi^(1)), d(Phi_hat, Phi) (Phi: true common subspace of the H systems)
    and d(Phi, Phi^(1)), for each H, seed and T."""
    fam = get_family(system)
    d1 = np.zeros((len(Hs), seeds, len(Ts)))
    dc = np.zeros((len(Hs), seeds, len(Ts)))
    floor = np.zeros((len(Hs), seeds))
    for s in range(seeds):
        rng = np.random.default_rng(1_000 + s)
        A_all, _, _, _ = fam.sample(rng, max(Hs), "train")
        Phi1 = lqr.left_unstable_basis(A_all[0])
        for i, H in enumerate(Hs):
            A = A_all[:H]
            Phi = true_shared_representation(A, fam.ell)[0]
            floor[i, s] = lqr.subspace_distance(Phi, Phi1)
            for j, T in enumerate(Ts):
                Phi_hat, _ = shared_representation(A, fam.ell, m, T, rng)
                d1[i, s, j] = lqr.subspace_distance(Phi_hat, Phi1)
                dc[i, s, j] = lqr.subspace_distance(Phi_hat, Phi)
    return np.maximum(d1, 1e-16), np.maximum(dc, 1e-16), floor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="pendulum", choices=sorted(CONFIGS))
    ap.add_argument("--Hs", default="1,50")
    ap.add_argument("--Tmax", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--restarts", type=int, default=None, help="m (default: config, ell + 2)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = CONFIGS[args.system]
    Hs = [int(h) for h in args.Hs.split(",")]
    Ts = list(range(1, args.Tmax + 1))
    m = args.restarts or cfg["adj_restarts"]
    out = args.out or os.path.join("results", args.system)
    os.makedirs(out, exist_ok=True)

    D1, Dc, floor = study(args.system, Hs, Ts, args.seeds, m)
    np.savez(os.path.join(out, "subspace_T_H.npz"), Hs=Hs, Ts=Ts, dist_phi1=D1, dist_common=Dc,
             floor=floor, restarts=m)

    colors = plt.cm.Blues(np.linspace(0.45, 1.0, len(Hs)))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, D, ylab in ((axes[0], D1, r"$d(\widehat{\Phi},\Phi^{(1)})$"),
                        (axes[1], Dc, r"$d(\widehat{\Phi},\Phi)$")):
        for i, H in enumerate(Hs):
            ax.semilogy(Ts, np.median(D[i], 0), color=colors[i], label=f"$H={H}$")
            ax.fill_between(Ts, np.percentile(D[i], 25, 0), np.percentile(D[i], 75, 0),
                            color=colors[i], alpha=0.2, lw=0)
        ax.set_xlabel("Trajectory horizon $T$")
        ax.set_ylabel(ylab)
        ax.set_xlim(Ts[0], Ts[-1])
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5 if Ts[-1] > 12 else 2))
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=len(Hs), frameon=False, fontsize=19)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_subspace_T_H.{ext}"), dpi=300)
    plt.close(fig)

    print(f"{args.system}: medians at T = {Ts[-1]}")
    for i, H in enumerate(Hs):
        print(f"  H={H:<4d} d(Phi_hat,Phi^(1)) {np.median(D1[i, :, -1]):.1e}   "
              f"d(Phi_hat,Phi) {np.median(Dc[i, :, -1]):.1e}   d(Phi,Phi^(1)) {np.median(floor[i]):.1e}")
    print(f"figure written to {out}/fig_subspace_T_H.pdf")


if __name__ == "__main__":
    main()
