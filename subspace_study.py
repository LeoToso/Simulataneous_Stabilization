#!/usr/bin/env python3
"""Subspace estimation error d(Phi_hat, Phi) versus the adjoint horizon T, for several numbers of
systems H (Algorithms 3-4).

    python subspace_study.py --system pendulum
    python subspace_study.py --system pendulum --Hs 1,5,10,50 --noise 0.05 --seeds 100

Phi is the true common unstable subspace of the H sampled systems (top-ell eigenvectors of the
average of their exact unstable projectors); Phi_hat is its estimate from m adjoint restarts of
horizon T per system. Two panels:
  left:  exact adjoint evaluations. The error decays geometrically in T (Theorem .3). It is a
         systematic (bias) error, so averaging over more systems does not reduce it.
  right: noisy adjoint evaluations (relative noise --noise per step). The error reaches a noise
         floor; averaging the projectors of more systems lowers it roughly like 1/sqrt(H)
         (variance term of Theorem .5).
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


def study(system, Hs, Ts, seeds, m, noise):
    fam = get_family(system)
    out = np.zeros((len(Hs), seeds, len(Ts)))
    for i, H in enumerate(Hs):
        for s in range(seeds):
            rng = np.random.default_rng(1_000 * (i + 1) + s)
            A, _, _, _ = fam.sample(rng, H, "train")
            Phi, _ = true_shared_representation(A, fam.ell)
            for j, T in enumerate(Ts):
                Phi_hat, _ = shared_representation(A, fam.ell, m, T, rng, noise=noise)
                out[i, s, j] = lqr.subspace_distance(Phi_hat, Phi)
    return np.maximum(out, 1e-16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", default="pendulum", choices=sorted(CONFIGS))
    ap.add_argument("--Hs", default="1,5,10,50")
    ap.add_argument("--Tmax", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.05, help="relative noise of each adjoint step")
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

    exact = study(args.system, Hs, Ts, args.seeds, m, 0.0)
    noisy = study(args.system, Hs, Ts, args.seeds, m, args.noise)
    np.savez(os.path.join(out, "subspace_T_H.npz"), Hs=Hs, Ts=Ts, exact=exact, noisy=noisy,
             noise=args.noise, restarts=m)

    colors = plt.cm.Blues(np.linspace(0.45, 1.0, len(Hs)))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, D, note in ((axes[0], exact, "exact adjoint"),
                        (axes[1], noisy, f"noisy adjoint ($\\sigma={args.noise:g}$)")):
        for i, H in enumerate(Hs):
            med = np.median(D[i], 0)
            ax.semilogy(Ts, med, color=colors[i], label=f"$H={H}$")
            ax.fill_between(Ts, np.percentile(D[i], 25, 0), np.percentile(D[i], 75, 0),
                            color=colors[i], alpha=0.2, lw=0)
        ax.set_xlabel("Adjoint horizon $T$")
        ax.set_ylabel(r"$d(\widehat{\Phi},\Phi)$")
        ax.text(0.97, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=18)
        ax.set_xlim(Ts[0], Ts[-1])
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5 if Ts[-1] > 12 else 2))
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=len(Hs), frameon=False, fontsize=19)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_subspace_T_H.{ext}"), dpi=300)
    plt.close(fig)

    print(f"{args.system}: median d(Phi_hat, Phi) at T = {Ts[-1]}")
    for i, H in enumerate(Hs):
        print(f"  H={H:<4d} exact {np.median(exact[i, :, -1]):.1e}   noisy {np.median(noisy[i, :, -1]):.1e}")
    print(f"figure written to {out}/fig_subspace_T_H.pdf")


if __name__ == "__main__":
    main()
