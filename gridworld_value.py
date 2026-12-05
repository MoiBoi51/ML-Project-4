import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
N = 5                                   # grid is N x N
GAMMA = 0.9
A_POS, A_PRIME, A_REWARD = (0, 1), (4, 1), 10.0
B_POS, B_PRIME = (0, 3), (2, 3)
ACTIONS = ["N", "S", "E", "W"]
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
ARROW = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}   # (dx, dy) for plotting
N_ITER = 10                             


def sid(r, c):
    """(row, col) -> state index."""
    return r * N + c


class GridWorld:
    """Deterministic grid world. Builds next_state[s, a] and reward[s, a] tables."""

    def __init__(self, b_reward=5.0):
        self.b_reward = b_reward
        S = N * N
        self.next_state = np.zeros((S, 4), dtype=int)
        self.reward = np.zeros((S, 4))
        for r in range(N):
            for c in range(N):
                s = sid(r, c)
                for a, name in enumerate(ACTIONS):
                    if (r, c) == A_POS:                 # teleport A -> A'
                        nxt, rew = A_PRIME, A_REWARD
                    elif (r, c) == B_POS:               # teleport B -> B'
                        nxt, rew = B_PRIME, b_reward
                    else:
                        dr, dc = MOVES[name]
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < N and 0 <= nc < N:
                            nxt, rew = (nr, nc), 0.0
                        else:                           # bumped into the wall
                            nxt, rew = (r, c), -1.0
                    self.next_state[s, a] = sid(*nxt)
                    self.reward[s, a] = rew


# ----------------------------------------------------------------------------
# Policy evaluation / optimal policy
# ----------------------------------------------------------------------------
def evaluate_policy(env, pi, n_iter=N_ITER, tol=None):
    V = np.zeros(N * N)
    history, deltas = [V.copy()], [np.zeros(N * N)]
    k = 0
    while True:
        Q = env.reward + GAMMA * V[env.next_state]      # Q[s,a] under current V
        V_new = (pi * Q).sum(axis=1)
        history.append(V_new.copy())
        deltas.append(V_new - V)
        V = V_new
        k += 1
        if tol is None and k >= n_iter:
            break
        if tol is not None and np.abs(deltas[-1]).max() < tol:
            break
    return np.array(history), np.array(deltas)


def uniform_random_policy():
    return np.full((N * N, 4), 0.25)


def value_iteration(env, tol=1e-13):
    """Bellman optimality backup to convergence. Returns (v_star, q_star, n_sweeps)."""
    V = np.zeros(N * N)
    sweeps = 0
    while True:
        Q = env.reward + GAMMA * V[env.next_state]
        V_new = Q.max(axis=1)
        sweeps += 1
        if np.abs(V_new - V).max() < tol:
            V = V_new
            break
        V = V_new
    Q = env.reward + GAMMA * V[env.next_state]
    return V, Q, sweeps


def greedy_policy(Q, tie_tol=1e-9):
    """Policy that is greedy w.r.t. Q; exactly tied best actions share probability."""
    best = Q.max(axis=1, keepdims=True)
    mask = (Q >= best - tie_tol).astype(float)
    return mask / mask.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Printing helpers
# ----------------------------------------------------------------------------
def grid_str(v, fmt="{:7.2f}"):
    g = v.reshape(N, N)
    return "\n".join(" ".join(fmt.format(x) for x in row) for row in g)


def log_run(name, history, deltas, out):
    """Print V_k and dV_k for k = 1..10 (what the assignment asks the program to show)."""
    out.append(f"\n########## {name} ##########")
    for k in range(1, len(history)):
        out.append(f"\n--- iteration {k}: value function V_{k} ---")
        out.append(grid_str(history[k]))
        out.append(f"--- iteration {k}: change V_{k} - V_{k-1}  (max |change| = "
                   f"{np.abs(deltas[k]).max():.4f}) ---")
        out.append(grid_str(deltas[k], "{:+7.2f}"))


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def _annotate(ax, grid, norm, cmap, fs, fmt="{:.1f}"):
    """Write numbers in cells, in a colour readable on that background."""
    for r in range(N):
        for c in range(N):
            rgba = cmap(norm(grid[r, c]))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(c, r + 0.12, fmt.format(grid[r, c]), ha="center", va="center", fontsize=fs,
                    color="black" if lum > 0.5 else "white")


def _mark_special(ax, env):
    """Small labels for A, A', B, B' in the cell corners."""
    for lab, (r, c) in {"A": A_POS, "A'": A_PRIME, "B": B_POS, "B'": B_PRIME}.items():
        ax.text(c - 0.46, r - 0.40, lab, ha="left", va="top", fontsize=8,
                fontweight="bold", color="crimson")


def _style(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for r in range(N + 1):
        ax.axhline(r - 0.5, color="white", lw=0.8)
        ax.axvline(r - 0.5, color="white", lw=0.8)


def plot_iterations(env, history, deltas, title, path):
    vcmap, dcmap = plt.get_cmap("viridis"), plt.get_cmap("coolwarm")
    vnorm = matplotlib.colors.Normalize(history[1:].min(), history[1:].max())
    fig, axs = plt.subplots(4, 5, figsize=(17, 15.2), layout="constrained")
    for i in range(N_ITER):
        k = i + 1
        axv, axd = axs[i // 5, i % 5], axs[2 + i // 5, i % 5]
        gv, gd = history[k].reshape(N, N), deltas[k].reshape(N, N)
        axv.imshow(gv, cmap=vcmap, norm=vnorm)
        _annotate(axv, gv, vnorm, vcmap, 11, "{:.2f}")
        axv.set_title(f"$V_{{{k}}}$  (iteration {k})", fontsize=12)
        m = max(np.abs(gd).max(), 1e-12)
        dnorm = matplotlib.colors.Normalize(-m, m)
        axd.imshow(gd, cmap=dcmap, norm=dnorm)
        _annotate(axd, gd, dnorm, dcmap, 11, "{:+.2f}")
        axd.set_title(f"change $V_{{{k}}}-V_{{{k-1}}}$  (max |{m:.2f}|)", fontsize=12)
        for ax in (axv, axd):
            _style(ax); _mark_special(ax, env)
    fig.suptitle(title + "\n(change panels: colour scale is per panel, red = increase, blue = decrease)",
                 fontsize=15)
    fig.colorbar(matplotlib.cm.ScalarMappable(vnorm, vcmap), ax=axs[:2, :], fraction=0.015, pad=0.01,
                 label="value")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_policies(envs_pis, path):
    """Optimal policies (arrows; tied best actions all drawn) over v* heatmaps."""
    fig, axs = plt.subplots(1, len(envs_pis), figsize=(6.2 * len(envs_pis), 7.0), layout="constrained")
    cmap = plt.get_cmap("viridis")
    for ax, (name, env, pi, V) in zip(np.atleast_1d(axs), envs_pis):
        g = V.reshape(N, N)
        norm = matplotlib.colors.Normalize(g.min(), g.max())
        ax.imshow(g, cmap=cmap, norm=norm)
        for r in range(N):
            for c in range(N):
                s = sid(r, c)
                rgba = cmap(norm(g[r, c]))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcol = "black" if lum > 0.5 else "white"
                if (r, c) in (A_POS, B_POS):              # every action teleports: no arrows
                    ax.text(c, r - 0.05, "any action\nteleports", ha="center", va="center",
                            fontsize=8, color=tcol)
                else:
                    for a, nm in enumerate(ACTIONS):
                        if pi[s, a] > 0:
                            dx, dy = ARROW[nm]
                            ax.arrow(c, r - 0.08, 0.28 * dx, 0.28 * dy, head_width=0.11, color=tcol,
                                     length_includes_head=True, lw=1.2)
                ax.text(c, r + 0.38, f"{g[r, c]:.1f}", ha="center", va="center",
                        fontsize=10, color=tcol, fontweight="bold")
        _style(ax); _mark_special(ax, env)
        ax.set_title(name, fontsize=12)
    fig.suptitle("Optimal policies: arrows show every optimal action in a cell; numbers are converged values",
                 fontsize=13)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_comparison(env, v_rand10, v_opt10, v_rand, v_opt, path):
    """Random vs optimal: value functions and their difference (converged and after 10 iterations)."""
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 10.2))
    rows = [("after 10 iterations", v_rand10, v_opt10), ("converged", v_rand, v_opt)]
    for i, (lab, vr, vo) in enumerate(rows):
        diff = vo - vr
        allv = np.concatenate([vr, vo])
        vnorm = matplotlib.colors.Normalize(allv.min(), allv.max())
        dnorm = matplotlib.colors.Normalize(0, diff.max())
        for j, (g, ttl, cm, nm) in enumerate([
                (vr.reshape(N, N), f"uniform random  $v_\\pi$ ({lab})", "viridis", vnorm),
                (vo.reshape(N, N), f"optimal  $v_\\pi$ ({lab})", "viridis", vnorm),
                (diff.reshape(N, N), f"optimal $-$ random ({lab})", "magma_r", dnorm)]):
            ax = axs[i, j]
            cmap = plt.get_cmap(cm)
            ax.imshow(g, cmap=cmap, norm=nm)
            _annotate(ax, g, nm, cmap, 13, "{:.2f}")
            _style(ax); _mark_special(ax, env)
            ax.set_title(ttl, fontsize=12)
    fig.suptitle("Step 7: uniform random policy vs optimal policy (original grid world)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "output"
    os.makedirs(out_dir, exist_ok=True)
    log = []

    # ---- uniform random policy on the original grid ----
    env = GridWorld(b_reward=5.0)
    pi_rand = uniform_random_policy()
    h_r, d_r = evaluate_policy(env, pi_rand, N_ITER)
    log_run("UNIFORM RANDOM policy, original grid (B reward 5)", h_r, d_r, log)
    h_rc, _ = evaluate_policy(env, pi_rand, tol=1e-12)
    v_rand = h_rc[-1]
    log.append("\nConverged v_random:\n" + grid_str(v_rand))
    plot_iterations(env, h_r, d_r, "Uniform random policy (original grid world): value function and change per iteration",
                    os.path.join(out_dir, "fig_random_iterations.png"))

    # ---- optimal policies for original, B7, B6 ----
    results = {}
    for tag, b in [("original", 5.0), ("B7", 7.0), ("B6", 6.0)]:
        e = GridWorld(b_reward=b)
        v_star, q_star, sweeps = value_iteration(e)
        pi = greedy_policy(q_star)
        h, d = evaluate_policy(e, pi, N_ITER)
        hc, _ = evaluate_policy(e, pi, tol=1e-12)
        log.append(f"\n[{tag}] value iteration converged in {sweeps} sweeps. v* =\n" + grid_str(v_star))
        log.append(f"[{tag}] max |v_pi(opt policy, converged) - v*| = {np.abs(hc[-1] - v_star).max():.2e}")
        log_run(f"OPTIMAL policy, {tag} (B reward {b:g})", h, d, log)
        log.append(f"\nConverged v_pi for optimal policy ({tag}):\n" + grid_str(hc[-1]))
        title = {"original": "Optimal policy (original grid world, B reward 5)",
                 "B7": "Optimal policy, grid world variant B7 (B reward 7)",
                 "B6": "Optimal policy, grid world variant B6 (B reward 6)"}[tag]
        plot_iterations(e, h, d, f"{title}: value function and change per iteration",
                        os.path.join(out_dir, f"fig_optimal_{tag}_iterations.png"))
        results[tag] = dict(env=e, pi=pi, v10=h[-1], v=hc[-1], vstar=v_star, hist=h, deltas=d)

    # ---- random vs optimal (original) ----
    plot_comparison(env, h_r[-1], results["original"]["v10"], v_rand, results["original"]["v"],
                    os.path.join(out_dir, "fig_random_vs_optimal.png"))
    plot_policies([(f"original (B=5)", results["original"]["env"], results["original"]["pi"], results["original"]["v"]),
                   (f"B7 (B=7)", results["B7"]["env"], results["B7"]["pi"], results["B7"]["v"]),
                   (f"B6 (B=6)", results["B6"]["env"], results["B6"]["pi"], results["B6"]["v"])],
                  os.path.join(out_dir, "fig_optimal_policies.png"))

    # ---- extra log lines used in the write-up ----
    log.append("\nSummary of max |change| at iteration 10:")
    log.append(f"  random: {np.abs(d_r[10]).max():.4f}")
    for tag in results:
        log.append(f"  optimal {tag}: {np.abs(results[tag]['deltas'][10]).max():.4f}")
    with open(os.path.join(out_dir, "run_log.txt"), "w") as f:
        f.write("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
