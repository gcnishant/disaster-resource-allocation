"""visualize_deployment.py

Mid-project visuals showing the continuous Far Western Nepal shapefiles were converted
into the discrete 5x5 NepalDisasterEnv.

  Visual 1: AOI polygon + 5x5 grid overlay (the 25 discrete actions)
  Visual 2: True hidden state vs agent observation (severe zones -> -1.0 silence)
  Visual 3: Heatmap of greedy_heuristic_agent deployments (runs the real agent)

Run from the repo root (same folder as main.py), with the venv active:
    python visualize_deployment.py --data LandslideInventory_FarWesternNepal --out output

Zone numbers on the plots are the env's action indices (0-24). They follow
np.histogram2d(...).flatten(): zone = x_bin * 5 + y_bin, so zone 0 is the south-west corner.
"""
import argparse
import os
import struct

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from pomdp_env import NepalDisasterEnv

try:
    from train_agent import greedy_heuristic_agent
    AGENT_SOURCE = "train_agent.greedy_heuristic_agent"
except Exception as exc:  # e.g. stable-baselines3 not installed
    print(f"[note] could not import train_agent ({exc}); using an identical copy of the greedy logic.")
    AGENT_SOURCE = "local copy of greedy logic"

    def greedy_heuristic_agent(env, episodes=50):
        rewards = []
        for _ in range(episodes):
            obs, _ = env.reset()
            total, done = 0.0, False
            while not done:
                obs, r, term, trunc, _ = env.step(np.argmax(obs))
                total += r
                done = term or trunc
            rewards.append(total)
        return np.mean(rewards), np.std(rewards)

GRID = 5
N = GRID * GRID
PREFIX = "LandslideInventory_FarWesternNepal"


# ---------------------------------------------------------------- shapefiles
def read_polygon_rings(shp_path):
    data = open(shp_path, "rb").read()
    pos, rings = 100, []
    while pos < len(data):
        _, clen = struct.unpack(">ii", data[pos:pos + 8])
        rec = data[pos + 8:pos + 8 + clen * 2]
        pos += 8 + clen * 2
        if struct.unpack("<i", rec[:4])[0] == 0:
            continue
        nparts, npts = struct.unpack("<2i", rec[36:44])
        parts = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts])) + [npts]
        off = 44 + 4 * nparts
        pts = np.frombuffer(rec[off:off + 16 * npts], dtype="<f8").reshape(-1, 2)
        rings += [pts[parts[i]:parts[i + 1]] for i in range(nparts)]
    return rings


def read_points(shp_path):
    data = open(shp_path, "rb").read()
    pos, pts = 100, []
    while pos < len(data):
        _, clen = struct.unpack(">ii", data[pos:pos + 8])
        rec = data[pos + 8:pos + 8 + clen * 2]
        pos += 8 + clen * 2
        if struct.unpack("<i", rec[:4])[0] in (1, 11, 21):  # Point, PointZ, PointM
            pts.append(struct.unpack("<2d", rec[4:20]))
    return np.array(pts)


def load_geometry(data_dir):
    rings = read_polygon_rings(os.path.join(data_dir, f"{PREFIX}_AOI.shp"))
    points = read_points(os.path.join(data_dir, f"{PREFIX}_Points_Dated1992_2018.shp"))
    allpts = np.vstack(rings)
    (xmin, ymin), (xmax, ymax) = allpts.min(axis=0), allpts.max(axis=0)
    xe, ye = np.linspace(xmin, xmax, GRID + 1), np.linspace(ymin, ymax, GRID + 1)
    counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[xe, ye])
    hazards = (counts.flatten() / counts.max()) * 0.24 + 0.01  # same formula as train_agent
    return rings, xe, ye, hazards


# ------------------------------------------------------------- zone helpers
def zone_image(vec):
    """Zone vector -> 5x5 image, rows north->south, columns west->east."""
    return np.asarray(vec, dtype=float).reshape(GRID, GRID).T[::-1]


def zone_center(i, xe, ye):
    xb, yb = divmod(i, GRID)
    return (xe[xb] + xe[xb + 1]) / 2, (ye[yb] + ye[yb + 1]) / 2


def zone_box(i, xe, ye):
    xb, yb = divmod(i, GRID)
    return xe[xb], xe[xb + 1], ye[yb], ye[yb + 1]


# -------------------------------------------------------------------- plots
def draw_aoi(ax, rings):
    verts, codes = [], []
    for ring in rings:
        verts.extend(ring.tolist())
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(ring) - 2) + [Path.CLOSEPOLY])
    ax.add_patch(PathPatch(Path(verts, codes), facecolor="none", edgecolor="#1f3a52", lw=1.2, zorder=3))


def draw_grid(ax, xe, ye, color="k", lw=1.0):
    for x in xe:
        ax.plot([x, x], [ye[0], ye[-1]], color=color, lw=lw, zorder=4)
    for y in ye:
        ax.plot([xe[0], xe[-1]], [y, y], color=color, lw=lw, zorder=4)


def style(ax, xe, ye, title):
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Easting (m, UTM 44N)")
    ax.set_ylabel("Northing (m, UTM 44N)")


def show_zones(ax, values, cmap, vmin, vmax, xe, ye, label_fn, grid_color="white"):
    im = ax.imshow(zone_image(values), cmap=cmap, vmin=vmin, vmax=vmax, origin="upper",
                   extent=[xe[0], xe[-1], ye[0], ye[-1]], zorder=1)
    draw_grid(ax, xe, ye, color=grid_color)
    for i in range(N):
        x, y = zone_center(i, xe, ye)
        text, color = label_fn(i)
        ax.text(x, y, text, ha="center", va="center", fontsize=9, color=color, zorder=5)
    return im


def visual1(rings, xe, ye, out):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(plt.Rectangle((xe[0], ye[0]), xe[-1] - xe[0], ye[-1] - ye[0], fc="#e8eef3", ec="none", zorder=0))
    draw_aoi(ax, rings)
    draw_grid(ax, xe, ye, color="#c0392b", lw=1.2)
    for i in range(N):
        x, y = zone_center(i, xe, ye)
        ax.text(x, y, str(i), ha="center", va="center", fontsize=12, color="#c0392b", weight="bold", zorder=5)
    style(ax, xe, ye, "Visual 1: AOI polygon with 5x5 grid (Discrete(25) action space)")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def find_silence_snapshot(env, seed):
    """Step the env (greedy actions) until a step where severe zones exist and are silenced."""
    np.random.seed(seed)
    best, best_key = None, (-1, -1)
    for _ in range(40):
        obs, _ = env.reset()
        for _ in range(env.max_steps):
            obs, _, _, trunc, info = env.step(int(np.argmax(obs)))
            truth = info["true_state"].copy()
            severe = truth > 0.7
            silent = severe & (obs == -1.0)
            key = (int(silent.sum() == severe.sum() and severe.any()), int(silent.sum()))
            if key > best_key:
                best, best_key = (truth, obs.copy(), severe, silent), key
            if key[0] == 1 and key[1] >= 3:
                return best
            if trunc:
                break
    return best


def visual2(rings, xe, ye, snap, out):
    truth, obs, severe, silent = snap
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax in (a1, a2):
        ax.add_patch(plt.Rectangle((xe[0], ye[0]), xe[-1] - xe[0], ye[-1] - ye[0], fc="#e8eef3", ec="none", zorder=0))
        draw_aoi(ax, rings)
    blues = plt.get_cmap("Blues")(np.linspace(0.1, 0.7, 255))
    # Left: true hidden state, severe (>0.7) zones in red
    cmap_l = ListedColormap(np.vstack([blues, [[0.84, 0.15, 0.16, 1]]]))
    show_zones(a1, np.where(severe, 2.0, truth), cmap_l, 0, 2.0, xe, ye,
               lambda i: (f"{i}\nSEVERE {truth[i]:.2f}", "white") if severe[i] else (f"{i}\n{truth[i]:.2f}", "black"))
    style(a1, xe, ye, "True hidden state (severe disasters in red)")
    # Right: agent observation, silenced zones blacked out at -1.0
    cmap_r = ListedColormap(np.vstack([[[0, 0, 0, 1]], blues]))
    show_zones(a2, np.where(obs < 0, -0.05, obs), cmap_r, -0.05, 1.0, xe, ye,
               lambda i: (f"{i}\n-1.0 SILENCE", "white") if obs[i] == -1.0 else (f"{i}\n{obs[i]:.2f}", "black"))
    style(a2, xe, ye, "Agent observation (communication silence = -1.0)")
    fig.suptitle("Visual 2: Communication silence hides the worst-hit zones", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return int(severe.sum()), int(silent.sum())


class RecordingEnv(gym.Wrapper):
    """Logs every action the agent takes, so the real greedy agent can run untouched."""

    def __init__(self, env):
        super().__init__(env)
        self.deploy = np.zeros(N)
        self.silent_seen = np.zeros(N)
        self.steps = 0
        self.deploy_to_silent = 0
        self._obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs = obs
        return obs, info

    def step(self, action):
        action = int(action)
        self.deploy[action] += 1
        self.silent_seen += (self._obs == -1.0)
        self.steps += 1
        if self._obs[action] == -1.0:
            self.deploy_to_silent += 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._obs = obs
        return obs, reward, terminated, truncated, info


def visual3(rings, xe, ye, rec, mean, std, episodes, out):
    silent_pct = rec.silent_seen / max(rec.steps, 1) * 100
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.add_patch(plt.Rectangle((xe[0], ye[0]), xe[-1] - xe[0], ye[-1] - ye[0], fc="#e8eef3", ec="none", zorder=0))
    draw_aoi(ax, rings)
    vmax = max(rec.deploy.max(), 1)
    im = show_zones(ax, rec.deploy, "YlOrRd", 0, vmax, xe, ye,
                    lambda i: (f"{i}\n{int(rec.deploy[i])} deploys\n{silent_pct[i]:.0f}% silent",
                               "white" if rec.deploy[i] > vmax / 2 else "black"))
    for i in range(N):  # outline zones that were silent in at least 5% of steps
        if silent_pct[i] >= 5:
            x0, x1, y0, y1 = zone_box(i, xe, ye)
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black", lw=3, zorder=6))
    fig.colorbar(im, ax=ax, label="Deployments", fraction=0.046)
    style(ax, xe, ye, "Visual 3: Greedy baseline deployments (black outline = silent in >=5% of steps)")
    ax.text(0.5, -0.13,
            f"{AGENT_SOURCE}, {episodes} episodes: mean reward {mean:.1f} +/- {std:.1f}\n"
            f"Deployments to a zone showing -1.0: {rec.deploy_to_silent} of {rec.steps} steps "
            f"(zone-readings of -1.0: {int(rec.silent_seen.sum())})",
            transform=ax.transAxes, ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=PREFIX, help="folder holding the unzipped shapefiles")
    p.add_argument("--out", default="output", help="folder for the PNGs")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rings, xe, ye, hazards = load_geometry(args.data)
    env = NepalDisasterEnv(grid_size=GRID, base_hazard=hazards)

    visual1(rings, xe, ye, os.path.join(args.out, "visual1_grid_overlay.png"))

    snap = find_silence_snapshot(env, args.seed)
    n_severe, n_silent = visual2(rings, xe, ye, snap, os.path.join(args.out, "visual2_silence_mechanic.png"))
    print(f"Visual 2: {n_silent} of {n_severe} severe zones silenced in the snapshot")

    np.random.seed(args.seed)
    rec = RecordingEnv(NepalDisasterEnv(grid_size=GRID, base_hazard=hazards))
    mean, std = greedy_heuristic_agent(rec, episodes=args.episodes)
    visual3(rings, xe, ye, rec, mean, std, args.episodes, os.path.join(args.out, "visual3_greedy_baseline_flaw.png"))
    print(f"Visual 3: greedy deployed to a silent zone {rec.deploy_to_silent} of {rec.steps} steps")
    print(f"Saved 3 figures to {args.out}/")


if __name__ == "__main__":
    main()
