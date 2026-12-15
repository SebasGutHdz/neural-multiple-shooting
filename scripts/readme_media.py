"""Render the README animations from trained runs as animated SVGs.

Each preset restores a trained run, rolls out particles on the CPU, and writes
two files to OUT_DIR:

* NAME.svg         looping animation (SMIL), transparent, light and dark themes
* NAME_static.svg  still image for prefers-reduced-motion (trajectories + endpoints)

Usage:
    python scripts/readme_media.py OUTPUTS_ROOT [--out .github/assets] [--only NAME ...]

OUTPUTS_ROOT is the directory that holds the training runs named in PRESETS.
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
from jax import random  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from NMS.problems import build_steering  # noqa: E402

BLUE, ORANGE, GRAY = "#0A84FF", "#FF9F0A", "#8E8E93"
# One color per Coulomb body, in the order of the paper figure (tab10): blue, orange, green,
# red, purple, brown.
BODY_COLORS = ("#0A84FF", "#FF9F0A", "#30D158", "#FF453A", "#BF5AF2", "#AC8E68")

# Loop timeline in seconds: fade in, hold at the source, transport, hold, fade out.
FADE_IN, START_HOLD, MOVE, END_HOLD, FADE_OUT = 0.35, 0.45, 4.0, 1.25, 0.45
LOOP = FADE_IN + START_HOLD + MOVE + END_HOLD + FADE_OUT
MOVE_BEGIN = FADE_IN + START_HOLD

PRESETS = {
    "two_unicycle": dict(
        run="two_unicycle_mw_study/runs/full_mean_field_mw200_s0_ep1000_tw500_int250",
        n=160, kind="pair", xlim=(-0.8, 7.8), ylim=(-1.4, 3.4), width=960, frames=41,
        title="Two populations of unicycle robots take turns through the gap "
        "between two obstacles and stretch along their direction of travel",
    ),
    "unicycle": dict(
        run="nms_unicycle_rerun/orig_protocol/conf2_orig_s0",
        n=200, kind="unicycle", xlim=(-0.04, 1.08), ylim=(-0.1, 1.1), width=480, frames=41,
        title="Unicycles steered from one cluster to two targets with different headings",
    ),
    "coulomb": dict(
        run="control_benchmark_seeds/coulomb/seed0",
        # same aspect ratio as the unicycle tile, so the two gallery tiles line up
        n=60, kind="charges", xlim=(-2.7, 2.7), ylim=(-2.893, 2.893), width=480, frames=41,
        title="Six charged bodies move from a large hexagon to a smaller, rotated one",
    ),
    "vneck": dict(
        run="vneck_jump_study/baseline_mw200_s0",
        n=260, kind="points", xlim=(-13.5, 13.5), ylim=(-3.4, 3.4), width=960, frames=41,
        title="A crowd squeezes through the gap between two walls",
    ),
}


# ----------------------------------------------------------------------------- rollout


def rollout(run, preset, seed=123):
    config = OmegaConf.load(run / "resolved_config.yaml")
    for key in ("architecture", "train_body_during_main"):  # keys from older runs
        config.problem.model.pop(key, None)
    steering = build_steering(config)
    steering.load_checkpoint(run / "checkpoints" / "final")
    result = steering.evaluate(n_samples=preset["n"], key=random.PRNGKey(seed))
    traj = result["trajectory"]
    segment_times = np.asarray(traj.segment_times)
    data = dict(
        times=np.asarray(traj.times),
        # shooting times: the first time of every interval
        interfaces=segment_times[:, 0] if segment_times.ndim == 2 else segment_times,
        positions=np.asarray(traj.positions),
        targets=np.asarray(result["target_samples"]),
        linear=OmegaConf.to_container(config.problem.potential.get("linear") or [], resolve=True),
    )
    return data


# ----------------------------------------------------------------------------- geometry


class Frame:
    """Maps data coordinates to SVG pixels (y up -> y down)."""

    def __init__(self, xlim, ylim, width, pad=18, bar=26):
        self.xlim, self.ylim, self.pad = xlim, ylim, pad
        self.scale = (width - 2 * pad) / (xlim[1] - xlim[0])
        self.width = width
        self.plot_height = (ylim[1] - ylim[0]) * self.scale
        self.height = round(self.plot_height + 2 * pad + bar)

    def x(self, value):
        return self.pad + (np.asarray(value) - self.xlim[0]) * self.scale

    def y(self, value):
        return self.pad + (self.ylim[1] - np.asarray(value)) * self.scale


def _num(value):
    return str(int(round(float(value))))


def _points(xs, ys):
    return ";".join(f"{_num(a)},{_num(b)}" for a, b in zip(xs, ys, strict=True))


def charges(data):
    for term in data["linear"]:
        if term["name"] == "coulomb":
            return [float(q) for q in term["kwargs"]["charges"]]
    raise ValueError("the charges preset needs a coulomb potential")


def populations(positions, kind, data):
    """(x, y, heading or None, color, size) per population, positions (T, N, d)."""
    if kind == "pair":
        return [
            (positions[..., 1], positions[..., 2], positions[..., 0], BLUE, 1.0),
            (positions[..., 4], positions[..., 5], positions[..., 3], ORANGE, 1.0),
        ]
    if kind == "unicycle":
        return [(positions[..., 1], positions[..., 2], positions[..., 0], BLUE, 1.0)]
    if kind == "charges":  # one population per body; dot area grows with |charge|
        return [
            (positions[..., 2 * k], positions[..., 2 * k + 1], None, BODY_COLORS[k],
             float(np.sqrt(abs(q))))
            for k, q in enumerate(charges(data))
        ]
    return [(positions[..., 0], positions[..., 1], None, BLUE, 1.0)]


def target_points(targets, kind):
    if kind == "pair":
        return [(targets[:, 1], targets[:, 2]), (targets[:, 4], targets[:, 5])]
    if kind == "unicycle":
        return [(targets[:, 1], targets[:, 2])]
    if kind == "charges":
        return [(targets[:, 2 * k], targets[:, 2 * k + 1]) for k in range(targets.shape[1] // 2)]
    return [(targets[:, 0], targets[:, 1])]


# ----------------------------------------------------------------------------- SVG parts


def obstacles_svg(preset, data, frame):
    parts = []
    for term in data["linear"]:
        kwargs = term.get("kwargs", {}) or {}
        if term["name"] == "two_unicycle_gaussian_obstacle":
            for cx, cy in kwargs.get("centers", ()):
                parts.append(
                    f'<circle cx="{_num(frame.x(cx))}" cy="{_num(frame.y(cy))}" '
                    f'r="{_num(kwargs.get("radius", 0.5) * frame.scale)}" fill="url(#solid)"/>'
                )
        elif term["name"] == "gaussian_mixture_obstacle":
            sigma = float(kwargs.get("sigma", 1.0))
            for cx, cy in kwargs.get("centers", ()):
                parts.append(
                    f'<circle cx="{_num(frame.x(cx))}" cy="{_num(frame.y(cy))}" '
                    f'r="{_num(3.0 * sigma * frame.scale)}" fill="url(#soft)"/>'
                )
        elif term["name"] == "vneck":
            parts.append(vneck_walls_svg(kwargs, frame))
    return "".join(parts)


def vneck_walls_svg(kwargs, frame):
    """The two walls of the V-neck: |y| > sqrt(a x^2 + c), where the softplus barrier switches on.

    Their tips stop at y = +-sqrt(c), which leaves the gap the particles pass through.
    """
    a, c = float(kwargs.get("x_coefficient", 2.0)), float(kwargs.get("c_squared", 0.36))
    top = frame.ylim[1]
    half = np.sqrt(max(top**2 - c, 0.0) / a)  # wall half-width at the frame edge
    xs = np.linspace(-half, half, 81)
    edge = np.minimum(np.sqrt(a * xs**2 + c), top)
    paths = []
    for sign in (1.0, -1.0):
        ys = sign * edge
        d = [f"M{frame.x(-half):.1f} {frame.y(sign * top):.1f}"]
        d.extend(f"L{frame.x(px):.1f} {frame.y(py):.1f}" for px, py in zip(xs, ys, strict=True))
        d.append("Z")
        paths.append("".join(d))
    return (
        f'<g fill="{GRAY}" fill-opacity="0.3" stroke="{GRAY}" stroke-opacity="0.7" '
        f'stroke-width="1.2" stroke-linejoin="round">'
        + "".join(f'<path d="{d}"/>' for d in paths)
        + "</g>"
    )


def defs_svg():
    return (
        "<defs>"
        '<path id="chev" d="M5 0L-3.5 3.6L-1.6 0L-3.5-3.6Z"/>'
        f'<radialGradient id="soft"><stop offset="0" stop-color="{GRAY}" stop-opacity="0.55"/>'
        f'<stop offset="1" stop-color="{GRAY}" stop-opacity="0"/></radialGradient>'
        f'<radialGradient id="solid"><stop offset="0.75" stop-color="{GRAY}" stop-opacity="0.32"/>'
        f'<stop offset="1" stop-color="{GRAY}" stop-opacity="0.12"/></radialGradient>'
        "</defs>"
    )


def trails_svg(pops, frame, stride, mean=False):
    """Faint full trajectories for every ``stride``-th particle, one group per population.

    With ``mean`` each population gets a single line: the path of its sample mean.
    """
    for xs, ys, _, color, _ in pops:
        idx = np.unique(np.linspace(0, xs.shape[0] - 1, 60).round().astype(int))
        if mean:
            mx, my = xs[idx].mean(axis=1), ys[idx].mean(axis=1)
            yield color, '<polyline points="' + " ".join(
                f"{frame.x(a):.1f},{frame.y(b):.1f}" for a, b in zip(mx, my, strict=True)
            ) + '"/>'
            continue
        lines = "".join(
            '<polyline points="'
            + " ".join(f"{_num(frame.x(xs[t, j]))},{_num(frame.y(ys[t, j]))}" for t in idx)
            + '"/>'
            for j in range(0, xs.shape[1], stride)
        )
        yield color, lines


def timeline_svg(data, frame, animated):
    seg = np.asarray(data["interfaces"])
    t0, t1 = float(data["times"][0]), float(data["times"][-1])
    left, right = frame.pad + 4, frame.width - frame.pad - 4
    y = frame.height - 15
    span = right - left
    ticks = "".join(
        f'<circle cx="{_num(left + (float(s) - t0) / (t1 - t0) * span)}" cy="{y}" r="2"/>'
        for s in seg
        if t0 < float(s) < t1
    )
    track = (
        f'<rect x="{left}" y="{y - 1}" width="{_num(span)}" height="2" rx="1" '
        f'fill="{GRAY}" fill-opacity="0.3"/>'
        f'<g fill="{GRAY}" fill-opacity="0.75">{ticks}</g>'
    )
    if not animated:
        return track
    progress = (
        f'<rect x="{left}" y="{y - 1}" width="0" height="2" rx="1" fill="{BLUE}">'
        f'<animate attributeName="width" begin="loop.begin" dur="{MOVE_BEGIN}s" values="0;0"/>'
        f'<animate attributeName="width" begin="loop.begin+{MOVE_BEGIN}s" dur="{MOVE}s" '
        f'values="0;{_num(span)}" fill="freeze"/></rect>'
    )
    return track + progress


def particle_svg(x_px, y_px, angles, color, radius, animated):
    """One particle; positions in pixels per frame, angles in SVG degrees or None."""
    x0, y0 = x_px[0], y_px[0]
    xe, ye = (x_px[-1], y_px[-1]) if not animated else (x0, y0)
    if angles is None:
        shape = f'<circle r="{radius}"/>'
    elif animated:
        a = ";".join(_num(v) for v in angles)
        shape = (
            f'<use href="#chev" transform="rotate({_num(angles[0])})">'
            f'<animateTransform attributeName="transform" type="rotate" begin="loop.begin" '
            f'dur="{MOVE_BEGIN}s" values="{_num(angles[0])};{_num(angles[0])}"/>'
            f'<animateTransform attributeName="transform" type="rotate" '
            f'begin="loop.begin+{MOVE_BEGIN}s" dur="{MOVE}s" values="{a}" fill="freeze"/></use>'
        )
    else:
        shape = f'<use href="#chev" transform="rotate({_num(angles[-1])})"/>'
    if not animated:
        return f'<g transform="translate({_num(xe)} {_num(ye)})">{shape}</g>'
    motion = _points(x_px - x0, y_px - y0)
    return (
        f'<g transform="translate({_num(x0)} {_num(y0)})">{shape}'
        f'<animateMotion begin="loop.begin" dur="{MOVE_BEGIN}s" values="0,0;0,0"/>'
        f'<animateMotion begin="loop.begin+{MOVE_BEGIN}s" dur="{MOVE}s" calcMode="linear" '
        f'values="{motion}" fill="freeze"/></g>'
    )


def charge_legend_svg(data, frame):
    """One quiet row in the top-left corner: which color carries which charge."""
    by_charge = {}
    for color, q in zip(BODY_COLORS, charges(data), strict=False):
        by_charge.setdefault(q, []).append(color)
    x, y = frame.pad + 6, frame.pad + 6
    parts = []
    for q in sorted(by_charge, key=lambda value: (abs(value) != 2, value < 0)):
        for color in by_charge[q]:
            parts.append(f'<circle cx="{x}" cy="{y}" r="3.2" fill="{color}"/>')
            x += 9
        label = f"{q:+g}".replace("-", "\u2212")
        parts.append(f'<text x="{x - 2}" y="{y + 4}">{label}</text>')
        x += 8 * len(label) + 12
    return (
        f'<g font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, '
        f'sans-serif" font-size="11" fill="{GRAY}">{"".join(parts)}</g>'
    )


def build_svg(name, preset, data, animated):
    frame = Frame(preset["xlim"], preset["ylim"], preset["width"])
    positions = data["positions"]
    pops = populations(positions, preset["kind"], data)
    idx = np.unique(np.linspace(0, positions.shape[0] - 1, preset["frames"]).round().astype(int))
    radius = 2.4 if preset["width"] > 600 else 2.1

    body = [defs_svg()]
    body.append(
        f'<rect x="0.5" y="0.5" width="{frame.width - 1}" height="{frame.height - 1}" rx="14" '
        f'fill="{GRAY}" fill-opacity="0.06" stroke="{GRAY}" stroke-opacity="0.22"/>'
    )
    body.append(obstacles_svg(preset, data, frame))
    for tx, ty in target_points(data["targets"], preset["kind"]):
        dots = "".join(
            f'<circle cx="{_num(frame.x(a))}" cy="{_num(frame.y(b))}" r="1.5"/>'
            for a, b in zip(tx, ty, strict=True)
        )
        body.append(f'<g fill="{GRAY}" fill-opacity="0.45">{dots}</g>')
    mean = preset["kind"] == "charges"
    stride = 3 if preset["kind"] == "pair" else 4
    opacity = (0.45 if animated else 0.6) if mean else (0.14 if animated else 0.22)
    for color, lines in trails_svg(pops, frame, stride, mean=mean):
        body.append(
            f'<g fill="none" stroke="{color}" stroke-opacity="{opacity}" '
            f'stroke-width="{1.5 if mean else 1}" stroke-linejoin="round">{lines}</g>'
        )
    if not animated:  # faint start positions for the still image
        for xs, ys, _, color, size in pops:
            dots = "".join(
                f'<circle cx="{_num(frame.x(a))}" cy="{_num(frame.y(b))}" '
                f'r="{(radius - 0.6) * size:.1f}"/>'
                for a, b in zip(xs[0], ys[0], strict=True)
            )
            body.append(f'<g fill="{color}" fill-opacity="0.3">{dots}</g>')
    body.append(timeline_svg(data, frame, animated))
    if preset["kind"] == "charges":
        body.append(charge_legend_svg(data, frame))

    groups = []
    for xs, ys, heading, color, size in pops:
        x_px, y_px = frame.x(xs[idx]), frame.y(ys[idx])
        angles = None
        if heading is not None:
            angles = -np.degrees(np.unwrap(heading[idx], axis=0))  # y axis points down
        items = "".join(
            particle_svg(
                x_px[:, j], y_px[:, j], None if angles is None else angles[:, j],
                color, f"{radius * size:.1f}", animated,
            )
            for j in range(xs.shape[1])
        )
        groups.append(f'<g fill="{color}">{items}</g>')

    if animated:
        clock = (
            '<rect width="0" height="0" opacity="0">'
            f'<animate id="loop" attributeName="opacity" begin="0s;loop.end" dur="{LOOP}s" '
            'values="0;0"/></rect>'
        )
        keys = f"0;{FADE_IN / LOOP:.4f};{(LOOP - FADE_OUT) / LOOP:.4f};1"
        fade = (
            f'<animate attributeName="opacity" begin="loop.begin" dur="{LOOP}s" '
            f'values="0;1;1;0" keyTimes="{keys}" fill="freeze"/>'
        )
        body.append(clock + f'<g opacity="0">{fade}{"".join(groups)}</g>')
    else:
        body.append("".join(groups))

    title = preset["title"]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{frame.width}" '
        f'height="{frame.height}" viewBox="0 0 {frame.width} {frame.height}" '
        f'role="img" aria-label="{title}"><title>{title}</title>{"".join(body)}</svg>\n'
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outputs_root", type=Path)
    parser.add_argument("--out", type=Path, default=Path(".github/assets"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--cache", type=Path, default=None, help="reuse rollouts (pickle)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, preset in PRESETS.items():
        if args.only and name not in args.only:
            continue
        cached = None if args.cache is None else args.cache / f"{name}.pkl"
        if cached is not None and cached.is_file():
            data = pickle.loads(cached.read_bytes())
        else:
            data = rollout(args.outputs_root / preset["run"], preset)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(pickle.dumps(data))
        for animated, suffix in ((True, ""), (False, "_static")):
            path = args.out / f"{name}{suffix}.svg"
            path.write_text(build_svg(name, preset, data, animated))
            print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
