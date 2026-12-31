"""Draw rule-based traffic around the agent; write docs/traffic.gif."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from highway import Traffic, VecHighway  # noqa: E402
from highway.physics import CAR_LENGTH, CHANGE_STEPS, DT, SUBSTEPS  # noqa: E402

SEED = 23
SECONDS = 20
FPS = 10
WINDOW = 240.0  # metres shown around the agent
WIDTH, HEIGHT = 960, 250
SCALE = WIDTH / WINDOW  # pixels per metre
LANE = 34  # pixels per lane, not to scale
ROAD_TOP = 40
RING_TOP = ROAD_TOP + 3 * LANE + 48
SLOW, FAST = 18.0, 32.0  # ends of the colour scale, m/s
LIGHT, DARK = (168, 204, 240), (16, 62, 120)
AGENT = (230, 110, 20)
INK, ROAD, PAPER = (40, 40, 40), (225, 225, 222), (255, 255, 255)


def colour(speed):
    """Blue ramp: darker is faster."""
    t = float(np.clip((speed - SLOW) / (FAST - SLOW), 0.0, 1.0))
    return tuple(
        round(a + t * (b - a)) for a, b in zip(LIGHT, DARK, strict=True)
    )


def record():
    """Positions, speeds and sideways positions at every decision."""
    env = VecHighway(1, Traffic(), seed=SEED)
    env.reset()
    states = []
    for _ in range(round(SECONDS / (DT * SUBSTEPS)) + 1):
        cars = env.cars
        side = cars.lane[0] + (
            (cars.old[0] - cars.lane[0]) * cars.timer[0] / CHANGE_STEPS
        )
        states.append((cars.x[0].copy(), cars.v[0].copy(), side))
        env.step_rules()
    return states


def interpolate(states, length):
    """Frames at FPS, linear between decisions."""
    per_decision = round(FPS * DT * SUBSTEPS)
    for (x0, v0, s0), (x1, v1, s1) in zip(states, states[1:], strict=False):
        move = (x1 - x0) % length
        for k in range(per_decision):
            t = k / per_decision
            yield (
                (x0 + t * move) % length,
                v0 + t * (v1 - v0),
                s0 + t * (s1 - s0),
            )


def draw(x, v, side, time, length, font):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    pen = ImageDraw.Draw(image)
    pen.text(
        (10, 10),
        f"time {time:4.1f} s     agent {v[0] * 3.6:3.0f} km/h",
        fill=INK,
        font=font,
    )
    # Legend: the agent and the speed scale of the other cars.
    pen.rectangle((560, 13, 580, 23), fill=AGENT)
    pen.text((586, 10), "agent", fill=INK, font=font)
    pen.text((660, 10), f"others {SLOW * 3.6:.0f}", fill=INK, font=font)
    for k in range(100):
        pen.line(
            (750 + k, 13, 750 + k, 23),
            fill=colour(SLOW + (FAST - SLOW) * k / 99),
        )
    pen.text((858, 10), f"{FAST * 3.6:.0f} km/h", fill=INK, font=font)

    bottom = ROAD_TOP + 3 * LANE
    pen.rectangle((0, ROAD_TOP, WIDTH, bottom), fill=ROAD)
    offset = (x[0] % 12.0) * SCALE
    for lane in (1, 2):
        y = bottom - lane * LANE
        for start in np.arange(-offset, WIDTH, 12.0 * SCALE):
            pen.line((start, y, start + 4.0 * SCALE, y), fill=PAPER, width=2)
    # Cars relative to the agent, which stays at 40 % of the window.
    rel = (x - x[0] + length / 2) % length - length / 2
    for i in range(x.size - 1, -1, -1):
        front = (0.4 * WINDOW + rel[i]) * SCALE
        y = bottom - (side[i] + 0.5) * LANE
        pen.rounded_rectangle(
            (front - CAR_LENGTH * SCALE, y - 7, front, y + 7),
            radius=4,
            fill=AGENT if i == 0 else colour(v[i]),
        )
    pen.text(
        (10, bottom + 6),
        f"{WINDOW:.0f} m around the agent, driving to the right",
        fill=INK,
        font=font,
    )

    pen.text(
        (10, RING_TOP - 18),
        f"whole ring, {length / 1000:.0f} km",
        fill=INK,
        font=font,
    )
    pen.rectangle((0, RING_TOP, WIDTH, RING_TOP + 30), fill=ROAD)
    for i in range(x.size - 1, -1, -1):
        px = x[i] / length * WIDTH
        py = RING_TOP + 25 - side[i] * 10
        half = 4 if i == 0 else 2
        pen.rectangle(
            (px - 2 * half, py - half, px, py + half - 1),
            fill=AGENT if i == 0 else colour(v[i]),
        )
    return image


def main():
    length = Traffic().length
    font = ImageFont.load_default(size=14)
    frames = [
        draw(*state, k / FPS, length, font)
        for k, state in enumerate(interpolate(record(), length))
    ]
    # One palette for all frames keeps colours steady and the file small.
    palette = frames[0].quantize(colors=64)
    frames = [
        f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames
    ]
    out = ROOT / "docs" / "traffic.gif"
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        optimize=True,
    )
    print(f"{out.name}: {len(frames)} frames, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
