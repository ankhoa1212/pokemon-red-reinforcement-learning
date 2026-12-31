"""
End-to-end evaluation of pixel-only area mapping on the real game.

Drives PokemonRedEnv with its own action set from a bundled start state:
first a scripted walk out of the start building and back in (to force
re-entries through doors and fades), then a seeded random walk. After every
step the harness reads the ROM's current map id and player position. Only
this harness reads RAM; the area mapper never sees it.

The run is scored against those map ids:

- A "place" is a set of map ids the camera scrolls between without a warp
  (for example a town and the route it opens onto), since one scrolling
  area legitimately spans both. Two map ids join one place when the player
  leaves one across its edge and arrives on the opposite edge of the other.
- False split: one place whose frames ended up in more than one area after
  the final atlas sync. Steps within TRANSITION_STEPS of a map change are
  not scored, because the ROM's map id and the screen switch a step or two
  apart.
- Merge: one area whose frames span more than one place. Pixel-only mapping
  is expected to merge places that look identical (Pokemon Centers, Marts);
  every merge is listed with a sample screenshot for review.

Usage (needs a Pokemon Red ROM and a PyBoy version that loads the bundled
start states):

    python tools/evaluate_area_mapping.py --rom path/to/pokemon_red.gb \\
        --steps 4000 --out area_eval/
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from area_mapping.global_atlas import GlobalAtlas  # noqa: E402
from area_mapping.render import save_atlas  # noqa: E402
from pokemon_red_env import PokemonRedEnv  # noqa: E402

# Pokemon Red RAM addresses, harness-only ground truth.
RAM_MAP_ID = 0xD35E
RAM_PLAYER_Y = 0xD361
RAM_PLAYER_X = 0xD362
RAM_MAP_HEIGHT = 0xD368  # in 2x2-step blocks
RAM_MAP_WIDTH = 0xD369

# Env action indices (PokemonRedEnv.actions order).
DOWN, LEFT, RIGHT, UP, A, B, START = range(7)
ARROWS = (DOWN, LEFT, RIGHT, UP)

TRANSITION_STEPS = 2


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def read_location(env):
    memory = env.pyboy.memory
    return {
        "map": memory[RAM_MAP_ID],
        "x": memory[RAM_PLAYER_X],
        "y": memory[RAM_PLAYER_Y],
        "height": memory[RAM_MAP_HEIGHT] * 2,
        "width": memory[RAM_MAP_WIDTH] * 2,
    }


def is_seamless_connection(prev, cur):
    """True when the player crossed a map edge onto the opposite edge of the
    next map, which is how connected outdoor maps scroll into each other.
    Warps (doors, stairs) land away from the opposite edge."""
    if prev["map"] == cur["map"]:
        return False
    crossings = [
        (prev["y"] == 0, cur["y"] == cur["height"] - 1),
        (prev["y"] == prev["height"] - 1, cur["y"] == 0),
        (prev["x"] == 0, cur["x"] == cur["width"] - 1),
        (prev["x"] == prev["width"] - 1, cur["x"] == 0),
    ]
    return any(left and arrived for left, arrived in crossings)


class Evaluator:
    def __init__(self, env, sync_interval):
        self.env = env
        self.sync_interval = sync_interval
        self.atlas = GlobalAtlas(env.observation_space["screen"].shape)
        self.ids = UnionFind()
        self.places = UnionFind()
        self.records = []  # (area id at that step or None, map id)
        self.samples = {}
        self.observe_seconds = []
        self.steps = 0
        self.location = read_location(env)

        observe = env.area_mapper.observe

        def timed_observe(frame):
            start = time.perf_counter()
            result = observe(frame)
            self.observe_seconds.append(time.perf_counter() - start)
            return result

        env.area_mapper.observe = timed_observe

    def step(self, action):
        _, _, _, _, info = self.env.step(action)
        self.steps += 1
        location = read_location(self.env)
        self.places.find(location["map"])
        if is_seamless_connection(self.location, location):
            self.places.union(self.location["map"], location["map"])
        self.location = location
        area_id = self.env.area_mapper.current_area_id
        self.records.append((area_id, location["map"]))
        if area_id is not None:
            key = (area_id, location["map"])
            if key not in self.samples:
                self.samples[key] = self.env._get_obs()["screen"].copy()
        if self.steps % self.sync_interval == 0:
            self.sync()
        return info

    def sync(self):
        updates, stats = self.atlas.merge([self.env.pending_atlas_patches()])
        update = updates[0]
        for local_id, (global_id, _, _) in update.renames.items():
            self.ids.union(local_id, global_id)
        for absorbed, (survivor, _, _) in update.aliases.items():
            self.ids.union(absorbed, survivor)
        self.env.apply_atlas_update(update)
        return stats

    def score(self):
        stats = self.sync()
        place_areas = defaultdict(Counter)
        area_places = defaultdict(Counter)
        maps = [m for _, m in self.records]
        changes = [i for i in range(1, len(maps)) if maps[i] != maps[i - 1]]
        near_change = set()
        for i in changes:
            near_change.update(range(i - TRANSITION_STEPS, i + TRANSITION_STEPS))
        for step, (area_id, map_id) in enumerate(self.records):
            if step in near_change:
                continue
            place = self.places.find(map_id)
            if area_id is None:
                continue
            area = self.ids.find(area_id)
            place_areas[place][area] += 1
            area_places[area][place] += 1

        def maps_in(place):
            return sorted(m for m in self.places.parent if self.places.find(m) == place)

        splits = {
            str(maps_in(place)): dict(areas)
            for place, areas in place_areas.items()
            if len(areas) > 1
        }
        merges = {
            str(area): {str(maps_in(place)): n for place, n in places.items()}
            for area, places in area_places.items()
            if len(places) > 1
        }
        cost_ms = np.array(self.observe_seconds) * 1000
        return {
            "steps": self.steps,
            "places_visited": len({self.places.find(m) for _, m in self.records}),
            "maps_visited": sorted({int(m) for _, m in self.records}),
            "areas_total": stats.areas_total,
            "territory_px_total": stats.known_pixels,
            "false_splits": splits,
            "merges": merges,
            "tracked_step_fraction": round(
                sum(1 for a, _ in self.records if a is not None) / max(1, len(self.records)), 3
            ),
            "observe_ms": {
                "mean": round(float(cost_ms.mean()), 3),
                "p99": round(float(np.percentile(cost_ms, 99)), 3),
                "max": round(float(cost_ms.max()), 3),
            },
        }

    def save_samples(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for (area_id, map_id), frame in self.samples.items():
            name = f"area_{self.ids.find(area_id)}_map_{map_id}.png"
            cv2.imwrite(str(directory / name), frame)


def walk_until_map_changes(evaluator, direction, max_steps=80):
    """Walks one direction, sidestepping when blocked and dismissing text,
    until the map id changes. Returns whether it did."""
    start_map = evaluator.location["map"]
    sidestep = LEFT
    for _ in range(max_steps):
        before = (evaluator.location["x"], evaluator.location["y"])
        evaluator.step(direction)
        if evaluator.location["map"] != start_map:
            return True
        if (evaluator.location["x"], evaluator.location["y"]) == before:
            evaluator.step(B)
            evaluator.step(sidestep)
            sidestep = RIGHT if sidestep == LEFT else LEFT
    return False


def scripted_doorway_rounds(evaluator, rounds):
    """Leaves the start building, walks a little outside, goes back in, and
    comes out again, so both sides of a door are re-entered after fades."""
    if not walk_until_map_changes(evaluator, DOWN):
        return 0
    completed = 0
    for _ in range(rounds):
        # Step off the doormat and back, so the door is directly above.
        for action in (DOWN, LEFT, LEFT, RIGHT, RIGHT):
            evaluator.step(action)
        if not walk_until_map_changes(evaluator, UP, max_steps=12):
            break
        if not walk_until_map_changes(evaluator, DOWN):
            break
        completed += 1
    return completed


def random_walk(evaluator, steps, rng):
    """Sticky random walk over the env's full action set, biased toward
    movement so the camera scrolls often."""
    action = DOWN
    for _ in range(steps):
        roll = rng.random()
        if roll < 0.05:
            action = START
        elif roll < 0.15:
            action = rng.choice((A, B))
        elif action not in ARROWS or rng.random() < 0.25:
            action = rng.choice(ARROWS)
        evaluator.step(action)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rom", required=True)
    parser.add_argument(
        "--state", default=str(REPO_ROOT / "start_states" / "has_pokedex.state")
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--doorway-rounds", type=int, default=2)
    parser.add_argument("--sync-interval", type=int, default=512)
    parser.add_argument("--out", default="area_eval")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as env_data:
        env = PokemonRedEnv(
            {
                "game_path": args.rom,
                "start_state_path": args.state,
                "image_directory": "images/",
                "env_data_directory": env_data + "/",
                "save_info": False,
                "debug": False,
                "view": "null",
                "frame_rate": 24,
                "max_steps": args.steps + 10_000,
                "output_shape": (144, 160),
            }
        )
        env.pyboy.set_emulation_speed(0)
        try:
            env.reset()
            evaluator = Evaluator(env, args.sync_interval)
            rounds = scripted_doorway_rounds(evaluator, args.doorway_rounds)
            remaining = max(0, args.steps - evaluator.steps)
            random_walk(evaluator, remaining, random.Random(args.seed))
            report = evaluator.score()
            report["doorway_rounds_completed"] = rounds
            save_atlas(evaluator.atlas.areas, out / "atlas")
            evaluator.save_samples(out / "samples")
        finally:
            env.close()

    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if report["false_splits"] else 0


if __name__ == "__main__":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    sys.exit(main())
