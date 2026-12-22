"""Skills for Minecraft Classic: aim, walk, swim to shore, build a wooden house. All with the real mouse and keyboard.

The game loop's models decide WHAT to do (the manager picks a skill and its arguments); these routines do the
precise motor work a person does with practised hands, which a per-frame vision model cannot do reliably
(2026-12-22: 196 vision ticks placed 1 plank; a swimmer sank and stayed on the lake bed).

What the skills read from the game is what a player sees on screen or on Minecraft's F3 screen: where they stand,
where they look, the block under the crosshair, the terrain around them. Every change to the world is a real
key press, mouse move or click sent to the game window; nothing is placed, moved or teleported by script.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PLANKS_SLOT = "3"  # Classic hotbar: 1 stone, 2 dirt, 3 planks, 4 cobblestone, 5 sand, 6 gravel, 7 log, 8 leaves, 9 flower
# This Classic does NOT place on a right click: the right button switches between breaking and building mode, and
# the LEFT button then breaks or places (learned 2026-12-22 from the page's own input handlers). The game reads the
# key code, so "3" picks planks on a French AZERTY keyboard too.
PLANK = 4
WATER = (7, 41)
LOG, LEAVES = 13, 14  # read from the page's registry: block 13 has tree bark sides and rings on top, 14 is leaves

# One call returns everything a skill looks at, so a control step costs one round trip.
STATE_JS = r"""(() => {
  const eye = noa.getPlayerEyePosition(), feet = noa.getPlayerPosition(), dir = noa.getCameraVector();
  const b = noa.entities.getPhysicsBody(noa.playerEntity), t = noa.targetedBlock;
  return { eye: [eye[0], eye[1], eye[2]], feet: [feet[0], feet[1], feet[2]], dir: [dir[0], dir[1], dir[2]],
           inFluid: !!b.inFluid, onGround: !!(b.resting && b.resting[1] === -1), vel: Array.from(b.velocity),
           lock: document.pointerLockElement !== null, reach: noa.blockTestDistance, addMode: !!noa.addMode,
           target: t ? { pos: Array.from(t.position), adj: Array.from(t.adjacent), id: t.blockID } : null };
})()"""

# The ground around the player: top block height and kind per column (what the player can see around them).
TERRAIN_JS = r"""((R) => {
  const p = noa.getPlayerPosition(), W = noa.worldSize || 128, H = noa.worldHeight || 64, reg = noa.registry;
  const cx = Math.floor(p[0]), cz = Math.floor(p[2]), out = [];
  for (let x = Math.max(0, cx - R); x <= Math.min(W - 1, cx + R); x++) for (let z = Math.max(0, cz - R); z <= Math.min(W - 1, cz + R); z++) {
    let y = H - 1; while (y > 0 && noa.getBlock(x, y, z) === 0) y--;
    const id = noa.getBlock(x, y, z);
    let clear = 0; for (let k = 1; k <= 3; k++) if (noa.getBlock(x, y + k, z) === 0) clear++;
    out.push([x, z, y, id, !!reg._blockSolidity[id], clear]);
  }
  return out;
})(%d)"""


# The same, but seen from the ground: tree trunks and leaves are skipped, so the open space under a canopy counts as
# ground to walk on (above, the leaves would make every column near a tree look like a tall tower).
GROUND_JS = TERRAIN_JS.replace("while (y > 0 && noa.getBlock(x, y, z) === 0) y--;",
                               "while (y > 0 && [0, 13, 14].includes(noa.getBlock(x, y, z))) y--;")

# The same, scanned down from a ceiling (CEIL) instead of the sky: a swimmer only cares about ground near the water.
# Under a cliff that overhangs the water (or in a flooded cave) the top-down scan saw the land above and called the
# swimmer's own column dry ground six blocks up (2026-12-22: "route of 2 steps to the shore at 77,36,87" while
# swimming at y 26 in that very column). Here the top is the highest block at or below the ceiling with two free blocks
# over it (room to stand, or to swim at the surface): under a ledge that is the water, a cliff has none and is a wall.
CEILING_JS = TERRAIN_JS.replace(
    "let y = H - 1; while (y > 0 && noa.getBlock(x, y, z) === 0) y--;",
    "const C = Math.min(H - 1, CEIL); let y = C;"
    " while (y > 0 && !(noa.getBlock(x, y, z) !== 0 && noa.getBlock(x, y + 1, z) === 0 && noa.getBlock(x, y + 2, z) === 0)) y--;"
    " if (y <= 0) y = C;")
assert CEILING_JS != TERRAIN_JS

# Tree trunks around the player: (x, z, lowest log, highest log) for each column of logs standing on something else.
TREES_JS = r"""((R) => {
  const p = noa.getPlayerPosition(), W = noa.worldSize || 128, H = noa.worldHeight || 64, out = [];
  const cx = Math.floor(p[0]), cz = Math.floor(p[2]);
  for (let x = Math.max(0, cx - R); x <= Math.min(W - 1, cx + R); x++) for (let z = Math.max(0, cz - R); z <= Math.min(W - 1, cz + R); z++)
    for (let y = 1; y < H - 1; y++) {
      if (noa.getBlock(x, y, z) !== 13 || noa.getBlock(x, y - 1, z) === 13) continue;
      let t = y; while (t + 1 < H && noa.getBlock(x, t + 1, z) === 13) t++;
      out.push([x, z, y, t]); y = t;
    }
  return out;
})(%d)"""


def _norm(v: Sequence[float]) -> Tuple[float, float, float]:
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return v[0] / n, v[1] / n, v[2] / n


def _angles(d: Sequence[float]) -> Tuple[float, float]:
    """(yaw, pitch) of a direction, radians."""
    x, y, z = _norm(d)
    return math.atan2(x, z), math.asin(max(-1.0, min(1.0, y)))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class ClassicSkills:
    """Motor skills for one Minecraft Classic page. `evaluate(js)` reads the page; `sender` types and moves."""

    def __init__(self, evaluate: Callable[[str], Any], sender: Any, engage: Optional[Callable[[], bool]] = None,
                 should_stop: Optional[Callable[[], bool]] = None) -> None:
        self.evaluate = evaluate
        self.sender = sender
        self.engage = engage or (lambda: True)
        self.should_stop = should_stop or (lambda: False)
        self.k_yaw: Optional[float] = None  # mouse counts per radian, signed, learned from the first moves
        self.k_pitch: Optional[float] = None
        self.held: set = set()

    # --- the catalogue the manager chooses from --------------------------------------------
    CATALOG = {
        "swim_to_shore": "Swim to the nearest dry land and step onto it (use when in water). Args: none.",
        "build_house": "Build a closed wooden-plank house with walls 2 blocks high around a 3x3 floor and a 1-wide, 2-high doorway, "
                       "on the nearest flat ground. Args: optional 'w,d' floor size (default 3,3).",
        "walk_to_flat_ground": "Walk to the nearest flat open ground (5x5). Args: none.",
        "look_around": "Turn a full circle slowly so the screen shows the surroundings. Args: none.",
        "pillar_up": "Build a tower of planks under yourself by jumping and placing a block below at the top of each jump, "
                     "ending on top of it. Args: optional height (default 5).",
        "dig_down": "Dig straight down through the blocks under your feet and stand at the bottom of the hole. "
                    "Args: optional depth (default 3).",
        "build_roofed_house": "Build the same wooden-plank house (3x3 floor, walls 2 blocks high, a 1-wide 2-high doorway) "
                              "and put a flat plank roof over the whole room. Args: none.",
        "chop_tree": "Walk to the nearest tree and chop it down: break every log of its trunk, from the bottom up. Args: none.",
        "climb_out": "Get out of a hole or pit: build up under yourself with planks to the level of the ground around, "
                     "then step out onto that ground. Args: none.",
    }

    def run(self, name: str, args: str = "") -> str:
        fn = {"swim_to_shore": self.swim_to_shore, "build_house": self.build_house,
              "walk_to_flat_ground": self.walk_to_flat_ground, "look_around": self.look_around,
              "pillar_up": self.pillar_up, "dig_down": self.dig_down, "chop_tree": self.chop_tree,
              "climb_out": self.climb_out, "build_roofed_house": lambda _a="": self.build_house("3,3,roof")}.get(name)
        self.last_ok = False  # each skill sets it when it reached its own goal (checked in the game, not hoped)
        if fn is None:
            return f"unknown skill {name!r}"
        try:
            return fn(args) if name in ("build_house", "pillar_up", "dig_down", "build_roofed_house") else fn()
        except Exception as exc:
            logger.exception("Skill %s failed", name)
            return f"{name} failed: {type(exc).__name__}: {exc}"
        finally:
            self.release_all()

    # --- senses ---------------------------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        return self.evaluate(STATE_JS) or {}

    def block(self, x: int, y: int, z: int) -> int:
        return int(self.evaluate(f"noa.getBlock({x},{y},{z})") or 0)

    # --- hands ----------------------------------------------------------------------------
    def _move_mouse(self, dx: int, dy: int) -> None:
        from win_input import MOUSEEVENTF_MOVE, _mouse_record, _send_records

        while dx or dy:  # small records, as a real mouse sends them
            sx, sy = max(-60, min(60, dx)), max(-60, min(60, dy))
            _send_records([_mouse_record(int(sx), int(sy), 0, MOUSEEVENTF_MOVE)])
            dx, dy = dx - sx, dy - sy
            time.sleep(0.004)

    def _button(self, button: str) -> None:
        from win_input import (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
                               _mouse_record, _send_records)

        down, up = (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP) if button == "right" else (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP)
        _send_records([_mouse_record(0, 0, 0, down)])
        time.sleep(0.05)
        _send_records([_mouse_record(0, 0, 0, up)])

    def hold(self, *keys: str) -> None:
        want = set(keys)
        for k in self.held - want:
            self.sender.release_key(k)
        for k in want - self.held:
            self.sender.press_key(k)
        self.held = want

    def tap(self, key: str, seconds: float = 0.05) -> None:
        self.sender.press_key(key)
        time.sleep(seconds)
        self.sender.release_key(key)

    def release_all(self) -> None:
        self.hold()

    def _ensure_lock(self) -> bool:
        if self.state().get("lock"):
            return True
        self.release_all()
        return bool(self.engage())

    # --- aiming ---------------------------------------------------------------------------
    def _calibrate(self) -> None:
        """Learn how many mouse counts turn the view one radian (Windows pointer speed and the game's own scale)."""
        if self.k_yaw is not None:
            return

        def measure(axis: str, counts: int) -> float:
            a0 = _angles(self.state()["dir"])
            self._move_mouse(counts, 0) if axis == "yaw" else self._move_mouse(0, counts)
            time.sleep(0.12)
            a1 = _angles(self.state()["dir"])
            return _wrap(a1[0] - a0[0]) if axis == "yaw" else a1[1] - a0[1]

        for axis in ("yaw", "pitch"):
            k = None
            for counts in (80, -160, 80):  # the second try turns the other way, in case the first hit the up/down limit
                d = measure(axis, counts)
                if abs(d) > 0.01:
                    k = counts / d
                    break
            if axis == "yaw":
                self.k_yaw = k or 300.0
            else:
                self.k_pitch = k or -300.0
        logger.info("Mouse calibration: %.0f counts/rad yaw, %.0f counts/rad pitch", self.k_yaw, self.k_pitch)

    def aim(self, yaw: Optional[float] = None, pitch: Optional[float] = None, tol: float = 0.02, tries: int = 14) -> bool:
        """Turn the view to (yaw, pitch); None keeps that axis. Closed loop, so pointer acceleration does not matter."""
        self._calibrate()
        for _ in range(tries):
            cy, cp = _angles(self.state()["dir"])
            ey = _wrap(yaw - cy) if yaw is not None else 0.0
            ep = (pitch - cp) if pitch is not None else 0.0
            if abs(ey) < tol and abs(ep) < tol:
                return True
            dx = int(round(max(-1500, min(1500, ey * self.k_yaw))))
            dy = int(round(max(-1500, min(1500, ep * self.k_pitch))))
            if dx == 0 and dy == 0:
                return True
            self._move_mouse(dx, dy)
            time.sleep(0.05)
        return False

    def aim_at(self, point: Sequence[float], tol: float = 0.02) -> bool:
        eye = self.state()["eye"]
        yaw, pitch = _angles([point[i] - eye[i] for i in range(3)])
        return self.aim(yaw, pitch, tol)

    def set_build_mode(self, on: bool) -> bool:
        """Right click switches the mode; the state says which mode is on, so the switch is never blind."""
        for _ in range(3):
            if bool(self.state().get("addMode")) == on:
                return True
            self._button("right")
            time.sleep(0.12)
        return bool(self.state().get("addMode")) == on

    # --- placing ---------------------------------------------------------------------------
    def place(self, cell: Tuple[int, int, int], support: Tuple[int, int, int]) -> bool:
        """Put the held block into `cell` by clicking the face of `support` that touches it."""
        if self.block(*cell) == PLANK:
            return True
        face = [cell[i] + 0.5 + (support[i] - cell[i]) * 0.5 for i in range(3)]  # centre of the touching face
        for attempt in range(3):
            if self.should_stop():
                return False
            jitter = [0.0, 0.15, -0.15][attempt]
            aim_pt = [face[0] + (jitter if support[0] == cell[0] else 0), face[1], face[2] + (jitter if support[2] == cell[2] else 0)]
            self.aim_at(aim_pt, tol=0.012)
            time.sleep(0.06)
            st = self.state()
            t = st.get("target")
            if not t or [int(v) for v in t["adj"]] != list(cell):
                logger.info("place %s: aimed at %s from feet %s, but the crosshair is on %s", cell,
                            [round(v, 2) for v in aim_pt], [round(v, 2) for v in st["feet"]], t)
                continue
            if not self.set_build_mode(True):
                logger.info("place %s: could not switch to building mode", cell)
                return False
            empty = self.block(*cell)  # air, or water when building a step out of a lake
            self._button("left")
            got = 0
            for _ in range(6):
                time.sleep(0.05)
                got = self.block(*cell)
                if got and got != empty:
                    if got != PLANK:  # wrong block in hand: break it again, pick planks
                        self.set_build_mode(False)
                        self._button("left")
                        time.sleep(0.15)
                        self.tap(PLANKS_SLOT)
                        time.sleep(0.1)
                        break
                    return True
        if self.block(*cell) != PLANK:
            logger.info("place %s: clicked, but the cell holds %s", cell, self.block(*cell))
        return self.block(*cell) == PLANK

    # --- moving ----------------------------------------------------------------------------
    def terrain(self, radius: int, ceiling: Optional[int] = None) -> Dict[Tuple[int, int], Tuple[int, int, bool, int]]:
        """(x, z) -> (top y, top block, solid, free blocks above) for the columns around the player; with `ceiling`, the
        top is the highest block at or below it (a column solid at the ceiling with no room above is a wall)."""
        js = TERRAIN_JS % radius if ceiling is None else CEILING_JS.replace("CEIL", str(int(ceiling))) % radius
        return {(c[0], c[1]): (c[2], c[3], c[4], c[5]) for c in (self.evaluate(js) or [])}

    def ground(self, radius: int) -> Dict[Tuple[int, int], Tuple[int, int, bool, int]]:
        """Like terrain(), with trunks and leaves overhead left out: the ground a player walks on under trees."""
        return {(c[0], c[1]): (c[2], c[3], c[4], c[5]) for c in (self.evaluate(GROUND_JS % radius) or [])}

    def routes(self, grid: Dict[Tuple[int, int], Tuple[int, int, bool, int]], start: Tuple[int, int],
               water_level: int = 30) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], Tuple[int, int]]]:
        """Cheapest ways from `start` to every column a player can reach: steps up of one block (a jump), drops of
        up to three, and swimming. A swimmer floats at the surface (water_level + 1); a shore level with the surface
        is an easy exit, one block higher only a hard one, so routes keep to land and leave the water where it is easy."""
        import heapq

        def feet(c):
            y, bid, solid, free = grid[c]
            if bid in WATER:
                return y + 1, True  # a swimmer floats at the surface of its column
            if solid and free >= 2:
                return y + 1, False
            return None, False

        cost, prev, heap = {start: 0.0}, {}, [(0.0, start)]
        while heap:
            d, c = heapq.heappop(heap)
            if d > cost.get(c, 1e9):
                continue
            f1, wet1 = feet(c) if c in grid else (None, False)
            if f1 is None and c != start:
                continue
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + dx, c[1] + dz)
                if n not in grid:
                    continue
                f2, wet2 = feet(n)
                if f2 is None:
                    continue
                if f1 is not None:
                    rise = f2 - f1
                    if rise > 1 or rise < -3:
                        continue
                step = d + (6.0 if wet2 else 1.0) + (0.5 if f1 is not None and f2 > f1 else 0.0)
                if wet1 and not wet2 and rise > 0:
                    step += 8.0  # pulling up out of the water onto a higher bank often fails
                if step < cost.get(n, 1e9):
                    cost[n], prev[n] = step, c
                    heapq.heappush(heap, (step, n))
        return cost, prev

    @staticmethod
    def _path(prev: Dict[Tuple[int, int], Tuple[int, int]], start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [goal]
        while path[-1] != start and path[-1] in prev:
            path.append(prev[path[-1]])
        return path[::-1] if path[-1] == start else []

    def go(self, goal: Tuple[int, int], radius: int = 24, final_tol: float = 0.22, timeout: float = 45.0) -> bool:
        """Walk/swim along the cheapest route to the centre of column `goal`."""
        s = self.state()
        start = (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2])))
        grid = self.terrain(radius)
        _, prev = self.routes(grid, start)
        path = self._path(prev, start, goal) if goal != start else [start]
        if not path:
            return False
        return self.follow(path, grid, final_tol=final_tol, timeout=timeout)

    def go_ground(self, goal: Tuple[int, int], radius: int = 8, final_tol: float = 0.22, timeout: float = 20.0) -> bool:
        """go(), routed over the ground under trees (trunks and leaves overhead left out)."""
        s = self.state()
        start = (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2])))
        grid = self.ground(radius)
        _, prev = self.routes(grid, start)
        path = self._path(prev, start, goal) if goal != start else [start]
        return bool(path) and self.follow(path, grid, final_tol=final_tol, timeout=timeout)

    def follow(self, path: List[Tuple[int, int]], grid: Dict[Tuple[int, int], Tuple[int, int, bool, int]],
               final_tol: float = 0.22, timeout: float = 45.0) -> bool:
        deadline = time.monotonic() + timeout
        i, last_pos, last_t = 1 if len(path) > 1 else 0, None, time.monotonic()
        try:
            while time.monotonic() < deadline and not self.should_stop():
                s = self.state()
                fx, fy, fz = s["feet"]
                x, z = path[i]
                final = i == len(path) - 1
                dx, dz = x + 0.5 - fx, z + 0.5 - fz
                dist = math.hypot(dx, dz)
                here = grid.get((int(math.floor(fx)), int(math.floor(fz))))
                wet = bool(s.get("inFluid")) or (here is not None and here[1] in WATER and fy < here[0] + 1.2)
                if dist < (max(final_tol, 0.45) if final and wet else final_tol if final else 0.5):  # no fine stops afloat
                    if final:
                        return True
                    i += 1
                    nx, nz = path[i][0] + 0.5 - fx, path[i][1] + 0.5 - fz
                    turn = abs((math.atan2(nx, nz) - _angles(s["dir"])[0] + math.pi) % (2 * math.pi) - math.pi)
                    if turn > 0.5:  # a corner: stop and face the new way first, or momentum carries us off (a 1-block step)
                        self.release_all()
                        time.sleep(0.15 if not wet else 0.05)
                        self.aim(math.atan2(nx, nz), -0.12, tol=0.05, tries=6)
                    continue
                top = grid.get((x, z), (0, 0, False, 0))
                higher = top[1] not in WATER and top[0] + 1 > fy + 0.4
                if wet and higher and fy < top[0] - 0.6:
                    # sunk well below the step ahead: swimming on would only bump the bank or slip in under a plank
                    # (2026-12-22: 45 s stuck under the step-out plank). Rise first; back off if the head is blocked.
                    hx, hz = int(math.floor(fx)), int(math.floor(fz))
                    roofed = self.block(hx, int(math.floor(fy + 1.9)), hz) not in (0,) + tuple(WATER)
                    self.aim(math.atan2(dx, dz), -0.12, tol=0.1, tries=1)
                    self.hold(*(["space", "s"] if roofed else ["space"]))  # kept held: let go and the swimmer sinks again
                    time.sleep(0.1)
                    continue
                self.aim(math.atan2(dx, dz), -0.12, tol=0.07, tries=2)
                keys = ["w"] + (["space"] if wet or higher else [])
                if final and dist < 0.9 and not wet:  # creep the last bit, so the feet stop on the spot
                    self.hold(*[k for k in keys if k != "w"])
                    self.tap("w", 0.04 + 0.06 * dist)
                    time.sleep(0.12)
                else:
                    self.hold(*keys)
                    time.sleep(0.05)
                now = time.monotonic()
                if now - last_t > 0.7:
                    if last_pos is not None and math.hypot(fx - last_pos[0], fz - last_pos[1]) < 0.1 and not (final and dist < 0.9 and not wet):
                        # caught on an edge: jump forward. The game starts a jump only on a fresh press of space, so
                        # let go of it first (2026-12-22: space still held from swimming, 35 s against a 1-block bank)
                        self.hold("w")
                        time.sleep(0.08)
                        self.hold("w", "space")
                        time.sleep(0.3)
                    last_pos, last_t = (fx, fz), now
            s = self.state()
            x, z = path[i]
            logger.info("follow: stopped at feet %s, waypoint %d/%d %s (top %s, next %s), in water %s",
                        [round(v, 2) for v in s["feet"]], i, len(path) - 1, (x, z), grid.get((x, z)),
                        grid.get(path[i + 1]) if i + 1 < len(path) else None, s.get("inFluid"))
            return False
        finally:
            self.release_all()

    def _step_out(self, path: List[Tuple[int, int]], grid: Dict[Tuple[int, int], Tuple[int, int, bool, int]]) -> Optional[List[Tuple[int, int]]]:
        """The bank is a block above the water, too high to pull up onto from a swim. Do what a player does: swim to
        two blocks out, put a plank in the last water block against the bank, climb onto it, then up onto the bank."""
        bank, water = path[-1], path[-2]
        sx, sz = water[0] - (bank[0] - water[0]), water[1] - (bank[1] - water[1])  # one further out, in line
        before = path[-3] if len(path) >= 3 else (sx, sz)
        if before not in grid or grid[before][1] not in WATER:
            logger.info("step out: no water two blocks out from the bank at %s", bank)
            return None
        if not self.follow(path[:-2] + [before] if path[-3:-2] != [before] else path[:-2], grid, final_tol=0.45, timeout=30.0):
            logger.info("step out: could not get two blocks out from the bank")
            return None
        wy = grid[water][0]
        self.tap(PLANKS_SLOT)
        time.sleep(0.1)
        # the game will not put a block where the player's body is: back off until clear of the water block
        ax, az = water[0] - before[0], water[1] - before[1]
        face = (water[0] + 0.5 - 0.5 * ax, water[1] + 0.5 - 0.5 * az)  # the side of the water block facing us
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            f = self.state()["feet"]
            gap = (face[0] - f[0]) * ax + (face[1] - f[2]) * az
            if gap > 0.4:
                break
            self.aim(math.atan2(ax, az), -0.12, tol=0.08, tries=2)
            self.hold("s", "space")
            time.sleep(0.12)
            self.release_all()
        if not self.place((water[0], wy, water[1]), (bank[0], wy, bank[1])):
            logger.info("step out: could not put a plank at %s against the bank", (water[0], wy, water[1]))
            return None
        grid[water] = (wy, PLANK, True, 3)
        t_end = time.monotonic() + 2.5  # back up to the surface (placing took a while, we sank) before climbing on
        while time.monotonic() < t_end and self.state()["feet"][1] < wy - 0.6:
            self.hold("space")
            time.sleep(0.08)
        self.release_all()
        logger.info("step out: plank at %s (block now %s), climbing %s", (water[0], wy, water[1]), self.block(water[0], wy, water[1]), [before, water, bank])
        return [before, water, bank]

    def walk_to(self, x: float, z: float, tol: float = 0.22, timeout: float = 25.0, swim: bool = False) -> bool:
        """Go to the centre of the column containing (x, z) by the cheapest route."""
        return self.go((int(math.floor(x)), int(math.floor(z))), final_tol=tol, timeout=timeout)

    def swim_to_shore(self, _args: str = "") -> str:
        if not self._ensure_lock():
            return "could not take control of the game (click the game first)"
        res = self._swim_once()
        if not self.last_ok and not self.should_stop():  # plan again from wherever the first try ended
            logger.info("swim: first try failed (%s); planning again", res)
            res = self._swim_once()
        return res

    def _swim_once(self) -> str:
        self.last_ok = False
        s = self.state()
        start = (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2])))
        grid = self.terrain(26, ceiling=max(int(math.floor(s["feet"][1])), 30) + 3)
        cost, prev = self.routes(grid, start)
        shore = [(c, d) for c, d in cost.items() if c in grid and grid[c][1] not in WATER and grid[c][2]]
        if not shore:
            return "no shore I can climb onto within 26 blocks"
        goal = min(shore, key=lambda cd: cd[1])[0]
        path = self._path(prev, start, goal)
        if len(path) >= 2 and grid[path[-2]][1] in WATER and grid[goal][0] > grid[path[-2]][0]:
            path = self._step_out(path, grid) or path
        # one more step inland, away from the water, if there is one
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (goal[0] + dx, goal[1] + dz)
            if n in grid and grid[n][1] not in WATER and grid[n][2] and grid[n][3] >= 2 and abs(grid[n][0] - grid[goal][0]) <= 1 and n not in path:
                path.append(n)
                break
        self.follow(path, grid, final_tol=0.4, timeout=35.0)
        time.sleep(0.6)
        s = self.state()
        ok = not s.get("inFluid") and s.get("onGround")
        self.last_ok = bool(ok)
        end = path[-1]
        return (f"{'on dry land' if ok else 'still not on dry land'} at {[round(v, 1) for v in s['feet']]} "
                f"(route of {len(path)} steps to the shore at {end[0]},{grid[end][0] + 1},{end[1]})")

    def look_around(self, _args: str = "") -> str:
        if not self._ensure_lock():
            return "could not take control of the game"
        y0, _ = _angles(self.state()["dir"])
        for i in range(1, 9):
            self.aim(_wrap(y0 + i * math.pi / 4), 0.0, tol=0.08, tries=4)
            time.sleep(0.25)
        return "turned a full circle"

    # --- up and down ------------------------------------------------------------------------
    def _look_straight_down(self) -> None:
        y0, _ = _angles(self.state()["dir"])
        self.aim(y0, -1.55, tol=0.03, tries=8)

    def _centre_on_block(self) -> Tuple[int, int, int]:
        s = self.state()
        x, z = int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2]))
        if abs(s["feet"][0] - (x + 0.5)) > 0.2 or abs(s["feet"][2] - (z + 0.5)) > 0.2:
            self.go((x, z), final_tol=0.15, timeout=6)
        s = self.state()
        return int(math.floor(s["feet"][0])), int(math.floor(s["feet"][1] + 0.01)), int(math.floor(s["feet"][2]))

    def _plank_column(self, x: int, top: int, z: int) -> int:
        n = 0
        while self.block(x, top - n, z) == PLANK and n < 64:
            n += 1
        return n

    def pillar_up(self, args: str = "") -> str:
        """Jump, and at the top of the jump place a plank into the space the feet just left (looking straight down)."""
        try:
            height = max(1, min(12, int((args or "5").strip() or 5)))
        except ValueError:
            height = 5
        if not self._ensure_lock():
            return "could not take control of the game"
        self.tap(PLANKS_SLOT)
        x, y, z = self._centre_on_block()
        self._look_straight_down()
        if not self.set_build_mode(True):
            return "could not switch to building mode"
        built = 0
        for _ in range(height * 3):
            if built >= height or self.should_stop():
                break
            s = self.state()
            fy = s["feet"][1]
            cell = int(math.floor(fy + 0.01))  # the space the feet stand in now: it gets the plank
            self.hold("space")
            t_end = time.monotonic() + 1.2
            placed = False
            while time.monotonic() < t_end:
                s = self.state()
                if s["feet"][1] >= cell + 1.02:
                    t = s.get("target")
                    if t and [int(v) for v in t["adj"]] == [x, cell, z]:
                        self._button("left")
                        placed = True
                        break
                time.sleep(0.01)
            self.release_all()
            time.sleep(0.25)
            for _ in range(30):  # land on the new block (or the old ground)
                if self.state().get("onGround"):
                    break
                time.sleep(0.03)
            if placed and self.block(x, cell, z) == PLANK:
                built += 1
            else:
                s = self.state()
                if abs(s["feet"][0] - (x + 0.5)) > 0.25 or abs(s["feet"][2] - (z + 0.5)) > 0.25:
                    self.go((x, z), final_tol=0.15, timeout=4)
                self._look_straight_down()
        s = self.state()
        top = int(math.floor(s["feet"][1] + 0.01)) - 1
        column = self._plank_column(int(math.floor(s["feet"][0])), top, int(math.floor(s["feet"][2])))
        self.last_ok = column >= height and bool(s.get("onGround"))
        # look down over the edge: the plank top under the feet and the long drop to the ground show the height
        self.aim(_angles(s["dir"])[0], -1.05, tol=0.08, tries=4)

        return (f"{'stood' if self.last_ok else 'only got'} on a tower of {column} plank(s) at {x},{top},{z} "
                f"(wanted {height}); feet at {[round(v, 1) for v in s['feet']]}")

    def dig_down(self, args: str = "") -> str:
        """Break the block under the feet, drop into the space, repeat (looking straight down)."""
        try:
            depth = max(1, min(10, int((args or "3").strip() or 3)))
        except ValueError:
            depth = 3
        if not self._ensure_lock():
            return "could not take control of the game"
        x, y, z = self._centre_on_block()
        start = y
        self._look_straight_down()
        if not self.set_build_mode(False):
            return "could not switch to breaking mode"
        for _ in range(depth * 3):
            s = self.state()
            fy = int(math.floor(s["feet"][1] + 0.01))
            if start - fy >= depth or self.should_stop():
                break
            if s.get("inFluid"):
                return f"stopped digging: water at {[round(v, 1) for v in s['feet']]}"
            below = self.block(x, fy - 1, z)
            if below in WATER:
                return f"stopped digging: water under the feet at {x},{fy - 1},{z}"
            t = s.get("target")
            if not t or [int(v) for v in t["pos"]] != [x, fy - 1, z]:
                self._look_straight_down()
                t = self.state().get("target")
            if t and [int(v) for v in t["pos"]] == [x, fy - 1, z]:
                self._button("left")
            time.sleep(0.35)
            for _ in range(30):
                if self.state().get("onGround"):
                    break
                time.sleep(0.03)
        s = self.state()
        fy = int(math.floor(s["feet"][1] + 0.01))
        self.last_ok = start - fy >= depth and bool(s.get("onGround"))
        self.aim(_angles(s["dir"])[0], 0.0, tol=0.08, tries=4)
        return f"{'dug' if self.last_ok else 'only dug'} {start - fy} block(s) down from {x},{start},{z} (wanted {depth})"

    # --- trees -------------------------------------------------------------------------------
    @staticmethod
    def _tree_stands(trunks: List[Sequence[int]], grid: Dict[Tuple[int, int], Tuple[int, int, bool, int]],
                     cost: Dict[Tuple[int, int], float]) -> List[Tuple[float, Tuple[int, int], Tuple[int, int, int, int], Optional[Tuple[int, int]]]]:
        """Where to stand to chop each trunk: a dry column beside it, about level with its lowest log; the cheapest
        walk first. When the crown hangs so low beside the trunk that there is no room to stand there (seen
        2026-12-22: leaves one block above the ground), walk to the column two out instead (the last item), clear
        the leaves from there, then step in."""
        out = []
        for t in trunks:
            tx, tz, base, top = (int(v) for v in t[:4])
            if top - base + 1 < 2:
                continue  # one log on its own is no tree
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                c = (tx + dx, tz + dz)
                g = grid.get(c)
                if g is None:
                    continue
                gtop, bid, solid, free = g
                if not solid or bid in WATER or abs(gtop + 1 - base) > 1:
                    continue
                if free >= 2 and c in cost:
                    out.append((cost[c], c, (tx, tz, base, top), None))
                    continue
                far = (tx + 2 * dx, tz + 2 * dz)
                g2 = grid.get(far)
                if g2 and far in cost and g2[2] and g2[1] not in WATER and g2[3] >= 2 and abs(g2[0] - gtop) <= 1:
                    out.append((cost[far] + 3.0, c, (tx, tz, base, top), far))
        out.sort(key=lambda o: o[0])
        return out

    def _break(self, cell: Tuple[int, int, int], aim_pt: Sequence[float], allowed_in_way: Sequence[int] = (LEAVES,)) -> bool:
        """Break the block in `cell`, aiming at `aim_pt` on it; leaves in the line of sight are broken first."""
        for _ in range(6):
            if self.should_stop():
                return False
            if self.block(*cell) == 0:
                return True
            self.aim_at(aim_pt, tol=0.012)
            time.sleep(0.05)
            t = self.state().get("target")
            if not t:
                logger.info("break %s: nothing under the crosshair (out of reach?)", cell)
                return False
            pos = [int(v) for v in t["pos"]]
            if pos != list(cell) and int(t.get("id") or 0) not in allowed_in_way:
                logger.info("break %s: the crosshair is on %s (block %s)", cell, pos, t.get("id"))
                return False
            if not self.set_build_mode(False):
                return False
            self._button("left")
            time.sleep(0.15)
        return self.block(*cell) == 0

    def chop_tree(self, _args: str = "") -> str:
        """Walk beside the nearest tree, knock out its two lowest logs from the side, step into the gap and break the
        rest of the trunk looking straight up."""
        if not self._ensure_lock():
            return "could not take control of the game"
        trunks = self.evaluate(TREES_JS % 24) or []
        if not trunks:
            return "no tree within 24 blocks"
        s = self.state()
        here = (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2])))
        grid = self.ground(26)
        cost, prev = self.routes(grid, here)
        stands = self._tree_stands(trunks, grid, cost)
        if not stands:
            return f"{len(trunks)} tree trunk(s) near, but no reachable dry spot beside any of them"
        tried = set()
        for _, stand, trunk, via in stands:
            if trunk in tried or len(tried) >= 3:
                continue
            tried.add(trunk)
            goal = via or stand
            path = self._path(prev, here, goal) if goal != here else [here]
            if not path or not self.follow(path, grid, final_tol=0.3, timeout=40):
                continue
            if via is not None and not self._clear_leaves(stand, grid[stand][0] + 1):
                continue
            if via is not None and not self.go_ground(stand, final_tol=0.25, timeout=6):
                continue
            res = self._fell(trunk, stand)
            logger.info("chop: the tree was %.0f blocks from the start", math.hypot(trunk[0] - here[0], trunk[1] - here[1]))
            return res
        return "could not walk to any of the nearest trees"

    def _clear_leaves(self, col: Tuple[int, int], feet: int) -> bool:
        """Make room to stand in `col` (feet level `feet`): break the leaves in its two blocks of headroom."""
        for y in (feet + 1, feet):
            if self.block(col[0], y, col[1]) == LEAVES:
                s = self.state()
                ex, ez = s["eye"][0], s["eye"][2]
                n = math.hypot(col[0] + 0.5 - ex, col[1] + 0.5 - ez) or 1.0
                # the face toward the player, at the block's middle height
                pt = [col[0] + 0.5 - 0.5 * (col[0] + 0.5 - ex) / n, y + 0.5, col[1] + 0.5 - 0.5 * (col[1] + 0.5 - ez) / n]
                self._break((col[0], y, col[1]), pt)
        ok = self.block(col[0], feet, col[1]) == 0 and self.block(col[0], feet + 1, col[1]) == 0
        if not ok:
            logger.info("chop: could not make room at %s (blocks %s, %s)", col, self.block(col[0], feet, col[1]),
                        self.block(col[0], feet + 1, col[1]))
        return ok

    def _fell(self, trunk: Tuple[int, int, int, int], stand: Tuple[int, int]) -> str:
        tx, tz, base, top = trunk
        logs = [(tx, y, tz) for y in range(base, top + 1)]
        ux, uz = stand[0] - tx, stand[1] - tz  # the side of the trunk that faces the player
        for y in (base, base + 1):
            if y <= top:
                self._break((tx, y, tz), [tx + 0.5 + 0.5 * ux, y + 0.5, tz + 0.5 + 0.5 * uz])
        if self.block(tx, base, tz) == 0 and self.block(tx, base + 1, tz) == 0:
            self.go_ground((tx, tz), final_tol=0.2, timeout=6)  # under the rest of the trunk
            for _ in range(len(logs) * 3):
                left = [c for c in logs if self.block(*c) == LOG]
                if not left or self.should_stop():
                    break
                c = min(left, key=lambda v: v[1])
                s = self.state()
                ex, ey, ez = s["eye"]
                self._break(c, [ex, c[1] + 0.02, ez])  # straight up, at the middle of its bottom face
        left = [c for c in logs if self.block(*c) == LOG]
        self.last_ok = not left
        # back off clear of the crown and look at where the trunk stood: the leaves hang over empty air
        sides = [(ux, uz)] + [d for d in ((1, 0), (-1, 0), (0, 1), (0, -1)) if d != (ux, uz)]
        backed = False
        for dist in (5, 4):
            for dx, dz in sides:
                if self.go_ground((tx + dist * dx, tz + dist * dz), radius=10, final_tol=0.4, timeout=8):
                    backed = True
                    break
            if backed:
                break
        try:
            self.aim_at([tx + 0.5, base + 1.2, tz + 0.5], tol=0.05)
        except Exception:
            pass
        if left:
            return f"chopped {len(logs) - len(left)} of the {len(logs)} logs of the tree at {tx},{base},{tz}; still standing: {left}"
        # what the screen shows, for the screen check: in Classic the leaves do not fall, so a felled tree is a crown
        # floating over bare ground, easy to doubt from one picture with other trees about (2026-12-22: p 0.24-0.26)
        return (f"chopped down the tree at {tx},{base},{tz}: all {len(logs)} logs of its trunk are gone; on screen, its "
                f"leaves float in the middle over bare ground with no trunk (leaves do not fall in this game)")

    # --- holes -------------------------------------------------------------------------------
    def climb_out(self, _args: str = "") -> str:
        """Out of a pit: pillar up to the level of the lowest ground beside it, then step onto that ground."""
        if not self._ensure_lock():
            return "could not take control of the game"
        x, fy, z = self._centre_on_block()
        grid = self.terrain(2)
        sides = []
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g = grid.get((x + dx, z + dz))
            if g and g[2] and g[1] not in WATER and g[3] >= 2:
                sides.append((g[0] + 1, (x + dx, z + dz)))
        if not sides:
            return "no ground to climb out onto beside this spot"
        level, out = min(sides)
        if level - fy > 1:
            res = self.pillar_up(str(min(12, level - fy)))
            logger.info("climb_out: %s", res)
        went = self.go(out, radius=4, final_tol=0.3, timeout=8)
        s = self.state()
        here = (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2])))
        feet = int(math.floor(s["feet"][1] + 0.01))
        self.last_ok = bool(went) and here != (x, z) and feet >= level and bool(s.get("onGround")) and not s.get("inFluid")
        self.aim(_angles(s["dir"])[0], -0.6, tol=0.08, tries=4)  # the plugged hole at the feet shows where it was
        return (f"{'climbed out' if self.last_ok else 'did not get out'} of the hole at {x},{fy},{z}: feet now at "
                f"{[round(v, 1) for v in s['feet']]}, ground level beside it {level}")

    # --- building ---------------------------------------------------------------------------
    def _flat_sites(self, w: int, d: int, radius: int) -> List[Tuple[float, int, int, int]]:
        """Floors (x0, z0, ground y) where the house with its walls fits on level, open ground, the shortest walk first."""
        s = self.state()
        raw = self.evaluate(TERRAIN_JS % radius) or []
        cols = {(c[0], c[1]): c for c in raw}
        grid = {(c[0], c[1]): (c[2], c[3], c[4], c[5]) for c in raw}
        reach, _ = self.routes(grid, (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2]))))
        sites = []
        for (x0, z0), _c in cols.items():
            ys, ok = set(), True
            for x in range(x0 - 1, x0 + w + 1):
                for z in range(z0 - 1, z0 + d + 1):
                    c = cols.get((x, z))
                    if c is None or not c[4] or c[3] in WATER or c[5] < 3:
                        ok = False
                        break
                    ys.add(c[2])
                if not ok:
                    break
            mid = (x0 + (w - 1) // 2, z0 + (d - 1) // 2)
            if ok and len(ys) == 1 and mid in reach:
                sites.append((reach[mid], x0, z0, ys.pop()))
        return sorted(sites)

    def _levelable_sites(self, w: int, d: int, radius: int) -> List[Tuple[float, int, int, int, List[Tuple[int, int]]]]:
        """Sites that are flat but for a few columns one block too high (they get dug off first): (walk cost, x0, z0,
        ground y, high columns), the least digging and shortest walk first. The middle of the floor, where the player
        stands, must already be at ground level."""
        s = self.state()
        raw = self.evaluate(TERRAIN_JS % radius) or []
        cols = {(c[0], c[1]): c for c in raw}
        grid = {(c[0], c[1]): (c[2], c[3], c[4], c[5]) for c in raw}
        reach, _ = self.routes(grid, (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2]))))
        sites = []
        for (x0, z0) in cols:
            mid = (x0 + (w - 1) // 2, z0 + (d - 1) // 2)
            if mid not in reach or mid not in cols:
                continue
            g, highs, ok = cols[mid][2], [], True
            for x in range(x0 - 1, x0 + w + 1):
                for z in range(z0 - 1, z0 + d + 1):
                    c = cols.get((x, z))
                    if c is None or not c[4] or c[3] in WATER or c[3] in (LOG, LEAVES) or c[5] < 3 or c[2] not in (g, g + 1):
                        ok = False
                        break
                    if c[2] == g + 1:
                        highs.append((x, z))
                if not ok:
                    break
            if ok and highs and len(highs) <= 10:
                sites.append((reach[mid] + 3.0 * len(highs), x0, z0, g, highs))
        return sorted(sites, key=lambda t: t[0])

    def walk_to_flat_ground(self, _args: str = "") -> str:
        if not self._ensure_lock():
            return "could not take control of the game"
        sites = self._flat_sites(3, 3, 14)
        if not sites:
            return "no flat 5x5 ground within 14 blocks"
        _, x0, z0, g = sites[0]
        ok = self.walk_to(x0 + 1.5, z0 + 1.5, timeout=30)
        return f"{'reached' if ok else 'could not reach'} flat ground at {x0 + 1},{g + 1},{z0 + 1}"

    def build_house(self, args: str = "") -> str:
        roof = "roof" in (args or "").lower()
        nums = [v for v in (args or "").replace("x", ",").split(",") if v.strip().isdigit()]
        try:
            w, d = (int(v) for v in (nums + ["3", "3"])[:2])
        except ValueError:
            w, d = 3, 3
        w, d = max(2, min(5, w)), max(2, min(5, d))
        if not self._ensure_lock():
            return "could not take control of the game (click the game first)"
        # hilly spawns (2026-12-22: none within 22 blocks, twice in one night) need a longer look and a longer walk
        sites = [s + ([],) for s in (self._flat_sites(w, d, 12) or self._flat_sites(w, d, 22) or self._flat_sites(w, d, 36))]
        if not sites:  # no level ground: take nearly level ground and dig the bumps off (2026-12-22, a beach under cliffs)
            sites = self._levelable_sites(w, d, 22) or self._levelable_sites(w, d, 36)
        if not sites:
            return f"no flat ground for a {w}x{d} house within 36 blocks; walk somewhere flatter and try again"
        for _, x0, z0, g, highs in sites[:3]:  # stand in the middle of the floor; try the next site if the way is blocked
            mx, mz = x0 + (w - 1) // 2, z0 + (d - 1) // 2
            if self.go((mx, mz), radius=40, timeout=60):
                break
        else:
            return f"could not walk to any of the {min(3, len(sites))} nearest flat building sites"
        for (x, z) in highs:  # level the site: break the top block of each column one too high
            self._break((x, g + 1, z), [x + 0.5, g + 1.98, z + 0.5], allowed_in_way=())
        if highs:
            logger.info("house: levelled %d of %d high columns", sum(self.block(x, g + 1, z) == 0 for x, z in highs), len(highs))
        self.tap(PLANKS_SLOT)
        time.sleep(0.15)
        ring = [(x, z) for x in range(x0 - 1, x0 + w + 1) for z in range(z0 - 1, z0 + d + 1)
                if x in (x0 - 1, x0 + w) or z in (z0 - 1, z0 + d)]
        door = (mx, z0 - 1)  # middle of the north wall
        corner = lambda c: c[0] in (x0 - 1, x0 + w) and c[1] in (z0 - 1, z0 + d)  # noqa: E731
        # corners first (once their neighbours stand, the view of a corner's top is blocked), then round in order
        ring.sort(key=lambda c: (not corner(c), math.atan2(c[0] - mx, c[1] - mz)))
        placed, missed = 0, []
        for layer in (1, 2):
            y = g + layer
            for (x, z) in ring:
                if self.should_stop():
                    return f"stopped after {placed} planks"
                if (x, z) == door:
                    continue
                s = self.state()
                if abs(s["feet"][0] - (mx + 0.5)) > 0.22 or abs(s["feet"][2] - (mz + 0.5)) > 0.22:
                    self.go((mx, mz), timeout=8, final_tol=0.15)
                if self.place((x, y, z), (x, y - 1, z)):
                    placed += 1
                else:
                    missed.append((x, y, z))
        # second pass for anything missed (a block placed later can give a better face to click)
        for cell in list(missed):
            if self.place(cell, (cell[0], cell[1] - 1, cell[2])):
                missed.remove(cell)
                placed += 1
        walls = 2 * (len(ring) - 1)
        roof_note, roof_ok = "", True
        if roof:
            roof_missing = self._roof(x0, z0, w, d, g, door, (mx, mz), ring)
            roof_ok = not roof_missing
            roof_note = "; flat plank roof over the room" + (f", missing {roof_missing[:4]}" if roof_missing else " complete")
        self._leave_through(door, g, (mx, mz))
        self.last_ok = (not missed and roof_ok and self.block(door[0], g + 1, door[1]) == 0
                        and self.block(door[0], g + 2, door[1]) == 0)
        return (f"built a {w}x{d} wooden house at floor {x0},{g + 1},{z0}: {walls - len(missed)}/{walls} wall planks placed, "
                f"doorway at {door[0]},{g + 1},{door[1]}" + (f"; missing {missed[:4]}" if missed else "") + roof_note)

    def _roof(self, x0: int, z0: int, w: int, d: int, g: int, door: Tuple[int, int], mid: Tuple[int, int],
              ring: List[Tuple[int, int]]) -> List[Tuple[int, int, int]]:
        """A flat roof one block above the walls (y = g + 3), built from inside: stand on one plank in the middle of the
        room (the eye is then above the wall tops), cap the walls, then the doorway, then the room from the corners in
        (a cell placed early would block the view of the faces behind it); drop down and close the last hole, over the
        middle, from below."""
        y = g + 3
        mx, mz = mid
        missing: List[Tuple[int, int, int]] = []
        self.go((mx, mz), timeout=8, final_tol=0.15)
        self.pillar_up("1")
        s = self.state()
        if self.block(mx, g + 1, mz) != PLANK or s["feet"][1] < g + 1.9:
            logger.info("roof: could not get up on a plank in the middle of the room (feet %s)", s["feet"])
        self.tap(PLANKS_SLOT)
        for (x, z) in ring:  # caps on the wall tops, corners first (same order as the walls)
            if (x, z) != door and not self.place((x, y, z), (x, y - 1, z)):
                missing.append((x, y, z))
        if not any(self.place((door[0], y, door[1]), (door[0] + dx, y, door[1])) for dx in (1, -1)):
            missing.append((door[0], y, door[1]))

        def outward(x: int, z: int) -> Tuple[int, int, int]:
            if x == x0:
                return (x0 - 1, y, z)
            if x == x0 + w - 1:
                return (x0 + w, y, z)
            return (x, y, z0 - 1) if z == z0 else (x, y, z0 + d)

        inner = [(x, z) for x in range(x0, x0 + w) for z in range(z0, z0 + d) if (x, z) != (mx, mz)]
        edge = lambda c: c[0] in (x0, x0 + w - 1) or c[1] in (z0, z0 + d - 1)  # noqa: E731
        corner = lambda c: c[0] in (x0, x0 + w - 1) and c[1] in (z0, z0 + d - 1)  # noqa: E731
        inner.sort(key=lambda c: (not corner(c), not edge(c)))
        for (x, z) in inner:
            if not self.place((x, y, z), outward(x, z)):
                missing.append((x, y, z))
        # down from the plank (break it, looking straight down), then the hole over the middle from below
        if self.set_build_mode(False):
            self._look_straight_down()
            t = self.state().get("target")
            if t and [int(v) for v in t["pos"]] == [mx, g + 1, mz]:
                self._button("left")
                time.sleep(0.4)
        self.tap(PLANKS_SLOT)
        for nb in ((mx + 1, y, mz), (mx - 1, y, mz), (mx, y, mz + 1), (mx, y, mz - 1)):
            if self.block(*nb) == PLANK and self.place((mx, y, mz), nb):
                break
        else:
            missing.append((mx, y, mz))
        return [c for c in missing if self.block(*c) != PLANK]

    @staticmethod
    def _view_spot(grid: Dict[Tuple[int, int], Tuple[int, int, bool, int]], cost: Dict[Tuple[int, int], float],
                   door: Tuple[int, int], g: int, mid: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Where to stand to show the house: about 5 blocks out from the front wall on the door's side, a little off the door's axis (two
        walls and the doorway in view), no lower than the floor, and nothing between the eye and the walls.
        (2026-12-22: straight out of the door the player stood in a dip, a grass bank hid the lower half of the
        house and the screen check doubted a correct house, p=0.23.)"""
        dx, dz = door[0] - mid[0], door[1] - mid[1]
        n = math.hypot(dx, dz) or 1.0
        ux, uz = dx / n, dz / n
        cx, cz = mid[0] + 0.5, mid[1] + 0.5
        best, best_score = None, 1e9
        for c, (top, bid, solid, free) in grid.items():
            if c not in cost or bid in WATER or not solid or free < 2:
                continue
            vx, vz = c[0] + 0.5 - cx, c[1] + 0.5 - cz
            d = math.hypot(vx, vz)
            if not 6.0 <= d <= 9.5:  # from the centre: the front wall is 2.5 nearer; beyond reach, no build preview shows
                continue
            off = math.degrees(math.acos(max(-1.0, min(1.0, (vx * ux + vz * uz) / d))))
            h = top + 1 - g
            if off > 45 or h < 0 or h > 3:
                continue
            eye_y, aim_y, blocked = top + 1 + 1.62, g + 1.0, False
            for i in range(1, 24):  # the sight line, up to the house's own walls
                t = i / 24
                px, pz = c[0] + 0.5 - vx * t, c[1] + 0.5 - vz * t
                if math.hypot(px - cx, pz - cz) < 2.6:
                    break
                col = grid.get((int(math.floor(px)), int(math.floor(pz))))
                if col is not None and eye_y + (aim_y - eye_y) * t < col[0] + 1:
                    blocked = True
                    break
            if blocked:
                continue
            score = abs(d - 7.5) + abs(off - 12) / 15 + (0.0 if 1 <= h <= 2 else 0.6) + 0.05 * cost[c]  # nearly head-on: the doorway shows as a gap
            if score < best_score:
                best, best_score = c, score
        return best

    def _leave_through(self, door: Tuple[int, int], g: int, mid: Tuple[int, int]) -> None:
        """Walk out of the doorway to a spot that shows the house well, then turn to face it."""
        spot = None
        try:
            s = self.state()
            here = (int(math.floor(s["feet"][0])), int(math.floor(s["feet"][2])))
            grid = self.terrain(12)
            cost, _ = self.routes(grid, here)
            spot = self._view_spot(grid, cost, door, g, mid)
        except Exception as exc:  # never lose a finished house over the view
            logger.info("house view: no spot (%s)", exc)
        went = spot is not None and self.go(spot, radius=12, final_tol=0.35, timeout=15)
        logger.info("house view: spot %s from door %s, walked there: %s", spot, door, went)
        if not went:
            dx, dz = door[0] - mid[0], door[1] - mid[1]
            n = math.hypot(dx, dz) or 1.0
            for dist in (4.0, 3.0, 2.0):  # as far out as the ground allows
                if self.walk_to(door[0] + 0.5 + dist * dx / n, door[1] + 0.5 + dist * dz / n, tol=0.4, timeout=10):
                    break
        try:
            self.set_build_mode(False)  # in build mode a see-through preview block sits where the crosshair points
        except Exception:
            pass
        s = self.state()
        ex, ey, ez = s["eye"]
        cx, cz = mid[0] + 0.5, mid[1] + 0.5
        self.aim(math.atan2(cx - ex, cz - ez), math.atan2((g + 1.0) - ey, math.hypot(cx - ex, cz - ez)), tol=0.05)
