"""Game tasks for the exam: Minecraft Classic (classic.minecraft.net) played in the real-time 3D mode.

The exam starts its own Chrome with a throwaway profile and a debugging port, so it can read the game's
state (the page exposes the `noa` voxel engine) to set a task up and to check it: no model judges the result.

Block ids in Minecraft Classic 0.0.23a: 4 = wooden planks, 7 and 41 = water. A new world has no planks,
so every plank found was placed by the agent. Classic has no door block: a doorway is a gap in the wall.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MC_URL = "https://classic.minecraft.net/"
# The same order as the desktop planner's chain; a model out of its daily quota is set aside for 15 minutes.
MANAGER_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-4-helium", "gemini-3.7-flash", "gemma-4-26b-a4b-it")
CDP_PORT = 9231  # not the agent's usual 9222, so a debugging browser the user runs is never touched

# The page answers about 10 s before the world exists: generation then blocks the page, and until it has run every
# block reads as air. Ready = the bottom layer is filled almost everywhere (checked on a 16x16 sample).
_READY_JS = (
    "(() => { try { const W = noa.worldSize || 128; let base = 0, n = 0;"
    " for (let x = 2; x < W; x += 8) for (let z = 2; z < W; z += 8) { n++; if (noa.getBlock(x, 1, z)) base++; }"
    " return !!noa.entities.getPosition(noa.playerEntity) && base >= 0.8 * n; }"
    " catch (e) { return false; } })()"
)

HOUSE_CHECK_JS = r"""
(() => {
  const PLANK = 4, MIN_AREA = 4;
  const reg = noa.registry;
  const solid = (x, y, z) => { const id = noa.getBlock(x, y, z); return id !== 0 && !!reg._blockSolidity[id]; };
  const plank = (x, y, z) => noa.getBlock(x, y, z) === PLANK;
  const W = noa.worldSize || 128, H = noa.worldHeight || 64;
  const planks = [];
  for (let x = 0; x < W; x++) for (let z = 0; z < W; z++) for (let y = 1; y < H; y++) if (plank(x, y, z)) planks.push([x, y, z]);
  if (!planks.length) return { ok: false, detail: "no wooden planks were placed", planks: 0 };
  const levels = [...new Set(planks.map(p => p[1]))].sort((a, b) => a - b);
  let best = null, closed = null, tooSmall = null, leaky = null;
  for (const y0 of levels) {
    const near = planks.filter(p => p[1] === y0 || p[1] === y0 + 1);
    const x0 = Math.min(...near.map(p => p[0])) - 1, x1 = Math.max(...near.map(p => p[0])) + 1;
    const z0 = Math.min(...near.map(p => p[2])) - 1, z1 = Math.max(...near.map(p => p[2])) + 1;
    const nx = x1 - x0 + 1, nz = z1 - z0 + 1;
    // 0 = room for a player (air at feet and head), 1 = wooden wall two blocks high, 2 = anything else
    const T = new Uint8Array(nx * nz);
    const at = (x, z) => (x - x0) * nz + (z - z0);
    for (let x = x0; x <= x1; x++) for (let z = z0; z <= z1; z++) {
      const a = solid(x, y0, z), b = solid(x, y0 + 1, z);
      T[at(x, z)] = (!a && !b) ? 0 : (a && b && (plank(x, y0, z) || plank(x, y0 + 1, z))) ? 1 : 2;
    }
    const N4 = [[1, 0], [-1, 0], [0, 1], [0, -1]];
    const inside = (x, z) => x >= x0 && x <= x1 && z >= z0 && z <= z1;
    const outsideFrom = (blocked) => {  // every non-wall cell reachable from the edge of the area (`blocked`: a Set of cells)
      const seen = new Uint8Array(nx * nz), stack = [];
      for (let x = x0; x <= x1; x++) for (let z = z0; z <= z1; z++)
        if ((x === x0 || x === x1 || z === z0 || z === z1) && T[at(x, z)] !== 1 && !blocked.has(at(x, z))) { seen[at(x, z)] = 1; stack.push([x, z]); }
      while (stack.length) {
        const [x, z] = stack.pop();
        for (const [dx, dz] of N4) {
          const X = x + dx, Z = z + dz;
          if (!inside(X, Z)) continue;
          const i = at(X, Z);
          if (!seen[i] && T[i] !== 1 && !blocked.has(i)) { seen[i] = 1; stack.push([X, Z]); }
        }
      }
      return seen;
    };
    const room = (seen, start, blocked) => {  // the enclosed cells connected to `start`
      const cells = [], stack = [start], got = new Set([at(...start)]);
      while (stack.length) {
        const [x, z] = stack.pop();
        cells.push([x, z]);
        for (const [dx, dz] of N4) {
          const X = x + dx, Z = z + dz, i = at(X, Z);
          if (inside(X, Z) && !seen[i] && T[i] !== 1 && !blocked.has(i) && !got.has(i)) { got.add(i); stack.push([X, Z]); }
        }
      }
      return cells;
    };
    const none = new Set();
    const describe = (cells) => {
      const xs = cells.map(c => c[0]), zs = cells.map(c => c[1]);
      const w = Math.max(...xs) - Math.min(...xs) + 1, d = Math.max(...zs) - Math.min(...zs) + 1;
      return { w, d, x: Math.min(...xs), z: Math.min(...zs), area: cells.length, rect: cells.length === w * d,
               free: cells.filter(c => T[at(...c)] === 0).length };
    };
    const open = outsideFrom(none);
    for (let x = x0; x <= x1; x++) for (let z = z0; z <= z1; z++)
      if (!open[at(x, z)] && T[at(x, z)] !== 1 && !closed) closed = { y: y0, ...describe(room(open, [x, z], none)) };
    const gaps = [];
    for (let x = x0 + 1; x < x1; x++) for (let z = z0 + 1; z < z1; z++) {
      const g = at(x, z);
      if (T[g] !== 0) continue;
      const lineX = T[at(x - 1, z)] === 1 && T[at(x + 1, z)] === 1, lineZ = T[at(x, z - 1)] === 1 && T[at(x, z + 1)] === 1;
      if (!lineX && !lineZ) continue;
      gaps.push(g);
      const seen = outsideFrom(new Set([g]));
      const sides = lineX ? [[x, z - 1], [x, z + 1]] : [[x - 1, z], [x + 1, z]];
      const outer = sides.find(([a, b]) => inside(a, b) && seen[at(a, b)]);
      const inner = sides.find(([a, b]) => inside(a, b) && !seen[at(a, b)] && T[at(a, b)] !== 1);
      if (!outer || !inner) continue;
      const info = { y: y0, door: [x, y0, z], ...describe(room(seen, inner, new Set([g]))) };
      if (info.area < MIN_AREA || info.free < MIN_AREA) { tooSmall = tooSmall || info; continue; }
      if (!best || info.area > best.area) best = info;
    }
    if (!best && !leaky && gaps.length > 1) {  // only closed when several gaps are filled: too many openings
      const seen = outsideFrom(new Set(gaps));
      for (let x = x0; x <= x1 && !leaky; x++) for (let z = z0; z <= z1 && !leaky; z++)
        if (!seen[at(x, z)] && T[at(x, z)] !== 1 && !gaps.includes(at(x, z)) && !closed) leaky = { gaps: gaps.length, ...describe(room(seen, [x, z], new Set(gaps))) };
    }
  }
  if (best) {
    return { ok: best.rect, planks: planks.length, house: best,
      detail: `wooden room ${best.w}x${best.d} (${best.area} cells${best.rect ? "" : ", not a rectangle"}) with a doorway at ${best.door.join(",")}, ${planks.length} planks` };
  }
  if (closed) return { ok: false, planks: planks.length, detail: `a closed wooden room ${closed.w}x${closed.d} but no doorway into it` };
  if (leaky) return { ok: false, planks: planks.length, detail: `a wooden room ${leaky.w}x${leaky.d} with ${leaky.gaps} openings; a house needs exactly one doorway` };
  if (tooSmall) return { ok: false, planks: planks.length, detail: `a room with a doorway, but only ${tooSmall.area} cells inside (need ${MIN_AREA})` };
  return { ok: false, planks: planks.length, detail: `${planks.length} planks placed, but no room enclosed by wooden walls two blocks high` };
})()
"""

SWIM_SETUP_JS = r"""
(() => {
  const W = noa.worldSize || 128, L = noa.waterLevel || 30, reg = noa.registry;
  const isWater = id => id === 7 || id === 41;
  const solid = id => id !== 0 && !!reg._blockSolidity[id];
  const water = new Uint8Array(W * W), land = new Uint8Array(W * W), dist = new Int16Array(W * W).fill(-1);
  const q = [];
  // open water only, with sky above it: "fallen into deep water" means falling in from above. (2026-12-22: water
  // under a cliff overhang or in a flooded cave counted too, and the player started with no air above.)
  const sky = (x, z) => { for (let y = L + 1; y < (noa.worldHeight || 64); y++) if (noa.getBlock(x, y, z) !== 0) return false; return true; };
  for (let x = 0; x < W; x++) for (let z = 0; z < W; z++) {
    const top = noa.getBlock(x, L, z);
    if (isWater(top)) water[x * W + z] = isWater(noa.getBlock(x, L - 3, z)) ? 4 : isWater(noa.getBlock(x, L - 2, z)) ? 3 : isWater(noa.getBlock(x, L - 1, z)) ? 2 : 1;
    // dry ground a swimmer can climb onto: solid at the surface or one above it, air over that
    for (const g of [L, L + 1]) {
      if (solid(noa.getBlock(x, g, z)) && !solid(noa.getBlock(x, g + 1, z)) && !solid(noa.getBlock(x, g + 2, z)) && !isWater(noa.getBlock(x, g + 1, z))) {
        land[x * W + z] = 1; dist[x * W + z] = 0; q.push(x * W + z); break;
      }
    }
  }
  for (let h = 0; h < q.length; h++) {
    const i = q[h], x = Math.floor(i / W), z = i % W;
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const X = x + dx, Z = z + dz;
      if (X < 0 || Z < 0 || X >= W || Z >= W) continue;
      const j = X * W + Z;
      if (dist[j] < 0 && water[j]) { dist[j] = dist[i] + 1; q.push(j); }
    }
  }
  const p = noa.entities.getPosition(noa.playerEntity);
  let pick = null;
  // deepest water first (4 blocks, then 3, then 2), as far from the shore as the band allows
  for (const depth of [4, 3, 2]) {
    for (const [lo, hi] of [[5, 8], [4, 10], [3, 14]]) {
      for (let i = 0; i < W * W; i++) {
        if (water[i] < depth || dist[i] < lo || dist[i] > hi || !sky(Math.floor(i / W), i % W)) continue;
        const x = Math.floor(i / W), z = i % W, d2 = (x - p[0]) ** 2 + (z - p[2]) ** 2;
        if (!pick || d2 < pick.d2) pick = { x, z, d2, shore: dist[i], depth };
      }
      if (pick) break;
    }
    if (pick) break;
  }
  if (!pick) return { ok: false, detail: "no water at least 2 blocks deep near land in this world" };
  const y0 = Math.max(L - pick.depth + 1, L - 1.5);
  noa.entities.setPosition(noa.playerEntity, pick.x + 0.5, y0, pick.z + 0.5);  // (id, x, y, z): an array gives NaN
  const body = noa.entities.getPhysicsBody(noa.playerEntity);
  if (body && body.velocity) { body.velocity[0] = 0; body.velocity[1] = 0; body.velocity[2] = 0; }
  return { ok: true, at: [pick.x, y0, pick.z], shore: pick.shore, depth: pick.depth,
           detail: `in water ${pick.depth} blocks deep, ${pick.shore} blocks from land` };
})()
"""

SWIM_CHECK_JS = r"""
(() => {
  const reg = noa.registry, isWater = id => id === 7 || id === 41;
  const p = noa.entities.getPosition(noa.playerEntity), b = noa.entities.getPhysicsBody(noa.playerEntity);
  const x = Math.floor(p[0]), y = Math.floor(p[1] + 0.001), z = Math.floor(p[2]);
  const feet = noa.getBlock(x, y, z), under = noa.getBlock(x, y - 1, z);
  const onGround = !!(b.resting && b.resting[1] === -1);
  const ok = !b.inFluid && onGround && !isWater(feet) && under !== 0 && !isWater(under) && !!reg._blockSolidity[under];
  return { ok, pos: [x, y, z], detail: `in water: ${!!b.inFluid}, on the ground: ${onGround}, standing on block ${under} at ${x},${y},${z}` };
})()
"""


TOWER_CHECK_JS = r"""
(() => {
  const PLANK = 4;
  const p = noa.entities.getPosition(noa.playerEntity), b = noa.entities.getPhysicsBody(noa.playerEntity);
  const x = Math.floor(p[0]), y = Math.floor(p[1] + 0.001), z = Math.floor(p[2]);
  const onGround = !!(b.resting && b.resting[1] === -1);
  let n = 0;
  while (n < 64 && noa.getBlock(x, y - 1 - n, z) === PLANK) n++;
  const ok = onGround && !b.inFluid && n >= 5;
  return { ok, height: n, detail: `standing on ${n} plank(s) stacked at ${x},${y - 1},${z}; on the ground: ${onGround}` };
})()
"""

# Remember the ground around the start, so the check knows how deep the player went from the surface (not from
# wherever it ended up).
DIG_SETUP_JS = r"""
(() => {
  const p = noa.entities.getPosition(noa.playerEntity);
  const px = Math.floor(p[0]), pz = Math.floor(p[2]);
  const surface = {};
  for (let x = px - 12; x <= px + 12; x++) for (let z = pz - 12; z <= pz + 12; z++) {
    let y = 80; while (y > 0 && noa.getBlock(x, y, z) === 0) y--;
    surface[x + "," + z] = y;
  }
  window.__examSurface = surface;
  return { ok: true, detail: "surface remembered around " + px + "," + pz };
})()
"""

DIG_CHECK_JS = r"""
(() => {
  const p = noa.entities.getPosition(noa.playerEntity), b = noa.entities.getPhysicsBody(noa.playerEntity);
  const x = Math.floor(p[0]), y = Math.floor(p[1] + 0.001), z = Math.floor(p[2]);
  const onGround = !!(b.resting && b.resting[1] === -1);
  const top = (window.__examSurface || {})[x + "," + z];
  if (top === undefined) return { ok: false, detail: "the player left the area around the start" };
  const depth = top + 1 - y;
  const ok = onGround && !b.inFluid && depth >= 3;
  return { ok, depth, detail: `feet ${depth} block(s) below the original ground at ${x},${z}; on the ground: ${onGround}, in water: ${!!b.inFluid}` };
})()
"""


# A house as above, and every cell of its room covered by a solid block 1 to 3 blocks above the walls.
ROOF_CHECK_JS = r"""
(() => {
  const h = """ + HOUSE_CHECK_JS.strip() + r""";
  if (!h.ok) return h;
  const H = h.house, reg = noa.registry;
  let covered = 0;
  const open = [];
  for (let x = H.x; x < H.x + H.w; x++) for (let z = H.z; z < H.z + H.d; z++) {
    let roof = false;
    for (let y = H.y + 2; y <= H.y + 4 && !roof; y++) { const id = noa.getBlock(x, y, z); roof = id !== 0 && !!reg._blockSolidity[id]; }
    if (roof) covered++; else open.push([x, z]);
  }
  const ok = covered === H.area;
  return { ok, planks: h.planks, house: H, detail: h.detail + (ok ? `, with a roof over all ${H.area} cells`
    : `, but the roof covers only ${covered} of ${H.area} cells (open over ${open.slice(0, 4).map(c => c.join(",")).join(" ")})`) };
})()
"""

# Trees: block 13 is a log (bark sides, rings on top), 14 leaves (read from the page's registry, 2026-12-22).
# Remember every trunk of 3+ logs within 24 blocks each way (the square the chop skill searches: it may pick a tree a
# little farther than the nearest when that one is across water); when no tree is near the start, move the player
# onto open ground beside the nearest one.
TREE_SETUP_JS = r"""
(() => {
  const W = noa.worldSize || 128, H = noa.worldHeight || 64, reg = noa.registry, LOG = 13;
  const solid = id => id !== 0 && !!reg._blockSolidity[id];
  const trunks = [];
  for (let x = 0; x < W; x++) for (let z = 0; z < W; z++) for (let y = 1; y < H - 1; y++) {
    if (noa.getBlock(x, y, z) !== LOG || noa.getBlock(x, y - 1, z) === LOG) continue;
    let t = y; while (t + 1 < H && noa.getBlock(x, t + 1, z) === LOG) t++;
    if (t - y + 1 >= 3 && solid(noa.getBlock(x, y - 1, z))) trunks.push([x, z, y, t]);
    y = t;
  }
  if (!trunks.length) return { ok: false, detail: "no tree in this world" };
  const p = noa.entities.getPosition(noa.playerEntity);
  const dist = (t, q) => Math.hypot(t[0] + 0.5 - q[0], t[1] + 0.5 - q[2]);
  trunks.sort((a, b) => dist(a, p) - dist(b, p));
  const near = trunks[0];
  let moved = false;
  if (dist(near, p) > 12) {
    let spot = null;
    for (let r = 4; r <= 7 && !spot; r++) for (let a = 0; a < 16 && !spot; a++) {
      const x = Math.floor(near[0] + 0.5 + r * Math.cos(a * Math.PI / 8)), z = Math.floor(near[1] + 0.5 + r * Math.sin(a * Math.PI / 8));
      if (x < 1 || z < 1 || x >= W - 1 || z >= W - 1) continue;
      let y = H - 1; while (y > 0 && noa.getBlock(x, y, z) === 0) y--;
      const id = noa.getBlock(x, y, z);
      if (solid(id) && id !== 13 && id !== 14 && id !== 7 && id !== 41 && Math.abs(y + 1 - near[2]) <= 1) spot = [x, y + 1, z];
    }
    if (spot) {
      noa.entities.setPosition(noa.playerEntity, spot[0] + 0.5, spot[1], spot[2] + 0.5);
      const body = noa.entities.getPhysicsBody(noa.playerEntity);
      if (body && body.velocity) { body.velocity[0] = 0; body.velocity[1] = 0; body.velocity[2] = 0; }
      moved = true;
    }
  }
  const q = noa.entities.getPosition(noa.playerEntity);
  const qx = Math.floor(q[0]), qz = Math.floor(q[2]);
  window.__examTrees = trunks.filter(t => Math.abs(t[0] - qx) <= 24 && Math.abs(t[1] - qz) <= 24);
  const n = window.__examTrees.length;
  return { ok: n > 0, detail: `${n} tree(s) within 24 blocks, the nearest ${dist(near, q).toFixed(1)} away${moved ? " (moved beside it)" : ""}` };
})()
"""

TREE_CHECK_JS = r"""
(() => {
  const trees = window.__examTrees || [];
  if (!trees.length) return { ok: false, detail: "no trees were recorded at the start" };
  let best = null;
  for (const [x, z, y0, y1] of trees) {
    let left = 0; for (let y = y0; y <= y1; y++) if (noa.getBlock(x, y, z) === 13) left++;
    const n = y1 - y0 + 1;
    if (!best || left / n < best.left / best.n) best = { x, z, y0, n, left };
  }
  const b = noa.entities.getPhysicsBody(noa.playerEntity);
  const ok = best.left === 0 && !b.inFluid;
  return { ok, left: best.left, detail: best.left === 0
    ? `the tree at ${best.x},${best.y0},${best.z} is chopped down: all ${best.n} logs of its trunk are gone`
    : `the most chopped tree (${best.x},${best.y0},${best.z}) still has ${best.left} of its ${best.n} logs` };
})()
"""

# A narrow pit 4 blocks deep in flat, dry, solid ground near the start, with the player at the bottom.
PIT_SETUP_JS = r"""
(() => {
  const W = noa.worldSize || 128, H = noa.worldHeight || 64, reg = noa.registry;
  const solid = id => id !== 0 && !!reg._blockSolidity[id] && id !== 13 && id !== 14;
  const top = (x, z) => { let y = H - 1; while (y > 0 && noa.getBlock(x, y, z) === 0) y--; return y; };
  const p = noa.entities.getPosition(noa.playerEntity);
  const px = Math.floor(p[0]), pz = Math.floor(p[2]);
  let pick = null;
  for (let r = 0; r <= 20 && !pick; r++) for (let dx = -r; dx <= r && !pick; dx++) for (let dz = -r; dz <= r && !pick; dz++) {
    if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
    const x = px + dx, z = pz + dz;
    if (x < 3 || z < 3 || x >= W - 3 || z >= W - 3) continue;
    const t = top(x, z);
    let good = t >= 4;
    for (let a = -2; a <= 2 && good; a++) for (let b = -2; b <= 2 && good; b++) {
      if (top(x + a, z + b) !== t) good = false;
      for (let k = 0; k <= 4 && good; k++) if (!solid(noa.getBlock(x + a, t - k, z + b))) good = false;
    }
    if (good) pick = { x, z, t };
  }
  if (!pick) return { ok: false, detail: "no flat dry ground for a pit near the start" };
  for (let k = 0; k < 4; k++) noa.setBlock(0, pick.x, pick.t - k, pick.z);
  noa.entities.setPosition(noa.playerEntity, pick.x + 0.5, pick.t - 3, pick.z + 0.5);
  const body = noa.entities.getPhysicsBody(noa.playerEntity);
  if (body && body.velocity) { body.velocity[0] = 0; body.velocity[1] = 0; body.velocity[2] = 0; }
  window.__examPit = pick;
  return { ok: true, detail: `at the bottom of a pit 4 blocks deep at ${pick.x},${pick.t - 3},${pick.z}` };
})()
"""

PIT_CHECK_JS = r"""
(() => {
  const pit = window.__examPit;
  if (!pit) return { ok: false, detail: "no pit was set up" };
  const p = noa.entities.getPosition(noa.playerEntity), b = noa.entities.getPhysicsBody(noa.playerEntity);
  const x = Math.floor(p[0]), y = Math.floor(p[1] + 0.001), z = Math.floor(p[2]);
  const onGround = !!(b.resting && b.resting[1] === -1);
  const inPit = x === pit.x && z === pit.z;
  const ok = onGround && !b.inFluid && !inPit && y >= pit.t + 1;
  return { ok, detail: `feet at ${x},${y},${z}, ground level ${pit.t + 1}; ${inPit ? "still in the pit column" : "out of the pit column"}; on the ground: ${onGround}` };
})()
"""


@dataclass
class GameTask:
    id: str
    category: str
    goal: str
    minutes: float  # time the agent gets
    check_js: str
    setup_js: str = ""


GAME_TASKS = [
    GameTask(
        "minecraft_house", "game",
        "In Minecraft Classic (open in the browser), build a simple house out of wooden planks: walls at least 2 blocks high "
        "that enclose a rectangle with room inside (at least 2x2), and a door. Classic has no door block, so the door is a "
        "doorway: a gap in one wall, 1 block wide and 2 blocks high. Build it on flat ground.",
        8.0, HOUSE_CHECK_JS,
    ),
    GameTask(
        "minecraft_swim", "game",
        "In Minecraft Classic (open in the browser), you have fallen into deep water. Swim back to land and stand on dry ground.",
        2.5, SWIM_CHECK_JS, SWIM_SETUP_JS,
    ),
    GameTask(
        "minecraft_tower", "game",
        "In Minecraft Classic (open in the browser), build a tower of wooden planks at least 5 blocks tall and end up "
        "standing on top of it.",
        3.0, TOWER_CHECK_JS,
    ),
    GameTask(
        "minecraft_dig", "game",
        "In Minecraft Classic (open in the browser), dig a hole straight down at least 3 blocks deep and stand at the "
        "bottom of it.",
        2.5, DIG_CHECK_JS, DIG_SETUP_JS,
    ),
    GameTask(
        "minecraft_roof", "game",
        "In Minecraft Classic (open in the browser), build a simple house out of wooden planks with a roof: walls at least "
        "2 blocks high that enclose a room (at least 2x2), a doorway (a gap in one wall, 1 block wide and 2 blocks high), "
        "and a flat roof of planks covering the whole room. Build it on flat ground.",
        8.0, ROOF_CHECK_JS,
    ),
    GameTask(
        "minecraft_chop", "game",
        "In Minecraft Classic (open in the browser), chop down the nearest tree: break every log of its trunk "
        "(the leaves may stay).",
        3.0, TREE_CHECK_JS, TREE_SETUP_JS,
    ),
    GameTask(
        "minecraft_pit", "game",
        "In Minecraft Classic (open in the browser), you are at the bottom of a narrow pit 4 blocks deep. Get out of it "
        "and stand on the ground outside the pit.",
        3.0, PIT_CHECK_JS, PIT_SETUP_JS,
    ),
]


class GameBrowser:
    """A Chrome window that belongs to the exam: its own profile folder, its own debugging port, closed afterwards."""

    def __init__(self, profile_dir: Path, port: int = CDP_PORT) -> None:
        self.profile_dir = Path(profile_dir)
        self.port = port
        self.proc: Optional[subprocess.Popen] = None
        self._ws: Any = None  # one connection kept open: a skill reads the game ~20 times a second

    @staticmethod
    def _chrome() -> str:
        for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                     os.environ.get("LOCALAPPDATA", "")):
            exe = Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe"
            if exe.is_file():
                return str(exe)
        return ""

    def _page(self) -> Optional[Dict[str, Any]]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=1.0) as r:
                pages = [t for t in json.loads(r.read().decode()) if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
        except Exception:
            return None
        return next((t for t in pages if "minecraft" in (t.get("url") or "")), pages[0] if pages else None)

    def open(self, url: str = MC_URL, timeout: float = 60.0) -> Tuple[bool, str]:
        exe = self._chrome()
        if not exe:
            return False, "Chrome is not installed"
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._kill_profile_browsers()  # a run that was cut short can leave its window behind
        self._mark_clean_exit()
        self.proc = subprocess.Popen([
            exe, f"--remote-debugging-port={self.port}", f"--user-data-dir={self.profile_dir}", "--no-first-run",
            "--no-default-browser-check", "--disable-features=Translate", "--start-maximized", "--new-window",
            "--hide-crash-restore-bubble", "--disable-session-crashed-bubble", url,
        ])
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._page() is not None:
                try:
                    if self.eval(_READY_JS, timeout=20.0):
                        time.sleep(2.0)  # the player drops onto the new ground
                        return True, "game loaded"
                except Exception:
                    pass  # the page is busy generating the world
            time.sleep(0.5)
        return False, f"the game did not load within {timeout:.0f}s"

    def eval(self, expression: str, timeout: float = 10.0) -> Any:
        from browser_dom import _LocalCDPWebSocket

        params = {"expression": expression, "returnByValue": True, "awaitPromise": True}
        res = None
        if self._ws is not None:
            try:
                self._ws._sock.settimeout(timeout)
                res = self._ws.call("Runtime.evaluate", params)
            except Exception:
                self._drop_ws()
        if res is None:
            page = self._page()
            if page is None:
                raise RuntimeError("the exam browser is not reachable")
            self._ws = _LocalCDPWebSocket(page["webSocketDebuggerUrl"], timeout=timeout)
            try:
                res = self._ws.call("Runtime.evaluate", params)
            except Exception:
                self._drop_ws()
                raise
        if res.get("exceptionDetails"):
            raise RuntimeError(res["exceptionDetails"].get("text", "JS exception"))
        return res.get("result", {}).get("value")

    def screenshot(self, path: Path) -> bool:
        """What the page shows (a WebGL canvas cannot be read back with toDataURL)."""
        import base64

        from browser_dom import _LocalCDPWebSocket

        page = self._page()
        if page is None:
            return False
        with _LocalCDPWebSocket(page["webSocketDebuggerUrl"], timeout=10.0) as ws:
            data = ws.call("Page.captureScreenshot", {"format": "jpeg", "quality": 70}).get("data", "")
        if data:
            Path(path).write_bytes(base64.b64decode(data))
        return bool(data)

    def _drop_ws(self) -> None:
        try:
            if self._ws is not None:
                self._ws.close()
        except Exception:
            pass
        self._ws = None

    def _profile_browsers(self) -> List[Any]:
        """Chrome processes started with this exam's own profile folder (and so started by the exam)."""
        try:
            import psutil
        except ImportError:
            return []
        key = f"--user-data-dir={self.profile_dir}".lower()
        found = []
        for p in psutil.process_iter(["name", "cmdline"]):
            try:
                if (p.info["name"] or "").lower() == "chrome.exe" and key in " ".join(p.info["cmdline"] or []).lower():
                    found.append(p)
            except Exception:
                continue
        return found

    def _kill_profile_browsers(self) -> None:
        procs = self._profile_browsers()
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass
        if procs:
            time.sleep(1.0)

    def _mark_clean_exit(self) -> None:
        """A killed Chrome remembers the crash and shows a "Restore pages?" bubble, which takes the game's clicks."""
        pref = self.profile_dir / "Default" / "Preferences"
        try:
            data = json.loads(pref.read_text(encoding="utf-8"))
            prof = data.setdefault("profile", {})
            prof["exit_type"], prof["exited_cleanly"] = "Normal", True
            pref.write_text(json.dumps(data), encoding="utf-8")
        except Exception:
            pass

    def close(self) -> None:
        self._drop_ws()
        try:  # a graceful close, so Chrome does not think it crashed
            import urllib.request

            from browser_dom import _LocalCDPWebSocket

            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/version", timeout=2) as r:
                ws_url = json.loads(r.read().decode("utf-8"))["webSocketDebuggerUrl"]
            with _LocalCDPWebSocket(ws_url, timeout=2.0) as ws:
                try:
                    ws.call("Browser.close")
                except Exception:
                    pass
            for _ in range(20):
                if not self._profile_browsers():
                    break
                time.sleep(0.2)
        except Exception:
            pass
        self._kill_profile_browsers()
        if self.proc is None:
            return
        try:
            import psutil

            root = psutil.Process(self.proc.pid)
            for p in root.children(recursive=True) + [root]:
                try:
                    p.terminate()
                except psutil.Error:
                    pass
        except Exception as exc:
            logger.debug("Exam browser close: %s", exc)
        self.proc = None


def _engage_game(bridge: Any, gb: "GameBrowser") -> bool:
    """Click the game once, as a person does, so it captures the mouse (pointer lock); without it, turning does nothing."""
    from win_input import default_sender

    for _ in range(3):
        if gb.eval("document.pointerLockElement !== null"):
            return True
        rect = bridge.get_foreground_window_rect()
        if not rect or len(rect) != 4 or default_sender is None:
            return False
        default_sender.click_mouse(int((rect[0] + rect[2]) / 2), int(rect[1] + (rect[3] - rect[1]) * 0.55))
        time.sleep(0.8)
    return bool(gb.eval("document.pointerLockElement !== null"))


async def _drive(controller: Any, goal: str, minutes: float, stop_check: Callable[[], bool], human_guard: Any = None) -> Dict[str, Any]:
    controller.start(goal, mode="realtime_3d", max_minutes=minutes)
    while controller.is_running:
        if stop_check():
            return controller.stop("Stopped by the exam")
        await asyncio.sleep(0.5)
    # The game loop ends by itself on a takeover: that is the person stepping in, not the agent finishing.
    if human_guard is not None and getattr(human_guard, "takeover_active", False):
        return controller.stop("Stopped: you took over")
    return controller.stop("Finished")


_PLAYS_RE = re.compile(
    r"\b(?:play|build|chop|dig|swim|climb|mine|explore|walk|house|hut|shelter|tree|tower|roof|wall|survive|game|classic|joue|jouer|"
    r"construis|construire|maison)\b", re.I)
# Minecraft as a topic, not as the game to play.
_TOPIC_RE = re.compile(
    r"\b(?:youtube|videos?|watch|search|google|wiki|read|write|essay|download|install|buy|paint|draw|picture|image|wallpaper|songs?|"
    r"server|price|tutorial|notepad|word|excel)\b", re.I)


def is_minecraft_goal(goal: str) -> bool:
    """Is this a request to play Minecraft Classic (not to look something up about it)?"""
    g = goal or ""
    return "minecraft" in g.lower() and bool(_PLAYS_RE.search(g)) and not _TOPIC_RE.search(g)


class PlaySession:
    """Minecraft Classic for tasks given in the launcher: the agent's own game window, as in the exam.

    The skills read the game from the page (position, the blocks around, where the crosshair points) and act with
    the real mouse and keys. That needs the page's debugging port, which the user's own Chrome does not have, so the
    game runs in a Chrome window of its own (its own profile and port). It stays open after a task, so the user sees
    what was built and the next task goes on in the same world; it closes when the agent exits.
    (2026-12-22: from the launcher the game ran in the user's Chrome with no skills, and the agent only wandered.)"""

    PROFILE = Path(__file__).resolve().parent / "memory" / "minecraft_window"

    def __init__(self, bridge: Any, human_guard: Any = None, hands_off: Optional[Callable[[], bool]] = None) -> None:
        self.bridge = bridge
        self.human_guard = human_guard
        # Asked by a running skill many times a second: True when the task was stopped or paused.
        self.hands_off = hands_off or (lambda: False)
        self.gb: Optional[GameBrowser] = None
        self.skills: Any = None

    def alive(self) -> bool:
        try:
            return self.gb is not None and bool(self.gb.eval("!!(window.noa && noa.playerEntity)", timeout=3.0))
        except Exception:
            return False

    def ensure(self) -> Tuple[bool, str]:
        """Open the game window (or keep the one that is open), bring it to the front and give it the mouse."""
        from minecraft_skills import ClassicSkills
        from win_input import default_sender

        fresh = not self.alive()
        if fresh:
            self.close()
            self.gb = GameBrowser(self.PROFILE)
            ok, why = self.gb.open()
            if not ok:  # a slow load happens now and then; a fresh window usually loads
                self.gb.close()
                ok, why2 = self.gb.open()
                why = why if ok else f"{why}; again on a second try: {why2}"
            if not ok:
                self.close()
                return False, f"could not open Minecraft Classic: {why}"
            gb = self.gb
            self.skills = ClassicSkills(
                gb.eval, default_sender, engage=self.engage,
                should_stop=lambda: self.hands_off() or bool(getattr(self.human_guard, "takeover_active", False)),
            )
        engaged = self.engage()
        return True, ("opened Minecraft Classic in the agent's own game window" if fresh else "the game window is open") + (
            "" if engaged else " (the game did not take the mouse yet)")

    def engage(self) -> bool:
        """Bring the game to the front and let it take the mouse (the user may have used another window meanwhile)."""
        from win_bridge import _focus_window_hwnd, _get_foreground_hwnd, list_open_windows

        if self.gb is None:
            return False
        # by process, not by title: the user may have a Minecraft tab of their own
        pid = getattr(self.gb.proc, "pid", 0)
        win = next((w for w in list_open_windows() if w.pid == pid), None)
        if win is None:
            return False
        if _get_foreground_hwnd() != win.hwnd:
            if not _focus_window_hwnd(win.hwnd, win.title)[0]:
                return False  # never click for the game in someone else's window
            time.sleep(0.5)
        return _engage_game(self.bridge, self.gb)

    def close(self) -> None:
        if self.gb is not None:
            try:
                self.gb.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("game window close: %s", exc)
        self.gb, self.skills = None, None


def run_game_task(task: GameTask, folder: Path, bridge: Any, cfg: Any, human_guard: Any, stop_check: Callable[[], bool]) -> Dict[str, Any]:
    """Open the game, set the task up, let the real-time agent play, then read the result from the game itself."""
    from decision2_client import Decision2Client
    from interface_mapper import InterfaceMapper
    from motor_controller import ContinuousMotorDaemon
    from realtime_loop import RealtimeAutonomousController
    from win_bridge import WindowsBridge

    out: Dict[str, Any] = {"passed": False, "claimed_done": False, "end_reason": "error", "reason": "", "check": "", "steps": 0}
    gb = GameBrowser(folder / "browser_profile")
    try:
        ok, why = gb.open()
        if not ok:  # a slow load happens now and then (2026-12-22: one in five); a fresh window usually loads
            gb.close()
            ok, why2 = gb.open()
            why = why if ok else f"{why}; again on a second try: {why2}"
        if not ok:
            out["reason"] = why
            return out
        if task.setup_js:
            setup = gb.eval(task.setup_js) or {}
            if not setup.get("ok"):
                out["reason"] = f"setup failed: {setup.get('detail')}"
                return out
            out["setup"] = setup.get("detail", "")
        time.sleep(1.0)
        WindowsBridge._focus_window("Minecraft Classic", [])
        time.sleep(0.5)
        _engage_game(bridge, gb)
        from minecraft_skills import ClassicSkills
        from win_input import default_sender

        skills = ClassicSkills(
            gb.eval, default_sender, engage=lambda: _engage_game(bridge, gb),
            should_stop=lambda: stop_check() or bool(getattr(human_guard, "takeover_active", False)),
        )
        controller = RealtimeAutonomousController(
            bridge=bridge, decision2=Decision2Client(api_key=cfg.api_key, model=cfg.decision2_model,
                                                     api_keys=list(getattr(cfg, "api_keys", ()) or ())),
            motor=ContinuousMotorDaemon(human_guard=human_guard), human_guard=human_guard, interface_mapper=InterfaceMapper(),
            manager_models=MANAGER_MODELS, game_skills=skills, manager_api_keys=tuple(getattr(cfg, "api_keys", ()) or ()),
        )
        summary = asyncio.run(_drive(controller, task.goal, task.minutes, stop_check, human_guard))
        time.sleep(1.5)  # let the player settle before the game is read
        res = gb.eval(task.check_js, timeout=15.0) or {}
        done = any(str(m).startswith("DONE") for m in summary.get("milestones", []))
        out.update(
            passed=bool(res.get("ok")), check=str(res.get("detail", ""))[:300], claimed_done=done, steps=int(summary.get("ticks", 0)),
            end_reason="done" if done else ("cancelled" if summary.get("reason", "").startswith("Stopped") else "max_steps"),
            reason=f"{summary.get('manager_cycles', 0)} planner cycles; last sub-goal: {str(summary.get('current_subgoal', ''))[:120]}",
            milestones=list(summary.get("milestones", []))[-8:],
        )
        try:
            gb.screenshot(folder / "final.jpg")
        except Exception as exc:
            logger.debug("Final screenshot failed: %s", exc)
        return out
    except Exception as exc:
        out["reason"] = f"{type(exc).__name__}: {exc}"
        return out
    finally:
        gb.close()
