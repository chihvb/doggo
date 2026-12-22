"""The Minecraft checks run in the game page; here they run in Node against a small fake of the noa engine.

The same scripts were also proved on the real classic.minecraft.net world on 2026-12-22 (house, closed room,
two doorways, low walls, 1x1 room, L-shaped room, house with a roof, swim setup and check)."""

import json
import os
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game_tasks import (DIG_CHECK_JS, DIG_SETUP_JS, GAME_TASKS, HOUSE_CHECK_JS, PIT_CHECK_JS, PIT_SETUP_JS,  # noqa: E402
                        ROOF_CHECK_JS, SWIM_CHECK_JS, SWIM_SETUP_JS, TOWER_CHECK_JS, TREE_CHECK_JS, TREE_SETUP_JS)

FAKE_NOA = r"""
globalThis.window = globalThis;
const world = new Map(), key = (x, y, z) => x + ',' + y + ',' + z;
const solidity = []; for (let i = 0; i < 64; i++) solidity[i] = ![0, 7, 41, 5, 6, 8].includes(i);
globalThis.noa = {
  worldSize: 32, worldHeight: 16, waterLevel: 6, playerEntity: 1,
  registry: { _blockSolidity: solidity },
  getBlock: (x, y, z) => world.get(key(x, y, z)) || 0,
  setBlock: (id, x, y, z) => id ? world.set(key(x, y, z), id) : world.delete(key(x, y, z)),
  entities: {
    pos: [3.5, 7, 3.5], body: { inFluid: false, resting: [0, -1, 0], velocity: [0, 0, 0] },
    getPosition() { return this.pos; }, setPosition(e, x, y, z) { this.pos = [x, y, z]; }, getPhysicsBody() { return this.body; },
  },
};
const G = 4;  // flat stone ground for building
for (let x = 0; x < 32; x++) for (let z = 0; z < 32; z++) for (let y = 0; y <= G; y++) noa.setBlock(2, x, y, z);
const ring = (x0, z0, x1, z1, h) => { for (let x = x0; x <= x1; x++) for (let z = z0; z <= z1; z++)
  if (x === x0 || x === x1 || z === z0 || z === z1) for (let y = G + 1; y <= G + h; y++) noa.setBlock(4, x, y, z); };
const hole = (x, z) => { noa.setBlock(0, x, G + 1, z); noa.setBlock(0, x, G + 2, z); };
"""


def _node(script: str):
    out = subprocess.run(["node", "-e", FAKE_NOA + script], capture_output=True, text=True, timeout=30)
    if out.returncode:
        raise AssertionError(out.stderr[-800:])
    return json.loads(out.stdout.strip().splitlines()[-1])


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class HouseCheckTests(unittest.TestCase):
    def house(self, build: str):
        return _node(build + f"\nconsole.log(JSON.stringify({HOUSE_CHECK_JS.strip()}));")

    def test_verdicts(self):
        cases = {
            "": (False, "no wooden planks"),
            "ring(5, 5, 9, 9, 2); hole(7, 5);": (True, "wooden room 3x3 (9 cells) with a doorway at 7,5,5"),
            "ring(5, 5, 9, 9, 3);": (False, "closed wooden room 3x3 but no doorway"),
            "ring(5, 5, 9, 9, 2); hole(7, 5); hole(7, 9);": (False, "2 openings"),
            "ring(5, 5, 9, 9, 1); noa.setBlock(0, 7, G + 1, 5);": (False, "no room enclosed by wooden walls two blocks high"),
            "ring(5, 5, 7, 7, 2); hole(6, 5);": (False, "only 1 cells inside"),
            "ring(5, 5, 10, 8, 2); hole(5, 6);": (True, "wooden room 4x2"),
        }
        for build, (ok, words) in cases.items():
            with self.subTest(build=build):
                res = self.house(build)
                self.assertEqual(res["ok"], ok, res)
                self.assertIn(words, res["detail"])


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class SwimTests(unittest.TestCase):
    LAKE = r"""
for (let x = 16; x < 32; x++) for (let z = 0; z < 32; z++) {  // a lake: stone bed at 2, water 3..6 (surface = waterLevel)
  for (let y = 3; y <= G + 4; y++) noa.setBlock(0, x, y, z);
  for (let y = 3; y <= 6; y++) noa.setBlock(7, x, y, z);
}
for (let x = 0; x < 16; x++) for (let z = 0; z < 32; z++) { noa.setBlock(2, x, 5, z); noa.setBlock(2, x, 6, z); }  // shore at the surface
"""

    def test_setup_drops_the_player_in_deep_water_near_land_and_the_check_reads_it(self):
        res = _node(self.LAKE + f"""
const setup = {SWIM_SETUP_JS.strip()};
const inWater = {SWIM_CHECK_JS.strip()};
noa.entities.setPosition(1, 10.5, 7, 3.5);
const onLand = {SWIM_CHECK_JS.strip()};
console.log(JSON.stringify({{ setup, inWater, onLand, pos: noa.entities.pos }}));""")
        self.assertTrue(res["setup"]["ok"], res)
        self.assertEqual(res["setup"]["shore"], 5)
        self.assertEqual(res["setup"]["at"], [20, 4.5, 3])
        self.assertEqual(res["setup"]["depth"], 4)
        self.assertFalse(res["inWater"]["ok"], "still in the water")
        self.assertTrue(res["onLand"]["ok"], res["onLand"])

    def test_setup_skips_water_under_an_overhang(self):
        # the nearest deep water (x 20, 5 from land) is roofed by a ledge at 9: the player must go to open water
        res = _node(self.LAKE + f"""
for (let z = 0; z < 32; z++) for (let x = 16; x <= 21; x++) noa.setBlock(2, x, 9, z);
const setup = {SWIM_SETUP_JS.strip()};
console.log(JSON.stringify({{ setup }}));""")
        self.assertTrue(res["setup"]["ok"], res)
        self.assertGreaterEqual(res["setup"]["at"][0], 22, "under the ledge (x 16-21) is not open water")

    def test_swimmers_terrain_scan_sees_water_under_an_overhang(self):
        import minecraft_skills as ms
        res = _node(self.LAKE + f"""
for (let x = 16; x <= 18; x++) for (let z = 0; z < 32; z++) for (let y = 9; y <= 11; y++) noa.setBlock(2, x, y, z);  // a ledge
noa.getPlayerPosition = () => [17.5, 5, 3.5];
const sky = {ms.TERRAIN_JS % 2};
const low = {ms.CEILING_JS.replace("CEIL", "9") % 2};
const col = (rows, x, z) => rows.find(r => r[0] === x && r[1] === z);
for (let y = 7; y <= 8; y++) noa.setBlock(2, 17, y, 3);  // now fill the gap under the ledge in one column: no room
const ms_wall = {ms.CEILING_JS.replace("CEIL", "9") % 2};
console.log(JSON.stringify({{ sky: col(sky, 17, 3), low: col(low, 17, 3), shore: col(low, 15, 3), wall: col(ms_wall, 17, 3) }}));""")
        self.assertEqual(res["sky"][2:4], [11, 2], "from the sky, the ledge looks like land")
        self.assertEqual(res["low"][2:4], [6, 7], "from just above the water, it is water to swim in")
        self.assertEqual(res["shore"][2:4], [6, 2], "the shore at the surface is still the shore")
        self.assertEqual(res["wall"][2:4], [9, 2], "no room to stand or swim anywhere: a wall")
        self.assertLess(res["wall"][5], 2, "too little room to stand on it")

    def test_tower_and_dig_checks(self):
        if not shutil.which("node"):
            self.skipTest("node is not installed")
        res = _node(r"""
const tower = () => (%s);
const out = {};
out.flat = tower();
for (let y = G + 1; y <= G + 5; y++) noa.setBlock(4, 3, y, 3);
noa.entities.pos = [3.5, G + 6, 3.5];
out.five = tower();
noa.setBlock(2, 3, G + 3, 3);  // a stone block in the middle of the stack
out.broken = tower();
noa.entities.pos = [10.5, G + 1, 10.5];
const setup = %s;
const dig = () => (%s);
out.notDug = dig();
for (let y = G; y >= G - 2; y--) noa.setBlock(0, 10, y, 10);
noa.entities.pos = [10.5, G - 2, 10.5];
out.dug = dig();
noa.entities.pos = [30.5, G - 2, 30.5];
out.away = dig();
console.log(JSON.stringify(out));
""" % (TOWER_CHECK_JS, DIG_SETUP_JS, DIG_CHECK_JS))
        self.assertFalse(res["flat"]["ok"])
        self.assertTrue(res["five"]["ok"], res["five"])
        self.assertFalse(res["broken"]["ok"], "only planks count")
        self.assertFalse(res["notDug"]["ok"])
        self.assertTrue(res["dug"]["ok"], res["dug"])
        self.assertEqual(res["dug"]["depth"], 3)
        self.assertFalse(res["away"]["ok"], "outside the remembered area")

    def test_roof(self):
        if not shutil.which("node"):
            self.skipTest("node is not installed")
        res = _node(r"""
ring(5, 5, 9, 9, 2); hole(7, 5);
const roof = () => (%s);
const out = {};
out.noRoof = roof();
for (let x = 5; x <= 9; x++) for (let z = 5; z <= 9; z++) noa.setBlock(4, x, G + 3, z);
out.roofed = roof();
noa.setBlock(0, 7, G + 3, 7);
out.hole = roof();
console.log(JSON.stringify(out));
""" % ROOF_CHECK_JS)
        self.assertFalse(res["noRoof"]["ok"])
        self.assertIn("covers only 0 of 9", res["noRoof"]["detail"])
        self.assertTrue(res["roofed"]["ok"], res["roofed"])
        self.assertFalse(res["hole"]["ok"])
        self.assertIn("open over 7,7", res["hole"]["detail"])

    def test_tree_and_pit(self):
        if not shutil.which("node"):
            self.skipTest("node is not installed")
        res = _node(r"""
for (let y = G + 1; y <= G + 4; y++) noa.setBlock(13, 8, y, 8);       // a tree: 4 logs
for (let x = 7; x <= 9; x++) for (let z = 7; z <= 9; z++) if (x !== 8 || z !== 8) noa.setBlock(14, x, G + 4, z);
noa.setBlock(13, 20, G + 1, 20); noa.setBlock(13, 20, G + 2, 20);     // two logs: a stump, not a tree
noa.entities.pos = [3.5, G + 1, 3.5];
const out = {};
out.setup = %s;
const chop = () => (%s);
out.standing = chop();
noa.setBlock(0, 8, G + 1, 8); noa.setBlock(0, 8, G + 2, 8);
out.half = chop();
noa.setBlock(0, 8, G + 3, 8); noa.setBlock(0, 8, G + 4, 8);
out.felled = chop();
noa.entities.pos = [16.5, G + 1, 16.5];
out.pit = %s;
const pitCheck = () => (%s);
out.inPit = pitCheck();
const P = window.__examPit;
noa.entities.pos = [P.x + 0.5, P.t + 1, P.z + 1.5];
out.out = pitCheck();
noa.entities.pos = [P.x + 0.5, P.t + 1, P.z + 0.5];
out.onPlug = pitCheck();
console.log(JSON.stringify(out));
""" % (TREE_SETUP_JS, TREE_CHECK_JS, PIT_SETUP_JS, PIT_CHECK_JS))
        self.assertTrue(res["setup"]["ok"], res["setup"])
        self.assertIn("1 tree(s)", res["setup"]["detail"], "the stump does not count")
        self.assertFalse(res["standing"]["ok"])
        self.assertFalse(res["half"]["ok"])
        self.assertEqual(res["half"]["left"], 2)
        self.assertTrue(res["felled"]["ok"], res["felled"])
        self.assertTrue(res["pit"]["ok"], res["pit"])
        self.assertFalse(res["inPit"]["ok"], "at the bottom")
        self.assertTrue(res["out"]["ok"], res["out"])
        self.assertFalse(res["onPlug"]["ok"], "standing on top of the filled pit is not out of it")

    def test_tasks_are_well_formed(self):
        ids = [t.id for t in GAME_TASKS]
        self.assertEqual(ids, ["minecraft_house", "minecraft_swim", "minecraft_tower", "minecraft_dig", "minecraft_roof",
                               "minecraft_chop", "minecraft_pit"])
        self.assertIn("doorway", GAME_TASKS[0].goal)
        self.assertTrue(GAME_TASKS[1].setup_js)


if __name__ == "__main__":
    unittest.main()
