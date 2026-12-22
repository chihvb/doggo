"""Minecraft skills against a small fake game: aiming converges, sites are flat, the house ring leaves one doorway."""

import math
import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import minecraft_skills as ms  # noqa: E402


class FakeGame:
    """Camera with an unknown mouse scale and inverted pitch, a flat world with a pond, a player at (10.5, 5, 10.5)."""

    def __init__(self, counts_per_rad=-420.0, pitch_counts_per_rad=380.0):
        self.yaw, self.pitch = 0.3, 0.1
        self.cy, self.cp = counts_per_rad, pitch_counts_per_rad
        self.feet = [10.5, 5.0, 10.5]
        self.ground = {(x, z): 4 for x in range(0, 40) for z in range(0, 40)}  # top block y = 4
        self.water = {(x, z) for x in range(20, 30) for z in range(0, 40)}
        self.tree = {(5, 5)}

    def move(self, dx, dy):
        self.yaw += dx / self.cy
        self.pitch = max(-1.5, min(1.5, self.pitch + dy / self.cp))

    def evaluate(self, js):
        if js == ms.STATE_JS:
            d = [math.sin(self.yaw) * math.cos(self.pitch), math.sin(self.pitch), math.cos(self.yaw) * math.cos(self.pitch)]
            eye = [self.feet[0], self.feet[1] + 1.62, self.feet[2]]
            return {"eye": eye, "feet": list(self.feet), "dir": d, "inFluid": False, "onGround": True, "vel": [0, 0, 0],
                    "lock": True, "reach": 6, "target": None}
        if js.startswith("((R) =>"):
            R = int(js.rsplit("(", 1)[1].rstrip(")"))
            cx, cz = int(self.feet[0]), int(self.feet[2])
            cols = []
            for x in range(cx - R, cx + R + 1):
                for z in range(cz - R, cz + R + 1):
                    if (x, z) not in self.ground:
                        continue
                    if (x, z) in self.water:
                        cols.append([x, z, 4, 7, False, 3])
                    else:
                        cols.append([x, z, 4, 1, True, 1 if (x, z) in self.tree else 3])
            return cols
        if js.startswith("noa.getBlock"):
            return 0
        raise AssertionError(js)


def skills(game):
    sk = ms.ClassicSkills(game.evaluate, MagicMock())
    sk._move_mouse = game.move
    return sk


class AimTests(unittest.TestCase):
    def test_aim_learns_the_mouse_scale_and_sign_and_converges(self):
        g = FakeGame()
        sk = skills(g)
        self.assertTrue(sk.aim(-2.0, -0.6, tol=0.01))
        y, p = ms._angles(g.evaluate(ms.STATE_JS)["dir"])
        self.assertLess(abs(ms._wrap(y + 2.0)), 0.01)
        self.assertLess(abs(p + 0.6), 0.01)
        self.assertLess(sk.k_yaw, 0, "learned the inverted sign")


class SiteTests(unittest.TestCase):
    def test_flat_sites_avoid_water_and_trees_and_come_nearest_first(self):
        g = FakeGame()
        sk = skills(g)
        sites = sk._flat_sites(3, 3, 12)
        self.assertTrue(sites)
        dist, x0, z0, gy = sites[0]
        self.assertEqual(gy, 4)
        for x in range(x0 - 1, x0 + 4):
            for z in range(z0 - 1, z0 + 4):
                self.assertNotIn((x, z), g.water)
                self.assertNotIn((x, z), g.tree)
        self.assertLess(dist, 1.5)


class RouteTests(unittest.TestCase):
    def test_swimmers_climb_out_at_a_low_shore_not_at_a_cliff(self):
        sk = ms.ClassicSkills(lambda js: None, MagicMock())
        grid = {}
        for x in range(0, 12):
            for z in range(0, 3):
                grid[(x, z)] = (30, 7, False, 3)  # water, surface at 30
        for z in range(0, 3):
            grid[(12, z)] = (33, 1, True, 3)  # a cliff 3 blocks above the water to the east
        for x in range(0, 12):
            grid[(x, 3)] = (35, 1, True, 3)  # a high bank to the south
        grid[(0, 3)] = (30, 1, True, 3)  # one low spot: level with the surface
        cost, prev = sk.routes(grid, (6, 1))
        self.assertNotIn((12, 1), cost, "nobody climbs a 3-block cliff out of the water")
        self.assertIn((0, 3), cost)
        self.assertNotIn((5, 3), cost, "a bank two above the surface is out of reach")
        self.assertEqual(sk._path(prev, (6, 1), (0, 3))[-1], (0, 3))

    def test_land_routes_take_one_block_steps_only(self):
        sk = ms.ClassicSkills(lambda js: None, MagicMock())
        grid = {(x, 0): (10 + (2 if x >= 3 else 0), 1, True, 3) for x in range(6)}  # a 2-block wall at x=3
        grid.update({(x, 1): (10, 1, True, 3) for x in range(3)})
        grid.update({(x, 1): (11 + (1 if x >= 4 else 0), 1, True, 3) for x in range(3, 6)})  # steps of one beside it
        cost, prev = sk.routes(grid, (0, 0))
        path = sk._path(prev, (0, 0), (5, 0))
        self.assertTrue(path)
        self.assertIn((3, 1), path, "goes round by the steps")


class HouseTests(unittest.TestCase):
    def test_house_places_two_rings_with_one_doorway(self):
        g = FakeGame()
        sk = skills(g)
        placed = []
        sk.walk_to = lambda *a, **k: True
        sk.go = lambda *a, **k: True
        sk.tap = lambda *a, **k: None
        sk._leave_through = lambda *a, **k: None
        sk.place = lambda cell, support: placed.append(cell) or True
        msg = sk.build_house("3,3")
        self.assertIn("30/30 wall planks placed", msg)
        self.assertEqual(len(placed), 30)
        self.assertEqual(len(set(placed)), 30)
        for (x, y, z) in placed:
            self.assertIn(y, (5, 6))
        layer = {(x, z) for (x, y, z) in placed if y == 5}
        self.assertEqual(len(layer), 15, "16 ring cells less the doorway")
        self.assertTrue(all(y == 5 for (x, y, z) in placed[:15]), "the bottom layer goes first")
        xs, zs = {x for x, _, _ in placed}, {z for _, _, z in placed}
        corners = {(x, z) for x in (min(xs), max(xs)) for z in (min(zs), max(zs))}
        self.assertEqual({(x, z) for x, _, z in placed[:4]}, corners, "corners first")


if __name__ == "__main__":
    unittest.main()


class FallbackSkillTests(unittest.TestCase):
    def test_decision_model_picks_skills_when_the_manager_is_down_but_never_loops_one(self):
        import types
        import realtime_loop as rl
        picks = []
        d2 = MagicMock()
        d2.select_learned_skill.side_effect = lambda jpeg, goal, title, opts: (("build_house" if "build_house" in opts else None), 0.8, 1.0)
        obj = types.SimpleNamespace(game_skills=ms.ClassicSkills, decision2=d2, _skill_log=[],
                                    memory=types.SimpleNamespace(goal="build a wooden house"), _emit=lambda m: None)
        for _ in range(4):
            picks.append(rl.RealtimeAutonomousController._fallback_skill_sync(obj, b"jpeg"))
        self.assertEqual(picks, ["build_house", "build_house", None, None])


class SkillDoneTests(unittest.TestCase):
    def test_a_successful_skill_ends_the_task_when_the_screen_agrees_and_the_manager_is_down(self):
        import asyncio
        import types
        import realtime_loop as rl
        skills = MagicMock()
        skills.run.return_value = "built a 3x3 wooden house"
        skills.last_ok = True
        d2 = MagicMock()
        d2.verify_mark_done.return_value = (True, 0.9, 3.0, 1.0)
        stop = asyncio.Event()
        obj = types.SimpleNamespace(game_skills=skills, decision2=d2, _skill_log=[], _manager_down=True, _stop_event=stop,
                                    memory=types.SimpleNamespace(goal="build a house", recent_actions=[], milestones=[]),
                                    motor=MagicMock(), _emit=lambda m: None, _fast_grab_frame=lambda w, q: (b"j", None),
                                    _skill_running=False, _last_manager_at=5.0, _force_manager=False)
        asyncio.run(rl.RealtimeAutonomousController._run_skill(obj, "build_house", ""))
        self.assertTrue(stop.is_set())
        self.assertTrue(any(m.startswith("DONE") for m in obj.memory.milestones))
        stop.clear()
        obj.memory.milestones.clear()
        d2.verify_mark_done.return_value = (False, 0.2, 1.0, 1.0)
        asyncio.run(rl.RealtimeAutonomousController._run_skill(obj, "build_house", ""))
        self.assertFalse(stop.is_set(), "the screen check says no: keep going")
        obj.memory.milestones.clear()
        d2.verify_mark_done.return_value = (False, 0.31, 1.67, 1.0)  # a correct house seen well, scored live
        asyncio.run(rl.RealtimeAutonomousController._run_skill(obj, "build_house", ""))
        self.assertTrue(stop.is_set(), "unsure but not contradicting, after the game confirmed it: done")
        stop.clear()
        obj.memory.milestones.clear()
        skills.last_ok = False
        d2.verify_mark_done.reset_mock()
        asyncio.run(rl.RealtimeAutonomousController._run_skill(obj, "build_house", ""))
        self.assertFalse(stop.is_set(), "a skill that missed its goal is never taken as done")
        d2.verify_mark_done.assert_not_called()


class HouseViewTests(unittest.TestCase):
    def test_view_spot_avoids_a_dip_and_stands_off_the_door_axis(self):
        import math
        from minecraft_skills import ClassicSkills
        g = 36  # floor: walls at y 36 and 37, ground blocks at y 35
        grid = {(x, z): (35, 2, True, 10) for x in range(-12, 13) for z in range(-12, 13)}
        for z in range(-8, -2):  # a dip straight out of the door, like the one seen live
            grid[(0, z)] = (33, 2, True, 10)
        cost = {c: 1.0 for c in grid}
        spot = ClassicSkills._view_spot(grid, cost, door=(0, -2), g=g, mid=(0, 0))
        self.assertIsNotNone(spot)
        self.assertNotEqual(spot[0], 0, "not in the dip on the door's axis")
        vx, vz = spot[0] + 0.5 - 0.5, spot[1] + 0.5 - 0.5
        d = math.hypot(vx, vz)
        self.assertTrue(6.0 <= d <= 9.5, d)
        self.assertLess(vz, 0, "on the door's side")
        self.assertGreaterEqual(grid[spot][0] + 1, g, "not lower than the floor")

    def test_view_spot_needs_a_clear_line_of_sight(self):
        from minecraft_skills import ClassicSkills
        g = 36
        grid = {(x, z): (35, 2, True, 10) for x in range(-12, 13) for z in range(-12, 13)}
        for x in range(-12, 13):  # a wall of earth 3 blocks high round the door side
            grid[(x, -3)] = (38, 2, True, 10)
        cost = {c: 1.0 for c in grid if c[1] < -3}
        self.assertIsNone(ClassicSkills._view_spot(grid, cost, door=(0, -2), g=g, mid=(0, 0)))


class TreeTests(unittest.TestCase):
    def test_tree_stands_are_reachable_dry_and_level_with_the_trunk(self):
        from minecraft_skills import ClassicSkills
        grid = {(x, z): (35, 1, True, 3) for x in range(0, 12) for z in range(0, 12)}
        grid[(6, 5)] = (29, 7, False, 3)   # water on one side of the trunk
        grid[(5, 6)] = (38, 1, True, 3)    # a ledge 3 up
        cost = {c: 2 * c[0] + c[1] for c in grid}
        stands = ClassicSkills._tree_stands([(6, 6, 36, 40), (2, 2, 36, 36)], grid, cost)
        cells = [c for _, c, _, _ in stands]
        self.assertNotIn((6, 5), cells, "not in the water")
        self.assertNotIn((5, 6), cells, "not up on a ledge")
        self.assertTrue(all(t == (6, 6, 36, 40) for _, _, t, _ in stands), "a lone log is no tree")
        self.assertEqual(sorted(cells), [(6, 7), (7, 6)])
        self.assertEqual(stands[0][1], (6, 7), "the cheapest walk first")
        self.assertTrue(all(via is None for *_, via in stands))

    def test_a_low_crown_is_cleared_from_two_blocks_out(self):
        from minecraft_skills import ClassicSkills
        grid = {(x, z): (35, 1, True, 3) for x in range(0, 12) for z in range(0, 12)}
        for c in ((5, 6), (7, 6), (6, 5), (6, 7)):
            grid[c] = (35, 1, True, 1)  # leaves one block above the ground all round the trunk
        cost = {c: 1.0 for c in grid if grid[c][3] >= 2}
        stands = ClassicSkills._tree_stands([(6, 6, 36, 40)], grid, cost)
        self.assertEqual(len(stands), 4)
        for _, side, _, via in stands:
            self.assertIsNotNone(via)
            self.assertEqual((via[0] - 6, via[1] - 6), (2 * (side[0] - 6), 2 * (side[1] - 6)), "straight out, two blocks")

    def test_ground_scan_skips_trunks_and_leaves(self):
        from minecraft_skills import GROUND_JS, TERRAIN_JS
        self.assertIn("[0, 13, 14].includes", GROUND_JS)
        self.assertNotIn("[0, 13, 14]", TERRAIN_JS)


class LevelSiteTests(unittest.TestCase):
    def test_a_nearly_flat_site_is_found_with_its_bumps(self):
        rows = []
        for x in range(0, 9):
            for z in range(0, 9):
                top = 31 if (x + z) % 4 == 0 else 30  # bumps one block high scattered over flat ground
                if (x, z) in ((4, 4), (2, 2), (2, 6), (6, 2), (6, 6)):
                    top = 30
                rows.append([x, z, top, 1, True, 3])
        state = {"feet": [4.5, 31, 4.5], "eye": [4.5, 32.6, 4.5], "dir": [0, 0, 1]}
        sk = ms.ClassicSkills(lambda js: rows if "clear" in js else state, MagicMock())
        self.assertEqual(sk._flat_sites(3, 3, 6), [], "nothing perfectly level")
        sites = sk._levelable_sites(3, 3, 6)
        self.assertTrue(sites)
        _, x0, z0, g, highs = sites[0]
        self.assertEqual(g, 30)
        for (x, z) in highs:
            self.assertEqual((x + z) % 4, 0, "only the high columns are dug")
        self.assertLessEqual(len(highs), 10)


class StuckJumpTests(unittest.TestCase):
    def test_a_stuck_walker_presses_space_afresh(self):
        """The game jumps only on a new press of space: holding it from swimming must not count as jumping."""
        sender = MagicMock()
        feet = [18.7, 31.0, 39.5]
        state = {"feet": feet, "eye": [18.7, 32.6, 39.5], "dir": [1, 0, 0], "inFluid": False, "onGround": True, "lock": True}
        sk = ms.ClassicSkills(lambda js: state, sender)
        sk.aim = lambda *a, **k: True
        sk.held = {"w", "space"}  # still held from the swim
        grid = {(18, 39): (30, ms.PLANK, True, 3), (19, 39): (31, 1, True, 3), (20, 39): (31, 1, True, 3)}
        sk.follow([(18, 39), (19, 39), (20, 39)], grid, timeout=1.6)
        pressed = [c.args[0] for c in sender.press_key.call_args_list]
        released = [c.args[0] for c in sender.release_key.call_args_list]
        self.assertIn("space", pressed, "space pressed again while stuck")
        self.assertIn("space", released)
