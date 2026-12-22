"""Planner model choice: one model at a time, and several Gemini keys used in turn (2026-12-22).

Before: every planner step asked 3-4 models at once (a second model after 4 s, while a step takes ~15 s), a
different model answered each time, and all of them spent their daily quota together. Each new run then met four
quota refusals before a model answered."""

import logging
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gemini_keys  # noqa: E402
from gemini_keys import KeyRing, keys_from_env, quota_reset_time  # noqa: E402

DAILY = RuntimeError("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota', "
                     "'details': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel'}, {'retryDelay': '600s'}]}}")


class KeyListTests(unittest.TestCase):
    def test_keys_come_from_env_in_order_without_repeats_at_most_ten(self):
        env = {"GEMINI_API_KEY": "k1", "GEMINI_API_KEY_2": "k2", "GEMINI_API_KEY_3": " k1 ", "GEMINI_API_KEY_5": "k5",
               "GEMINI_API_KEYS": "k6, k7;k8 k9 k10 k11 k12"}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(keys_from_env(), ["k1", "k2", "k5", "k6", "k7", "k8", "k9", "k10", "k11", "k12"])
            self.assertEqual(len(keys_from_env("k0")), 10, "at most ten")
            self.assertEqual(keys_from_env("k0")[0], "k0")

    def test_slots_and_notes_never_hold_the_key(self):
        ring = KeyRing(["secret-key-one", "secret-key-two"])
        self.assertEqual(ring.slot("m", 0), "m")
        self.assertEqual(ring.slot("m", 1), "m#2")
        self.assertEqual(KeyRing.parse_slot("m#2"), ("m", 1))
        self.assertEqual(KeyRing.parse_slot("gemini-3.1-flash-lite"), ("gemini-3.1-flash-lite", 0))
        self.assertNotIn("secret", ring.note("m", 1))
        self.assertEqual(ring.label("m", 1), "m (key 2)")
        self.assertEqual(KeyRing(["only"]).label("m", 0), "m")

    def test_retry_time_is_read_from_the_refusal(self):
        self.assertEqual(quota_reset_time(str(DAILY), now=0), 600)
        self.assertEqual(quota_reset_time("Please retry in 12.5s.", now=0), 12.5)
        self.assertEqual(quota_reset_time("no hint", now=0), 3600)


class _DriverBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch = patch.object(gemini_keys, "QUOTA_FILE", Path(self.tmp.name) / "model_quota.json")
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def driver(self, keys, replies, chain=("m", "n")):
        """`replies`: (model, key index) -> (delay, text or exception)."""
        from google.genai import types

        from decision2_driver import Decision2Driver

        drv = Decision2Driver(bridge=MagicMock(), api_key=keys[0], api_keys=list(keys[1:]), trajectory_log_dir="",
                              enable_memory=False, enable_omniparser=False)
        drv.asked = []

        def client(i):
            def generate_content(model, contents, config):
                drv.asked.append((model, i))
                delay, out = replies.get((model, i), (0.0, "answer"))
                time.sleep(delay)
                if isinstance(out, Exception):
                    raise out
                return SimpleNamespace(text=out)
            return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        drv._genai_client, drv._types = client(0), types
        for i in range(1, len(keys)):
            drv._keyring._clients[i] = client(i)
        drv._vlm_chain = lambda *a, **k: [m for m in chain if drv._keyring.usable(m, drv._quota_until)]
        return drv


class RotationTests(_DriverBase):
    def test_a_spent_key_hands_the_same_model_to_the_next_key_and_every_run_remembers(self):
        drv = self.driver(["a", "b", "c"], {("m", 0): (0.0, DAILY)})
        with self.assertLogs("decision2_driver", "WARNING") as logs:
            self.assertEqual(drv._generate_first(["q"], str), "answer")
        self.assertEqual(drv.asked, [("m", 0), ("m", 1)], "same model, next key; not the next model")
        self.assertIn("m (key 1) has used up today's quota; going on with key 2", "\n".join(logs.output))
        again = self.driver(["a", "b", "c"], {})  # a new run
        again._generate_first(["q"], str)
        self.assertEqual(again.asked, [("m", 1)], "a new run starts on the key that still has quota")

    def test_model_changes_only_when_every_key_is_spent(self):
        drv = self.driver(["a", "b"], {("m", 0): (0.0, DAILY), ("m", 1): (0.0, DAILY)})
        self.assertEqual(drv._generate_first(["q"], str), "answer")
        self.assertEqual(drv.asked, [("m", 0), ("m", 1), ("n", 0)])

    def test_an_overloaded_model_is_left_on_every_key(self):
        drv = self.driver(["a", "b", "c"], {("m", 0): (0.0, RuntimeError("503 UNAVAILABLE"))})
        drv._generate_first(["q"], str)
        self.assertEqual(drv.asked, [("m", 0), ("n", 0)], "an overload is the model's: trying its other keys wastes time")

    def test_a_per_minute_limit_moves_to_the_next_key(self):
        drv = self.driver(["a", "b"], {("m", 0): (0.0, RuntimeError("429 RESOURCE_EXHAUSTED rate limit per minute"))})
        drv._generate_first(["q"], str)
        self.assertEqual(drv.asked, [("m", 0), ("m", 1)])

    def test_one_key_behaves_as_before(self):
        drv = self.driver(["a"], {("m", 0): (0.0, DAILY)})
        with self.assertLogs("decision2_driver", "WARNING") as logs:
            self.assertEqual(drv._generate_first(["q"], str), "answer")
        self.assertEqual(drv.asked, [("m", 0), ("n", 0)])
        self.assertIn("m has used up today's quota; the planner skips it until", "\n".join(logs.output))


class OneModelAtATimeTests(_DriverBase):
    def test_a_normal_planner_step_asks_one_model(self):
        drv = self.driver(["a"], {("m", 0): (0.5, "first")})
        self.assertEqual(drv._generate_first(["q"], str), "first")
        self.assertEqual(drv.asked, [("m", 0)], "no second model while the first is within its usual time")
        fast = self.driver(["a"], {("m", 0): (0.5, "first")})
        fast.FIRST_HEDGE = 0.1  # the default waits for the learned time, not a fixed one
        fast._generate_first(["q"], str)
        self.assertEqual(fast.asked, [("m", 0), ("n", 0)])

    def test_a_slow_last_model_does_not_hold_up_one_that_is_free_again(self):
        busy = RuntimeError("503 UNAVAILABLE")
        drv = self.driver(["a"], {("m", 0): (0.0, busy), ("n", 0): (5.0, "late")})
        drv.FIRST_HEDGE, drv.OVERLOAD_PAUSE = 0.1, 0.4
        inner = drv._genai_client.models.generate_content

        def reply(model, contents, config):
            if model == "m" and ("m", 0) in drv.asked:
                drv.asked.append((model, 0))
                return SimpleNamespace(text="second try")
            return inner(model, contents, config)

        drv._genai_client = SimpleNamespace(models=SimpleNamespace(generate_content=reply))
        t0 = time.monotonic()
        self.assertEqual(drv._generate_first(["q"], str), "second try")
        self.assertLess(time.monotonic() - t0, 3)
        self.assertEqual(drv.asked, [("m", 0), ("n", 0), ("m", 0)], "each only once more")

    def test_the_wait_follows_the_models_usual_time(self):
        drv = self.driver(["a"], {})
        self.assertEqual(drv._hedge_for("m", "Plan"), drv.FIRST_HEDGE)
        drv._latency[("m", "Plan")] = 15.0
        self.assertEqual(drv._hedge_for("m", "Plan"), 22.0)
        drv._latency[("m", "Check")] = 2.0
        self.assertEqual(drv._hedge_for("m", "Check"), 6.0)

    def test_a_change_of_model_is_said_once(self):
        drv = self.driver(["a", "b"], {})
        with self.assertLogs("decision2_driver", "INFO") as logs:
            drv._generate_first(["q"], str)
            drv._generate_first(["q"], str)
        said = [l for l in logs.output if "Planner model:" in l]
        self.assertEqual(len(said), 1, said)
        self.assertIn("Planner model: m (key 1)", said[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
