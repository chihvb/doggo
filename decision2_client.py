"""v16 Tier 1: Gemini Decision 2 (gemini-decision-2) 120-170ms Realtime Reflex Client.

Uses POST https://generativelanguage.googleapis.com/v1beta/decisions with persistent
HTTP keep-alive and zero output tokens for 5-7 Hz continuous 3D/desktop control.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DECISIONS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"


@dataclass
class Game3DDecision:
    move: str = "stop"
    yaw_dx: int = 0
    pitch_dy: int = 0
    jump: bool = False
    primary_action: str = "idle"
    hotbar: str = "keep"
    stuck_prob: float = 0.0
    subgoal_done_prob: float = 0.0
    confidence: float = 0.0
    latency_ms: float = 0.0
    input_tokens: int = 0


@dataclass
class DesktopReflexDecision:
    target_key: str = "other"
    action_kind: str = "escalate"
    is_safe: bool = True
    goal_done_prob: float = 0.0
    confidence: float = 0.0
    latency_ms: float = 0.0
    input_tokens: int = 0


_YAW_LEVELS = [
    "Spin fast left (-480px): 120-180 deg turnaround, wall/dead-end ahead, or target far behind left.",
    "Turn medium left (-120px): target or open path is clearly on the left side.",
    "Turn slight left (-45px): target is slightly left of center crosshair.",
    "Keep yaw centered (0px): crosshair is already aligned horizontally.",
    "Turn slight right (+45px): target is slightly right of center crosshair.",
    "Turn medium right (+120px): target or open path is clearly on the right side.",
    "Spin fast right (+480px): 120-180 deg turnaround, wall/dead-end ahead, or target far behind right.",
]

_PITCH_LEVELS = [
    "Look strongly up (-220px): target is high overhead (tree canopy, tall wall, sky).",
    "Look slightly up (-35px): target is slightly above crosshair.",
    "Keep pitch level (0px): crosshair vertical aim is good.",
    "Look slightly down (+35px): target or ground block is slightly below crosshair.",
    "Look strongly down (+220px): target or block is directly underfoot for building/digging.",
]


_DROPPED_CONNECTION = {"RemoteProtocolError", "ConnectError", "ReadError", "WriteError", "ConnectTimeout", "CloseError"}


class Decision2Client:
    """Fast persistent-HTTP client for Google's Gemini Decisions API (gemini-decision-2)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-decision-2",
        timeout_sec: float = 4.0,
        max_rpm: int = 180,
        max_tpm: int = 46000,
        api_keys: Optional[List[str]] = None,
    ) -> None:
        # several keys (GEMINI_API_KEY, GEMINI_API_KEY_2..10): a rate-limited key hands over to the next at once
        self.api_keys = [k for k in dict.fromkeys((k or "").strip() for k in [api_key, *(api_keys or [])]) if k]
        self._key_i = 0
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout_sec = timeout_sec
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self._http = None
        self._old_http: List[Any] = []
        self._req_window: Deque[Tuple[float, int]] = deque()

    def _get_http(self):
        if self._http is None:
            import httpx
            self._http = httpx.Client(
                timeout=self.timeout_sec,
                headers={
                    "x-goog-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
            )
        return self._http

    def close(self) -> None:
        self._drop_http()
        while self._old_http:
            try:
                self._old_http.pop().close()
            except Exception:
                pass

    def recommended_cooldown_sec(self) -> float:
        """Compute adaptive pacing delay to avoid tripping Free Tier RPM/TPM limits."""
        now = time.monotonic()
        while self._req_window and (now - self._req_window[0][0]) > 60.0:
            self._req_window.popleft()
        if not self._req_window:
            return 0.0
        n = max(1, len(getattr(self, "api_keys", []) or []))  # the limits are per key
        max_rpm, max_tpm = self.max_rpm * n, self.max_tpm * n
        reqs = len(self._req_window)
        toks = sum(t for _, t in self._req_window)
        if reqs >= max_rpm or toks >= max_tpm:
            oldest_age = now - self._req_window[0][0]
            return max(0.25, min(2.0, 60.5 - oldest_age))
        if toks >= max_tpm * 0.72:
            return 0.85
        return 0.0

    def _next_key(self, used: int) -> bool:
        """Move on from key `used` after a 429; False when there is only one."""
        if len(self.api_keys) < 2:
            return False
        if self._key_i == used:  # another thread may have moved on already
            self._key_i = (used + 1) % len(self.api_keys)
            self.api_key = self.api_keys[self._key_i]
            self._drop_http()  # the next request opens a connection with the new key
            logger.info("Decision 2: key %d is rate-limited; going on with key %d.", used + 1, self._key_i + 1)
        return True

    def _drop_http(self) -> None:
        """Use a new connection from now on. The old one is closed later: another thread may be in the middle of a request."""
        if self._http is not None:
            self._old_http.append(self._http)
            self._http = None

    def create_decision(
        self,
        input_blocks: List[Dict[str, Any]],
        questions: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], float, int]:
        """POST /v1beta/decisions and return (answers_dict, latency_ms, input_tokens)."""
        payload = {
            "model": self.model,
            "input": input_blocks,
            "questions": questions,
        }
        t0 = time.monotonic()
        switches, retried = 0, False
        while True:
            used = self._key_i
            try:
                resp = self._get_http().post(DECISIONS_ENDPOINT, json=payload)
            except Exception as exc:
                # A connection kept open while the planner thought for half a minute may be gone: once more on a new one.
                if retried or type(exc).__name__ not in _DROPPED_CONNECTION:
                    raise
                retried = True
                self._drop_http()
                continue
            if resp.status_code == 429 and switches < len(self.api_keys) - 1 and self._next_key(used):
                switches += 1
                continue
            if resp.status_code in (500, 502, 503, 504) and not retried:
                retried = True
                time.sleep(0.3)
                continue
            break  # answered, another error, or every key is rate-limited: the caller decides
        latency_ms = (time.monotonic() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"Decisions API HTTP {resp.status_code}: {resp.text[:240]}")
        data = resp.json()
        answers = data.get("answers") or {}
        usage = data.get("usage") or {}
        in_tokens = int(usage.get("total_input_tokens", 0) or 0)
        self._req_window.append((time.monotonic(), max(1, in_tokens)))
        return answers, latency_ms, in_tokens

    @staticmethod
    def _img_block(jpeg_bytes: bytes, resolution: str = "low") -> Dict[str, Any]:
        return {
            "type": "image",
            "data": base64.b64encode(jpeg_bytes).decode("ascii"),
            "mime_type": "image/jpeg",
            "resolution": resolution,
        }

    def decide_3d_game_tick(
        self,
        current_jpeg: bytes,
        world_state: Dict[str, Any],
        prev_jpeg: Optional[bytes] = None,
        resolution: str = "low",
    ) -> Game3DDecision:
        """Evaluate 8 realtime 3D motor/control questions in ONE 120-170ms forward pass."""
        blocks: List[Dict[str, Any]] = [
            {"type": "text", "text": f"WORLD_STATE: {json.dumps(world_state, ensure_ascii=False)}\n"}
        ]
        if prev_jpeg:
            blocks.append({"type": "text", "text": "PREVIOUS_FRAME:\n"})
            blocks.append(self._img_block(prev_jpeg, resolution="low"))
            blocks.append({"type": "text", "text": "\nCURRENT_FRAME:\n"})
        blocks.append(self._img_block(current_jpeg, resolution=resolution))

        questions = {
            "move": {
                "type": "choice",
                "instructions": "Based on WORLD_STATE goal and CURRENT_FRAME, which movement input should the player hold right now?",
                "criteria": {
                    "forward": "Walk forward (hold W) toward the target or open path.",
                    "forward_sprint": "Sprint forward (hold W + Ctrl) across open terrain.",
                    "backward": "Back up (hold S) away from hazard or too-close wall/block.",
                    "strafe_left": "Strafe left (hold A) around an obstacle or while fighting.",
                    "strafe_right": "Strafe right (hold D) around an obstacle or while fighting.",
                    "stop": "Stand still (release movement) while mining, placing, or crafting.",
                },
            },
            "yaw_turn": {
                "type": "score",
                "instructions": "How should the player turn the camera horizontally (yaw) to face the target or open path for the goal?",
                "criteria": _YAW_LEVELS,
            },
            "pitch_look": {
                "type": "score",
                "instructions": "How should the player tilt the camera vertically (pitch) to aim the crosshair at the target?",
                "criteria": _PITCH_LEVELS,
            },
            "jump": {
                "type": "noul",
                "instructions": "Should the player press Jump (Space) right now to climb a 1-block ledge, cross a gap, or swim upward?",
            },
            "primary_action": {
                "type": "choice",
                "instructions": "Which mouse action should the player perform right now? In Minecraft Classic, single clicks break/place blocks immediately.",
                "criteria": {
                    "idle": "No mouse button needed right now (only when moving across open terrain).",
                    "mine_hold": "Hold left mouse button to mine continuously (e.g. modern Minecraft).",
                    "attack_tap": "Single left-click: break 1 blocking block or hit an entity.",
                    "mine_burst": "Rapid 2x left-click burst: stand still (move=stop) and sweep crosshair to quickly clear leaves, wood, or dirt.",
                    "place_right_click": "Right-click: place a block from hotbar (stand still or step back, aim slightly down at ground/edge to build).",
                },
            },
            "hotbar": {
                "type": "choice",
                "instructions": "Should the player keep the current hotbar slot or switch to a numbered slot (1-9) visible at the bottom?",
                "criteria": {
                    "keep": "Keep the currently selected hotbar slot.",
                    "slot_1": "Switch to hotbar slot 1.",
                    "slot_2": "Switch to hotbar slot 2.",
                    "slot_3": "Switch to hotbar slot 3.",
                    "slot_4": "Switch to hotbar slot 4.",
                    "slot_5": "Switch to hotbar slot 5.",
                    "slot_6": "Switch to hotbar slot 6.",
                    "slot_7": "Switch to hotbar slot 7.",
                    "slot_8": "Switch to hotbar slot 8.",
                    "slot_9": "Switch to hotbar slot 9.",
                },
            },
            "stuck_or_danger": {
                "type": "noul",
                "instructions": "Is the player stuck against a wall/hole with no forward progress, or in immediate danger (lava, cliff, hostile mob)?",
            },
            "subgoal_done": {
                "type": "noul",
                "instructions": "Has the active goal or subgoal in WORLD_STATE clearly been completed in CURRENT_FRAME?",
            },
        }

        answers, lat_ms, in_toks = self.create_decision(blocks, questions)

        # Convert continuous probability-weighted score [0..6] -> smooth yaw_dx [-480..+480]
        # Inner half [-0.5..0.5] stays linear [-90..+90] for fine aim; outer half accelerates to +-480px for 1-tick 120-180 deg turns.
        yaw_ans = answers.get("yaw_turn") or {}
        yaw_score = float(yaw_ans.get("score", 3.0))
        norm_yaw = max(-1.0, min(1.0, (yaw_score - 3.0) / 3.0))
        if abs(norm_yaw) <= 0.5:
            yaw_dx = int(round(norm_yaw * 180.0))
        else:
            sign = 1 if norm_yaw >= 0 else -1
            extra = (abs(norm_yaw) - 0.5) / 0.5
            yaw_dx = sign * int(round(90.0 + extra * 390.0))
        if abs(yaw_dx) < 16:
            yaw_dx = 0

        # Convert continuous pitch score [0..4] -> smooth pitch_dy [-220..+220]
        # Inner half [-0.5..0.5] stays linear [-35..+35] for fine aim; outer half accelerates to +-220px (human range).
        pitch_ans = answers.get("pitch_look") or {}
        pitch_score = float(pitch_ans.get("score", 2.0))
        norm_pitch = max(-1.0, min(1.0, (pitch_score - 2.0) / 2.0))
        if abs(norm_pitch) <= 0.5:
            pitch_dy = int(round(norm_pitch * 70.0))
        else:
            sign_p = 1 if norm_pitch >= 0 else -1
            extra_p = (abs(norm_pitch) - 0.5) / 0.5
            pitch_dy = sign_p * int(round(35.0 + extra_p * 185.0))
        if abs(pitch_dy) < 12:
            pitch_dy = 0

        move_ans = answers.get("move") or {}
        act_ans = answers.get("primary_action") or {}
        hb_ans = answers.get("hotbar") or {}
        jmp_ans = answers.get("jump") or {}
        stk_ans = answers.get("stuck_or_danger") or {}
        done_ans = answers.get("subgoal_done") or {}

        return Game3DDecision(
            move=str(move_ans.get("choice", "stop")),
            yaw_dx=yaw_dx,
            pitch_dy=pitch_dy,
            jump=float(jmp_ans.get("noul", 0.0)) >= 0.58,
            primary_action=str(act_ans.get("choice", "idle")),
            hotbar=str(hb_ans.get("choice", "keep")) if float(hb_ans.get("confidence", 0.0)) >= 0.52 else "keep",
            stuck_prob=float(stk_ans.get("noul", 0.0)),
            subgoal_done_prob=float(done_ans.get("noul", 0.0)),
            confidence=min(float(move_ans.get("confidence", 0.5)), float(act_ans.get("confidence", 0.5))),
            latency_ms=lat_ms,
            input_tokens=in_toks,
        )

    def decide_desktop_tick(
        self,
        current_jpeg: bytes,
        world_state: Dict[str, Any],
        candidates: Dict[str, str],
        resolution: str = "medium",
    ) -> DesktopReflexDecision:
        """Pick the exact UIA/DOM element (up to 250 options) + action kind in ONE 150ms call."""
        opts = dict(list(candidates.items())[:250])
        opts["other"] = "None of the listed elements fits; need scrolling, typing, or high-level planner."

        blocks = [
            {"type": "text", "text": f"WORLD_STATE: {json.dumps(world_state, ensure_ascii=False)}\n"},
            self._img_block(current_jpeg, resolution=resolution),
        ]
        questions = {
            "target_element": {
                "type": "choice",
                "instructions": "Which listed UI element should be interacted with next to advance the goal in WORLD_STATE?",
                "criteria": opts,
            },
            "action_kind": {
                "type": "choice",
                "instructions": "Which action type should be performed next?",
                "criteria": {
                    "click": "Single-click the chosen target_element.",
                    "double_click": "Double-click the chosen target_element.",
                    "scroll_down": "Scroll down to reveal more content.",
                    "scroll_up": "Scroll up to reveal earlier content.",
                    "press_enter": "Press Enter to submit the focused form/dialog.",
                    "wait": "Page/app is still loading; wait briefly.",
                    "escalate": "Need free-form text typing, shell command, or complex planning.",
                },
            },
            "is_safe": {
                "type": "noul",
                "instructions": "Is the next step safe and reversible (not deleting data, sending money, or submitting destructive changes)?",
            },
            "goal_done": {
                "type": "noul",
                "instructions": "Is the user's goal in WORLD_STATE already visually complete on screen?",
            },
        }
        answers, lat_ms, in_toks = self.create_decision(blocks, questions)
        t_ans = answers.get("target_element") or {}
        a_ans = answers.get("action_kind") or {}
        s_ans = answers.get("is_safe") or {}
        d_ans = answers.get("goal_done") or {}
        return DesktopReflexDecision(
            target_key=str(t_ans.get("choice", "other")),
            action_kind=str(a_ans.get("choice", "escalate")),
            is_safe=float(s_ans.get("noul", 1.0)) >= 0.65,
            goal_done_prob=float(d_ans.get("noul", 0.0)),
            confidence=min(float(t_ans.get("confidence", 0.0)), float(a_ans.get("confidence", 0.0))),
            latency_ms=lat_ms,
            input_tokens=in_toks,
        )


    def route_and_verify(
        self,
        jpeg_bytes: bytes,
        goal: str,
        window_title: str,
        recent_attempts: List[str],
        has_dom: bool = False,
    ) -> Tuple[str, float, float, float]:
        """150ms always-on channel router + visual progress/stuck verifier."""
        state = {
            "goal": goal,
            "active_window": window_title,
            "browser_dom_available": has_dom,
            "recent_attempts": recent_attempts[-5:],
        }
        blocks = [
            {"type": "text", "text": f"TASK_STATE: {json.dumps(state, ensure_ascii=False)}\n"},
            self._img_block(jpeg_bytes, resolution="low"),
        ]
        questions = {
            "best_channel": {
                "type": "choice",
                "instructions": "Which execution channel will accomplish the next step of TASK_STATE fastest and most reliably?",
                "criteria": {
                    "python_shell": "File ops, CSV/JSON/Excel/PDF data work, bulk renames, or system queries.",
                    "browser_dom": "Web page clicking/typing when browser_dom_available is true.",
                    "uia_batch": "Standard Windows desktop app buttons, menus, or multi-step form sequences.",
                    "visual_crop": "Small unlabeled icons, maps, or canvas elements needing visual coordinate grounding.",
                    "realtime_3d": "Continuous 3D game or Pointer-Lock navigation (Web Minecraft, FPS).",
                },
            },
            "goal_complete": {
                "type": "noul",
                "instructions": "Is the user's goal in TASK_STATE already visually completed on the current screen?",
            },
            "is_stuck": {
                "type": "noul",
                "instructions": "Do recent_attempts and the screenshot indicate the agent is stuck repeating ineffective actions?",
            },
        }
        answers, lat_ms, _ = self.create_decision(blocks, questions)
        ch = str((answers.get("best_channel") or {}).get("choice", "uia_batch"))
        done_p = float((answers.get("goal_complete") or {}).get("noul", 0.0))
        stuck_p = float((answers.get("is_stuck") or {}).get("noul", 0.0))
        return ch, done_p, stuck_p, lat_ms

    def verify_mark_done(
        self,
        jpeg_bytes: bytes,
        goal: str,
        claimed_summary: str,
        recent_attempts: List[str],
    ) -> Tuple[bool, float, float, float]:
        """150ms visual verification gate before accepting mark_done (prevents hallucinated completions)."""
        state = {
            "goal": goal,
            "claimed_summary": claimed_summary,
            "recent_attempts": recent_attempts[-6:],
        }
        blocks = [
            {"type": "text", "text": f"COMPLETION_CLAIM: {json.dumps(state, ensure_ascii=False)}\n"},
            self._img_block(jpeg_bytes, resolution="medium"),
        ]
        questions = {
            "goal_visually_complete": {
                "type": "noul",
                "instructions": "Looking at the live screenshot and recent_attempts, is the user's goal genuinely completed?",
            },
            "evidence_strength": {
                "type": "score",
                "instructions": "How strong is the visual/execution evidence that the task finished cleanly?",
                "criteria": [
                    "No evidence: nothing changed or task clearly failed.",
                    "Partial progress: some steps ran but the goal is unfinished.",
                    "Mostly complete: minor detail unverified.",
                    "Fully verified: screen clearly shows the completed result.",
                ],
            },
        }
        answers, lat_ms, _ = self.create_decision(blocks, questions)
        done_p = float((answers.get("goal_visually_complete") or {}).get("noul", 0.0))
        ev_score = float((answers.get("evidence_strength") or {}).get("score", 0.0))
        approved = (done_p >= 0.72) or (done_p >= 0.58 and ev_score >= 2.2)
        return approved, done_p, ev_score, lat_ms

    def rerank_visual_candidates(
        self,
        annotated_jpeg: bytes,
        target_label: str,
        goal: str,
        num_candidates: int = 3,
    ) -> Tuple[Optional[int], float, float]:
        """150ms Best-of-N visual grounding verifier: pick which numbered box [1]..[N] hits target_label."""
        criteria: Dict[str, str] = {}
        for i in range(1, max(2, min(4, num_candidates)) + 1):
            criteria[f"cand_{i}"] = f"Box [{i}] is centered directly on '{target_label}'."
        criteria["other"] = f"None of the numbered boxes lands accurately on '{target_label}'."

        blocks = [
            {"type": "text", "text": f"GOAL: {goal}\nTARGET_ELEMENT: {target_label}\n"},
            self._img_block(annotated_jpeg, resolution="high"),
        ]
        questions = {
            "best_box": {
                "type": "choice",
                "instructions": f"Which numbered target box accurately marks '{target_label}' on the screenshot?",
                "criteria": criteria,
            }
        }
        answers, lat_ms, _ = self.create_decision(blocks, questions)
        ans = answers.get("best_box") or {}
        choice = str(ans.get("choice", "other"))
        conf = float(ans.get("confidence", 0.0))
        if choice.startswith("cand_"):
            try:
                return int(choice.split("_", 1)[1]), conf, lat_ms
            except ValueError:
                pass
        return None, conf, lat_ms


    def decide_dynamic_profile_tick(
        self,
        current_jpeg: bytes,
        world_state: Dict[str, Any],
        custom_actions: Dict[str, str],
        discovered_hotkeys: Optional[Dict[str, str]] = None,
        prev_jpeg: Optional[bytes] = None,
        resolution: str = "low",
    ) -> Tuple[str, str, int, int, float, float, float]:
        """Dynamically compile a 150ms Decision 2 question pack from ANY learned AppControlProfile."""
        act_opts = dict(list((custom_actions or {}).items())[:200])
        if "idle" not in act_opts:
            act_opts["idle"] = "Wait or take no action right now."
        if len(act_opts) < 2:
            act_opts["click_primary"] = "Click the primary target control."

        hk_opts: Dict[str, str] = {"none": "Do not press a shortcut hotkey right now."}
        for k, v in list((discovered_hotkeys or {}).items())[:40]:
            safe_k = f"hk_{len(hk_opts)}"
            hk_opts[safe_k] = f"Press '{v}' ({k})"

        blocks: List[Dict[str, Any]] = [
            {"type": "text", "text": f"WORLD_STATE: {json.dumps(world_state, ensure_ascii=False)}\n"}
        ]
        if prev_jpeg:
            blocks.append({"type": "text", "text": "PREVIOUS_FRAME:\n"})
            blocks.append(self._img_block(prev_jpeg, resolution="low"))
            blocks.append({"type": "text", "text": "\nCURRENT_FRAME:\n"})
        blocks.append(self._img_block(current_jpeg, resolution=resolution))

        questions: Dict[str, Dict[str, Any]] = {
            "action": {
                "type": "choice",
                "instructions": "Pick the best next action from the active app's control profile to advance WORLD_STATE goal.",
                "criteria": act_opts,
            },
            "pan_x": {
                "type": "score",
                "instructions": "If dragging/orbiting/turning horizontally, how strongly should we move left (0) to right (6)? 3 = centered.",
                "criteria": _YAW_LEVELS,
            },
            "pan_y": {
                "type": "score",
                "instructions": "If dragging/orbiting/tilting vertically, how strongly should we move up (0) to down (4)? 2 = level.",
                "criteria": _PITCH_LEVELS,
            },
            "goal_done": {
                "type": "noul",
                "instructions": "Is the goal in WORLD_STATE visually completed in CURRENT_FRAME?",
            },
        }
        if len(hk_opts) >= 2:
            questions["hotkey_pick"] = {
                "type": "choice",
                "instructions": "Should one of the app's discovered shortcut hotkeys be pressed right now?",
                "criteria": hk_opts,
            }

        answers, lat_ms, _ = self.create_decision(blocks, questions)
        act_choice = str((answers.get("action") or {}).get("choice", "idle"))
        act_conf = float((answers.get("action") or {}).get("confidence", 0.0))
        dx = int(round(((float((answers.get("pan_x") or {}).get("score", 3.0)) - 3.0) / 3.0) * 180.0))
        dy = int(round(((float((answers.get("pan_y") or {}).get("score", 2.0)) - 2.0) / 2.0) * 70.0))
        done_p = float((answers.get("goal_done") or {}).get("noul", 0.0))
        hk_choice = "none"
        if "hotkey_pick" in answers and float((answers["hotkey_pick"] or {}).get("confidence", 0.0)) >= 0.70:
            hk_key = str(answers["hotkey_pick"].get("choice", "none"))
            if hk_key in hk_opts and hk_key != "none":
                hk_choice = hk_opts[hk_key]
        return act_choice, hk_choice, dx, dy, done_p, act_conf, lat_ms

    def select_learned_skill(
        self,
        jpeg_bytes: bytes,
        goal: str,
        window_title: str,
        skills_map: Dict[str, str],
    ) -> Tuple[Optional[str], float, float]:
        """150ms choice selector across up to 200 learned skills."""
        opts = dict(list(skills_map.items())[:200])
        opts["other"] = "No saved skill matches the current goal and screen."
        blocks = [
            {"type": "text", "text": f"GOAL: {goal}\nACTIVE_WINDOW: {window_title}\n"},
            self._img_block(jpeg_bytes, resolution="low"),
        ]
        questions = {
            "skill": {
                "type": "choice",
                "instructions": "Which learned skill directly accomplishes GOAL on ACTIVE_WINDOW?",
                "criteria": opts,
            }
        }
        answers, lat_ms, _ = self.create_decision(blocks, questions)
        ans = answers.get("skill") or {}
        choice = str(ans.get("choice", "other"))
        conf = float(ans.get("confidence", 0.0))
        return (None if choice == "other" else choice), conf, lat_ms
