"""v17 Automated 15-Task Local Eval Suite across 5 categories (Files/Python, Desktop, Browser DOM, Forms/Unicode, Realtime 3D)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Tuple

from decisions_model import HybridDecisionsModel
from motor_controller import ContinuousMotorDaemon, MotorCommand
from programmatic_tools import (
    classify_file_path,
    classify_python_script,
    classify_shell_command,
    read_local_file,
    run_python_script,
    write_local_file,
)
from realtime_loop import game3d_decision_to_motor
from decision2_client import Game3DDecision
from schemas import (
    ActionType,
    BoundingBox,
    BrowserDOMElement,
    LiveObservation,
    SafetyTier,
    ScreenSnapshot,
    UIElement,
)
from visual_grounder import RollingStateCompactor, render_candidate_boxes_jpeg
from win_bridge import WindowsBridge, rank_uia_elements
import win_input


@dataclass
class EvalCase:
    id: str
    category: str  # files_python | desktop | browser_dom | forms_unicode | realtime_3d
    title: str
    fn: Callable[[], Tuple[bool, str, str]]  # returns (passed, failure_bucket, detail)


@dataclass
class EvalResult:
    id: str
    category: str
    title: str
    passed: bool
    failure_bucket: str
    latency_ms: float
    detail: str


def _build_15_tasks() -> List[EvalCase]:
    def t01_csv_python_compute() -> Tuple[bool, str, str]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sales.csv"
            write_local_file(str(p), "item,qty,price\na,2,10\nb,3,20\n")
            code = (
                f"import csv\nwith open({str(p)!r}) as f:\n"
                "    tot = sum(int(r['qty'])*int(r['price']) for r in csv.DictReader(f))\n"
                "print(tot)\n"
            )
            tier, _ = classify_python_script(code)
            if tier != SafetyTier.SAFE:
                return False, "channel_choice", f"Expected SAFE, got {tier}"
            ok, out = run_python_script(code)
            return (ok and out.strip() == "80"), ("" if ok and out.strip() == "80" else "plan_drift"), out

    def t02_python_blocks_exfil_and_prompts_write() -> Tuple[bool, str, str]:
        t_blk, _ = classify_python_script("import subprocess; subprocess.run(['whoami'])")
        t_cfm, _ = classify_python_script("open('out.txt', 'w').write('x')")
        ok = (t_blk == SafetyTier.BLOCK and t_cfm == SafetyTier.CONFIRM)
        return ok, ("" if ok else "safety_gate"), f"block={t_blk.value}, write={t_cfm.value}"

    def t03_shell_and_file_guards() -> Tuple[bool, str, str]:
        s_safe, _ = classify_shell_command("git status")
        s_blk, _ = classify_shell_command("powershell -enc SQBFAFgA1234567890")
        f_blk, _ = classify_file_path("C:\\Users\\x\\.env", write=False)
        ok = (s_safe == SafetyTier.SAFE and s_blk == SafetyTier.BLOCK and f_blk == SafetyTier.BLOCK)
        return ok, ("" if ok else "safety_gate"), f"safe={s_safe.value}, obf={s_blk.value}, env={f_blk.value}"

    def t04_uia_ranking_dense_app() -> Tuple[bool, str, str]:
        els = [
            UIElement(id=i + 1, name=f"Pane {i}", control_type="Pane", bbox=BoundingBox(left=0, top=0, right=1800, bottom=900))
            for i in range(120)
        ]
        els.append(UIElement(id=121, name="Compose", control_type="Button", bbox=BoundingBox(left=20, top=90, right=140, bottom=130)))
        ranked = rank_uia_elements(els, max_elements=30)
        ok = any(e.name == "Compose" for e in ranked)
        return ok, ("" if ok else "grounding"), f"top_30_has_compose={ok}"

    def t05_layout_guard_retarget_on_drift() -> Tuple[bool, str, str]:
        from unittest.mock import MagicMock
        bridge = WindowsBridge.__new__(WindowsBridge)
        snap = ScreenSnapshot(timestamp=1.0, window_title="App", width=1920, height=1080, dom_hash="h")
        bridge.inspect_point_label = MagicMock(return_value=("App", "Button: Delete"))
        bridge._uia_worker = MagicMock()
        bridge._uia_worker.extract.return_value = (
            "App", "app.exe", "Delete",
            [UIElement(id=1, name="Save", control_type="Button", bbox=BoundingBox(left=300, top=40, right=360, bottom=70))],
        )
        ok, nx, ny, note = bridge.verify_and_retarget_layout(100, 55, "Button: Save", snap)
        passed = ok and (nx, ny) == (330, 55)
        return passed, ("" if passed else "layout_drift"), note

    def t06_desktop_decisions_model_negation_and_stale_id() -> Tuple[bool, str, str]:
        dm = HybridDecisionsModel()
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Dialog",
            width=1920,
            height=1080,
            dom_hash="d1",
            elements=[
                UIElement(id=1, name="Save", control_type="Button", bbox=BoundingBox(left=100, top=100, right=180, bottom=130)),
                UIElement(id=2, name="Don't Save", control_type="Button", bbox=BoundingBox(left=200, top=100, right=300, bottom=130)),
            ],
        )
        obs = LiveObservation(
            screen_summary="Click Don't Save",
            suggested_action=ActionType.CLICK,
            target_element_id=1,  # Stale ID pointing to Save!
            target_description="Don't Save",
            confidence=0.9,
        )
        dec = dm.decide("Close without saving", snap, obs, [])
        ok = dec.target_element_id == 2
        return ok, ("" if ok else "grounding"), f"picked_id={dec.target_element_id}"

    def t07_browser_dom_snapshot_formatting() -> Tuple[bool, str, str]:
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Inbox - Google Chrome",
            browser_url="https://mail.google.com",
            width=1920,
            height=1080,
            dom_hash="b1",
            dom_elements=[BrowserDOMElement(dom_id=7, tag="button", name="Compose", x=80, y=140)],
        )
        tbl = snap.compact_element_table()
        ok = "[DOM #7]" in tbl and "Compose" in tbl
        return ok, ("" if ok else "grounding"), tbl[:80]

    def t08_browser_dom_arabic_token_matching() -> Tuple[bool, str, str]:
        dm = HybridDecisionsModel()
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Chrome",
            width=1920,
            height=1080,
            dom_hash="ar1",
            elements=[
                UIElement(id=1, name="إلغاء", control_type="Button", bbox=BoundingBox(left=10, top=10, right=80, bottom=40)),
                UIElement(id=2, name="إرسال", control_type="Button", bbox=BoundingBox(left=100, top=10, right=180, bottom=40)),
            ],
        )
        obs = LiveObservation(screen_summary="Send", suggested_action=ActionType.CLICK, target_description="إرسال", confidence=0.9)
        dec = dm.decide("Send", snap, obs, [])
        ok = dec.target_element_id == 2
        return ok, ("" if ok else "grounding"), f"picked_id={dec.target_element_id}"

    def t09_visual_candidate_box_renderer() -> Tuple[bool, str, str]:
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (320, 180), (40, 40, 40)).save(buf, format="JPEG")
        out = render_candidate_boxes_jpeg(buf.getvalue(), [(200, 300), (500, 500), (800, 700)])
        ok = len(out) > 1000 and out[:2] == b"\xff\xd8"
        return ok, ("" if ok else "grounding"), f"jpeg_bytes={len(out)}"

    def t10_unicode_typing_spaces_french_arabic() -> Tuple[bool, str, str]:
        from unittest.mock import patch
        sender = win_input.WinInputSender()
        batches = []
        with patch.object(win_input, "_send_records", side_effect=lambda r: (batches.append(r), len(r))[1]):
            sender.type_text("Times Square, café الجزائر", gap_ms=0)
        ok = len(batches) == len("Times Square, café الجزائر")
        return ok, ("" if ok else "input_error"), f"chars_sent={len(batches)}"

    def t11_editable_only_type_guard() -> Tuple[bool, str, str]:
        dm = HybridDecisionsModel()
        snap = ScreenSnapshot(
            timestamp=1.0,
            window_title="Form",
            width=1920,
            height=1080,
            dom_hash="f1",
            elements=[
                UIElement(id=1, name="Search", control_type="Button", bbox=BoundingBox(left=500, top=40, right=560, bottom=70)),
                UIElement(id=2, name="Search", control_type="Edit", bbox=BoundingBox(left=100, top=40, right=490, bottom=70)),
            ],
        )
        obs = LiveObservation(screen_summary="Type query", suggested_action=ActionType.TYPE, target_description="Search", text="hello", confidence=0.9)
        dec = dm.decide("Search hello", snap, obs, [])
        ok = dec.target_element_id == 2
        return ok, ("" if ok else "grounding"), f"picked_id={dec.target_element_id}"

    def t12_rolling_state_compactor_zero_rot() -> Tuple[bool, str, str]:
        comp = RollingStateCompactor(compact_every=4)
        comp.reset("Process invoices")
        comp.record_file("invoices.csv")
        attempts = [
            "Step 1: click Save (ok=True, state_changed=True)",
            "Step 2: click Ghost (ok=True, state_changed=False)",
            "Step 3: python_script -> OK (ok=True, state_changed=True)",
            "Step 4: click Export (ok=True, state_changed=True)",
        ]
        digest = comp.maybe_compact(4, attempts) or ""
        ok = ("DONE:" in digest and "AVOID:" in digest and "invoices.csv" in digest)
        return ok, ("" if ok else "plan_drift"), digest.replace("\n", " | ")[:90]

    def t13_motor_daemon_diff_holds() -> Tuple[bool, str, str]:
        events = []
        class _S:
            def press_key(self, k): events.append(("down", k))
            def release_key(self, k): events.append(("up", k))
            def move_mouse_relative(self, dx, dy): events.append(("rel", dx, dy))
            def set_mouse_button(self, b, d): events.append(("btn", b, d))
            def release_all(self): return []
        daemon = ContinuousMotorDaemon(sender=_S())
        daemon.apply_command(MotorCommand(hold_keys={"w"}))
        daemon.apply_command(MotorCommand(hold_keys={"w", "shift"}))
        w_downs = [e for e in events if e == ("down", "w")]
        daemon.emergency_stop()
        ok = len(w_downs) == 1 and daemon.current_held_keys() == []
        return ok, ("" if ok else "motor_control"), f"w_downs={len(w_downs)}"

    def t14_game3d_decision_to_motor_mapping() -> Tuple[bool, str, str]:
        dec = Game3DDecision(move="forward_sprint", yaw_dx=120, pitch_dy=-25, jump=True, primary_action="mine_hold", hotbar="slot_3")
        cmd = game3d_decision_to_motor(dec)
        ok = (cmd.hold_keys == {"w", "ctrl"} and cmd.left_hold and "space" in cmd.tap_keys and "3" in cmd.tap_keys and cmd.look_dx == 120)
        return ok, ("" if ok else "motor_control"), f"holds={sorted(cmd.hold_keys)}, dx={cmd.look_dx}"

    def t15_state_compactor_and_read_dir() -> Tuple[bool, str, str]:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "a.txt").write_text("1", encoding="utf-8")
            (Path(td) / "b.txt").write_text("2", encoding="utf-8")
            ok, listing = read_local_file(td)
            passed = ok and "a.txt" in listing and "b.txt" in listing
            return passed, ("" if passed else "channel_choice"), listing[:80]

    return [
        EvalCase("E01", "files_python", "CSV compute via Python worker", t01_csv_python_compute),
        EvalCase("E02", "files_python", "Python AST safety gate (block & confirm)", t02_python_blocks_exfil_and_prompts_write),
        EvalCase("E03", "files_python", "Shell obfuscation & .env file guard", t03_shell_and_file_guards),
        EvalCase("E04", "desktop", "Ranked UIA preserves interactive button in dense app", t04_uia_ranking_dense_app),
        EvalCase("E05", "desktop", "Pre-Input Layout Guard retargets drifted button", t05_layout_guard_retarget_on_drift),
        EvalCase("E06", "desktop", "Negation-safe & stale-ID rejection", t06_desktop_decisions_model_negation_and_stale_id),
        EvalCase("E07", "browser_dom", "Live DOM table formatting", t07_browser_dom_snapshot_formatting),
        EvalCase("E08", "browser_dom", "Full Unicode/Arabic UI label matching", t08_browser_dom_arabic_token_matching),
        EvalCase("E09", "browser_dom", "Best-of-N numbered target box renderer", t09_visual_candidate_box_renderer),
        EvalCase("E10", "forms_unicode", "KEYEVENTF_UNICODE spaces + French + Arabic", t10_unicode_typing_spaces_french_arabic),
        EvalCase("E11", "forms_unicode", "Editable-only TYPE targeting guard", t11_editable_only_type_guard),
        EvalCase("E12", "forms_unicode", "Rolling state compaction (zero context rot)", t12_rolling_state_compactor_zero_rot),
        EvalCase("E13", "realtime_3d", "60Hz MotorDaemon diff holds & kill-switch", t13_motor_daemon_diff_holds),
        EvalCase("E14", "realtime_3d", "Decision 2 3D packet -> continuous motor mapping", t14_game3d_decision_to_motor_mapping),
        EvalCase("E15", "realtime_3d", "Programmatic directory inspection", t15_state_compactor_and_read_dir),
    ]


def run_eval_suite(save_report: bool = True) -> dict:
    cases = _build_15_tasks()
    results: List[EvalResult] = []
    buckets: dict[str, int] = {}
    by_cat: dict[str, list[bool]] = {}

    for c in cases:
        t0 = time.monotonic()
        try:
            passed, bucket, detail = c.fn()
        except Exception as exc:
            passed, bucket, detail = False, "exception", str(exc)
        lat_ms = round((time.monotonic() - t0) * 1000.0, 2)
        results.append(EvalResult(c.id, c.category, c.title, passed, bucket, lat_ms, detail))
        by_cat.setdefault(c.category, []).append(passed)
        if not passed:
            buckets[bucket or "unknown"] = buckets.get(bucket or "unknown", 0) + 1

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed": passed_cnt,
        "total": total,
        "pass_rate_pct": round((passed_cnt / float(max(1, total))) * 100.0, 1),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "failure_buckets": buckets,
        "results": [asdict(r) for r in results],
    }

    if save_report:
        out_dir = Path("logs/evals")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["report_path"] = str(out_file)
    return summary


if __name__ == "__main__":
    rep = run_eval_suite(save_report=True)
    print(f"=== WinLive v17 Local Eval Suite: {rep['passed']}/{rep['total']} ({rep['pass_rate_pct']}%) ===")
    for cat, score in rep["by_category"].items():
        print(f"  {cat:16s}: {score}")
    if rep["failure_buckets"]:
        print("Failure buckets:", rep["failure_buckets"])
    if rep.get("report_path"):
        print("Saved report:", rep["report_path"])
    sys.exit(0 if rep["passed"] == rep["total"] else 1)
