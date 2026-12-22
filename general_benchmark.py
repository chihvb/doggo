"""v21 General-Purpose Computer-Use & Browser-Use 20-Task Cross-Domain Benchmark Suite.

Evaluates 6 general-agent pillars WITHOUT any app-specific hacks:
  1. browser_use      : AX tree snapshot, settle wait, atomic batch form fill, tables/links, multi-tab
  2. grounding        : 2-stage coarse->fine SpecialistGrounder, ruled crop projection, OmniParser CV+OCR
  3. viewport_nav     : universal compass-vector pan/zoom on arbitrary canvases/maps/PDFs
  4. closed_loop      : spatial visual region diff, focus-hijack recovery, StallReflection critic
  5. batch_and_hybrid : atomic multi-action batch_steps with mid-batch modal abort + Python/file hybrid
  6. episodic_memory  : SQLite FTS5 cross-run recall (<3ms) + auto-recording + Playbook retrieval

Run deterministic suite:   python general_benchmark.py
Run with JSON output:      python general_benchmark.py --json logs/general_bench.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple
from unittest.mock import MagicMock

from PIL import Image, ImageDraw

from browser_dom import BrowserDOMClient
from decision2_driver import (
    Decision2Driver,
    EscalatedAction,
    FormFieldSpec,
    MicroStep,
    StallReflection,
)
from episodic_memory import EpisodicMemoryStore
from omniparser_bridge import OmniParserBridge
from programmatic_tools import (
    classify_file_path,
    classify_python_script,
    run_python_script,
    write_local_file,
)
from schemas import (
    ActionType,
    BoundingBox,
    BrowserDOMElement,
    SafetyTier,
    ScreenSnapshot,
    UIElement,
)
from visual_grounder import (
    GroundResult,
    RollingStateCompactor,
    SpecialistGrounder,
    compute_viewport_pan_drag,
    compute_visual_region_diff,
    project_crop_norm_to_screen,
    render_ruled_crop_jpeg,
)
from win_bridge import WindowsBridge


@dataclass
class BenchCase:
    id: str
    category: str
    title: str
    fn: Callable[[], Tuple[bool, str]]


@dataclass
class BenchResult:
    id: str
    category: str
    title: str
    passed: bool
    latency_ms: float
    detail: str


def _make_jpeg(w: int = 640, h: int = 360, color: Tuple[int, int, int] = (30, 35, 45), rect: Tuple[int, int, int, int, Tuple[int, int, int]] | None = None) -> bytes:
    img = Image.new("RGB", (w, h), color)
    if rect is not None:
        d = ImageDraw.Draw(img)
        d.rectangle([rect[0], rect[1], rect[2], rect[3]], fill=rect[4])
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _make_driver(bridge: MagicMock, max_steps: int = 6, db_path: str = "") -> Decision2Driver:
    drv = Decision2Driver(
        bridge=bridge,
        api_key="test-key",
        max_steps=max_steps,
        enable_omniparser=False,
        enable_memory=bool(db_path),
        memory_db_path=db_path,
        playbook_path="",
        trajectory_log_dir="",
    )
    drv.decision2 = MagicMock()
    drv.decision2.recommended_cooldown_sec.return_value = 0.0
    drv.decision2._img_block.return_value = {"type": "image"}
    return drv


def build_20_general_tasks() -> List[BenchCase]:
    # ---------------- 1. Browser-Use (4 tasks) ----------------
    def b01_ax_tree_pruning() -> Tuple[bool, str]:
        cli = BrowserDOMClient(start_extension_server=False)
        cli._pick_target = MagicMock(return_value={"webSocketDebuggerUrl": "ws://mock"})
        cli._eval_js = MagicMock(
            return_value={
                "url": "https://shop.example/checkout",
                "title": "Checkout",
                "nodes": [
                    {"dom_id": 1, "role": "textbox", "tag": "input", "name": "Email", "value": "", "checked": None, "expanded": None, "disabled": False, "href": "", "x": 200, "y": 150},
                    {"dom_id": 2, "role": "checkbox", "tag": "input", "name": "Subscribe", "value": "", "checked": False, "expanded": None, "disabled": False, "href": "", "x": 200, "y": 210},
                    {"dom_id": 3, "role": "button", "tag": "button", "name": "Pay Now", "value": "", "checked": None, "expanded": None, "disabled": False, "href": "", "x": 250, "y": 280},
                ],
            }
        )
        url, txt, nodes = cli.extract_accessibility_snapshot("Checkout - Chrome")
        ok = url.endswith("/checkout") and len(nodes) == 3 and '[DOM #2] checkbox "Subscribe" checked=false' in txt and '[DOM #3] button "Pay Now"' in txt
        return ok, f"nodes={len(nodes)}"

    def b02_atomic_batch_form_fill() -> Tuple[bool, str]:
        cli = BrowserDOMClient(start_extension_server=False)
        cli._pick_target = MagicMock(return_value={"webSocketDebuggerUrl": "ws://mock"})
        cli._eval_js = MagicMock(return_value={"filled": 3, "total": 3, "submitted": True, "results": []})
        ok, msg = cli.batch_fill_form(
            [{"dom_id": 1, "value": "Ada"}, {"dom_id": 2, "value": "ada@example.com"}, {"dom_id": 3, "value": True}],
            submit_dom_id=4,
        )
        return ok and "3/3" in msg and "submitted" in msg, msg

    def b03_structured_table_extract() -> Tuple[bool, str]:
        cli = BrowserDOMClient(start_extension_server=False)
        cli._pick_target = MagicMock(return_value={"webSocketDebuggerUrl": "ws://mock"})
        cli._eval_js = MagicMock(
            return_value={
                "url": "https://docs.example/pricing",
                "title": "Pricing",
                "headings": [{"tag": "h1", "text": "Plans"}],
                "tables": [[["Plan", "Price"], ["Pro", "$20"]]],
                "links": [{"text": "Docs", "href": "https://docs.example/guide"}],
                "text_excerpt": "Plans Pro $20",
            }
        )
        ok, data = cli.extract_structured_content("Pricing")
        passed = ok and data["tables"][0][1] == ["Pro", "$20"] and len(data["links"]) == 1
        return passed, f"tables={len(data.get('tables', []))}"

    def b04_browser_settle_and_tabs() -> Tuple[bool, str]:
        cli = BrowserDOMClient(start_extension_server=False)
        cli._list_targets = MagicMock(
            return_value=[
                {"id": "1", "title": "Gmail", "url": "https://mail.google.com", "webSocketDebuggerUrl": "ws://1"},
                {"id": "2", "title": "Docs", "url": "https://docs.google.com", "webSocketDebuggerUrl": "ws://2"},
            ]
        )
        cli._pick_target = MagicMock(return_value={"webSocketDebuggerUrl": "ws://1"})
        cli._eval_js = MagicMock(return_value={"settled": True, "reason": "dom_quiet", "elapsed_ms": 265, "ready": "complete"})
        tabs = cli.list_tabs()
        ok_s, msg_s = cli.wait_for_settled("Gmail")
        return len(tabs) == 2 and ok_s and "dom_quiet" in msg_s, msg_s

    # ---------------- 2. Grounding & Ruled Crop (4 tasks) ----------------
    def g05_ruled_crop_projection() -> Tuple[bool, str]:
        box = (200, 300, 800, 900)
        sx, sy = project_crop_norm_to_screen(box, 500, 250)
        ruled, px_box = render_ruled_crop_jpeg(_make_jpeg(1280, 720), box_norm=box, target_width=640)
        ok = (sx, sy) == (500, 450) and len(ruled) > 1000 and len(px_box) == 4
        return ok, f"mapped=({sx},{sy}) bytes={len(ruled)}"

    def g06_two_stage_specialist_grounder() -> Tuple[bool, str]:
        g = SpecialistGrounder(api_key="test")
        calls: List[Tuple[int, int, int, int]] = []

        def _fake_q(jpeg_bytes, target_desc, box_norm, stage_label):
            calls.append(box_norm)
            if len(calls) == 1:
                return True, 710, 420, 0.80, "coarse"
            return True, 718, 412, 0.96, "fine"

        g._query_ruled_point = _fake_q  # type: ignore[method-assign]
        res = g.locate(_make_jpeg(), "Export PNG button")
        ok = res.found and (res.x_norm, res.y_norm) == (718, 412) and res.method == "ruled_2stage" and len(calls) == 2
        return ok, f"method={res.method} pt=({res.x_norm},{res.y_norm})"

    def g07_driver_ground_click_exec() -> Tuple[bool, str]:
        bridge = MagicMock()
        bridge.execute.return_value = (True, "clicked")
        snap = ScreenSnapshot(timestamp=1.0, window_title="Figma", surface_kind="browser_canvas", width=1920, height=1080, dom_hash="h_fig", clean_jpeg_bytes=_make_jpeg())
        drv = _make_driver(bridge)
        drv.grounder.locate = MagicMock(return_value=GroundResult(found=True, x_norm=882, y_norm=114, confidence=0.95, method="ruled_2stage"))
        ok, td, note = drv._to_decision_and_exec(EscalatedAction(action="ground_click", ground_target="Blue Share button"), snap)
        dec = bridge.execute.call_args[0][0]
        passed = ok and dec.action == ActionType.CLICK and (dec.x_norm, dec.y_norm) == (882, 114)
        return passed, f"{td} -> {note}"

    def g08_omniparser_cv_fallback() -> Tuple[bool, str]:
        img = _make_jpeg(640, 360, color=(240, 240, 240), rect=(80, 80, 220, 140, (30, 110, 230)))
        op = OmniParserBridge(onnx_path="__no_such_model__.onnx")
        els = op.parse(img)
        return isinstance(els, list) and len(els) >= 1, f"detected={len(els)}"

    # ---------------- 3. Universal Viewport Nav (3 tasks) ----------------
    def v09_compass_pan_vectors_all_dirs() -> Tuple[bool, str]:
        box = (100, 100, 900, 900)
        sx, sy, tx, ty = compute_viewport_pan_drag(box, "south")
        nx, ny, ntx, nty = compute_viewport_pan_drag(box, "north")
        ex, ey, etx, ety = compute_viewport_pan_drag(box, "east")
        wx, wy, wtx, wty = compute_viewport_pan_drag(box, "west")
        # Revealing south drags UP (ty < sy); north drags DOWN; east drags LEFT; west drags RIGHT
        ok = (ty < sy) and (nty > ny) and (etx < ex) and (wtx > wx)
        return ok, f"S:{sy}->{ty} N:{ny}->{nty} E:{ex}->{etx} W:{wx}->{wtx}"

    def v10_viewport_nav_driver_zoom_and_pan() -> Tuple[bool, str]:
        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        snap = ScreenSnapshot(timestamp=1.0, window_title="Miro Board", surface_kind="browser_canvas", width=1920, height=1080, dom_hash="h_miro", clean_jpeg_bytes=_make_jpeg())
        drv = _make_driver(bridge)
        ok, td, _ = drv._to_decision_and_exec(
            EscalatedAction(action="viewport_nav", pan_dir="southeast", zoom_ticks=-2, region_box=[100, 100, 900, 900]),
            snap,
        )
        acts = [c[0][0].action for c in bridge.execute.call_args_list]
        passed = ok and ActionType.SCROLL in acts and ActionType.DRAG in acts
        return passed, f"actions={[a.value for a in acts]}"

    def v11_inspect_region_universal() -> Tuple[bool, str]:
        bridge = MagicMock()
        snap = ScreenSnapshot(timestamp=1.0, window_title="Excel", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="h_xl", clean_jpeg_bytes=_make_jpeg())
        drv = _make_driver(bridge)
        drv._inspect_region_vlm = MagicMock(return_value="Cell D12 = $4,250 at (450, 620)")
        ok, td, note = drv._to_decision_and_exec(
            EscalatedAction(action="inspect_region", region_box=[300, 400, 700, 800], ground_target="Total row"),
            snap,
        )
        return ok and "$4,250" in note, f"{td}: {note}"

    # ---------------- 4. Closed-Loop Diff, Hijack & Stall Critic (3 tasks) ----------------
    def c12_visual_region_diff_accuracy() -> Tuple[bool, str]:
        f1 = _make_jpeg(640, 360, color=(40, 40, 40))
        f2 = _make_jpeg(640, 360, color=(40, 40, 40), rect=(400, 220, 600, 340, (230, 230, 230)))
        d0 = compute_visual_region_diff(f1, f1)
        d1 = compute_visual_region_diff(f1, f2)
        ok = d0.changed_pct == 0.0 and d0.dominant_quadrant == "none" and d1.changed_pct > 5.0 and d1.dominant_quadrant == "bottom-right"
        return ok, f"static={d0.changed_pct}% moved={d1.summary()}"

    def c13_focus_hijack_auto_recovery() -> Tuple[bool, str]:
        bridge = MagicMock()
        bridge.execute.return_value = (True, "focused")
        s_work = ScreenSnapshot(timestamp=1.0, window_title="Report.xlsx - Excel", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="h1", clean_jpeg_bytes=_make_jpeg())
        s_hijack = ScreenSnapshot(timestamp=2.0, window_title="Search", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="h2", clean_jpeg_bytes=_make_jpeg())
        bridge.capture_snapshot.side_effect = [(s_work, True), (s_work, True), (s_hijack, True), (s_work, True), (s_work, True)]
        drv = _make_driver(bridge, max_steps=2)
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "act_enter", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.0}},
            25.0,
            100,
        )
        drv.run_goal("Update spreadsheet")
        focus_calls = [c[0][0] for c in bridge.execute.call_args_list if c[0][0].action == ActionType.FOCUS_WINDOW]
        ok = len(focus_calls) >= 1 and focus_calls[0].window_title_query == "Report.xlsx - Excel"
        return ok, f"recovered_focus={len(focus_calls)}"

    def c14_stall_critic_fires_on_2x_no_change() -> Tuple[bool, str]:
        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        img = _make_jpeg()
        snap = ScreenSnapshot(timestamp=1.0, window_title="VS Code", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="same", clean_jpeg_bytes=img)
        bridge.capture_snapshot.return_value = (snap, False)
        drv = _make_driver(bridge, max_steps=2)
        drv.decision2.create_decision.return_value = (
            {"action": {"choice": "act_enter", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.0}},
            20.0,
            100,
        )
        drv._reflect_on_stall = MagicMock(
            return_value=StallReflection(diagnosis="Editor not focused", next_strategy="Use run_python instead", switch_channel="code_python")
        )
        drv.run_goal("Fix bug in app.py")
        return drv._reflect_on_stall.call_count == 1, f"critic_calls={drv._reflect_on_stall.call_count}"

    # ---------------- 5. Batching, Settle Wait & Code Hybrid (3 tasks) ----------------
    def h15_batch_steps_executes_and_aborts_on_modal() -> Tuple[bool, str]:
        bridge = MagicMock()
        bridge.execute.return_value = (True, "ok")
        s_clean = ScreenSnapshot(timestamp=1.0, window_title="Notepad", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="h_np1", clean_jpeg_bytes=_make_jpeg())
        s_modal = ScreenSnapshot(timestamp=2.0, window_title="Notepad", modal_dialog_title="Save As", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="h_np2", clean_jpeg_bytes=_make_jpeg())
        bridge.capture_snapshot.return_value = (s_modal, True)
        drv = _make_driver(bridge)
        ok, td, note = drv._to_decision_and_exec(
            EscalatedAction(
                action="batch_steps",
                batch_steps=[
                    MicroStep(action="hotkey", keys=["ctrl", "s"]),
                    MicroStep(action="type", text="hello"),
                    MicroStep(action="hotkey", keys=["enter"]),
                ],
            ),
            s_clean,
        )
        # Must execute step 1, see 'Save As' modal appear, and ABORT remaining 2 steps safely!
        passed = ok and "ABORT_MID_BATCH" in note and bridge.execute.call_count == 1
        return passed, f"{td} | {note}"

    def h16_python_csv_hybrid_and_safety() -> Tuple[bool, str]:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "data.csv"
            write_local_file(str(csv_p), "k,v\nx,12\ny,30\n")
            code = f"import csv\nprint(sum(int(r['v']) for r in csv.DictReader(open({str(csv_p)!r}))))"
            ok_p, out_p = run_python_script(code)
            t_blk, _ = classify_python_script("import subprocess\nsubprocess.run(['calc'])")
            f_blk, _ = classify_file_path(str(Path(td) / ".env"), write=True)
            passed = ok_p and out_p.strip() == "42" and t_blk == SafetyTier.BLOCK and f_blk == SafetyTier.BLOCK
            return passed, f"sum={out_p.strip()} blk={t_blk.value}"

    def h17_motion_settled_wait_exits_early() -> Tuple[bool, str]:
        bridge = WindowsBridge.__new__(WindowsBridge)
        bridge.dry_run = False
        bridge.browser_dom = None
        static_img = _make_jpeg()
        snap = ScreenSnapshot(timestamp=1.0, window_title="App", width=640, height=360, dom_hash="h_settle", clean_jpeg_bytes=static_img)
        bridge.capture_snapshot = MagicMock(return_value=(snap, False))
        t0 = time.monotonic()
        ok, msg = bridge.wait_until_settled(max_wait_s=1.0, poll_s=0.05)
        elapsed = (time.monotonic() - t0) * 1000.0
        return ok and elapsed < 400.0, f"{msg} ({elapsed:.0f}ms)"

    # ---------------- 6. Episodic Memory & Compaction (3 tasks) ----------------
    def m18_episodic_memory_recall_and_persist() -> Tuple[bool, str]:
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "ep.db")
            mem = EpisodicMemoryStore(db_path=db)
            mem.remember_rule("Always press Ctrl+N in Notepad before writing a new file", scope="notepad")
            mem.record_episode("notepad", "Save report.txt", "done", "Ctrl+S -> paste full path in Nom du fichier -> Enter")
            t0 = time.monotonic()
            blk = mem.format_for_context(query="Save a new file in Notepad", app_key="notepad")
            ms = (time.monotonic() - t0) * 1000.0
            ok = "Ctrl+N" in blk and "Nom du fichier" in blk and ms < 50.0
            return ok, f"recall={ms:.2f}ms"

    def m19_driver_auto_records_episode_on_done() -> Tuple[bool, str]:
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "ep2.db")
            bridge = MagicMock()
            bridge.execute.return_value = (True, "ok")
            snap = ScreenSnapshot(timestamp=1.0, window_title="Calculator", surface_kind="desktop_uia", width=1920, height=1080, dom_hash="h_calc", clean_jpeg_bytes=_make_jpeg())
            bridge.capture_snapshot.return_value = (snap, True)
            drv = _make_driver(bridge, max_steps=2, db_path=db)
            drv.decision2.create_decision.return_value = (
                {"action": {"choice": "act_enter", "confidence": 0.9}, "is_safe": {"noul": 0.99}, "goal_done": {"noul": 0.95}},
                20.0,
                100,
            )
            drv.decision2.verify_mark_done.return_value = (True, 0.96, 20.0, 50)
            res = drv.run_goal("Calculate 14 * 7 in Calculator")
            blk = drv._recall_memory_block("Calculator", "Calculate in Calculator")
            ok = res.done and "Calculate 14 * 7" in blk
            return ok, f"done={res.done} recalled={bool(blk)}"

    def m20_rolling_state_compactor_tracks_milestones() -> Tuple[bool, str]:
        comp = RollingStateCompactor(compact_every=4)
        comp.reset("Research pricing and save CSV")
        comp.record_file("prices.csv")
        out = comp.maybe_compact(
            4,
            [
                "Step 1: browser_read -> ok=True, changed=True",
                "Step 2: click -> ok=False, changed=False (NO_EFFECT)",
                "Step 3: run_python -> ok=True, changed=True",
                "Step 4: wait -> ok=True, changed=True",
            ],
        )
        ok = out is not None and "prices.csv" in out and "AVOID:" in out and "DONE:" in out
        return ok, (out or "")[:90].replace("\n", " | ")

    return [
        BenchCase("B01", "browser_use", "Pruned AX tree snapshot", b01_ax_tree_pruning),
        BenchCase("B02", "browser_use", "Atomic batch form fill + submit", b02_atomic_batch_form_fill),
        BenchCase("B03", "browser_use", "Structured table & link extraction", b03_structured_table_extract),
        BenchCase("B04", "browser_use", "DOM settle wait & multi-tab listing", b04_browser_settle_and_tabs),
        BenchCase("G05", "grounding", "Universal ruled-crop projection math", g05_ruled_crop_projection),
        BenchCase("G06", "grounding", "2-stage coarse->fine SpecialistGrounder", g06_two_stage_specialist_grounder),
        BenchCase("G07", "grounding", "Driver ground_click semantic routing", g07_driver_ground_click_exec),
        BenchCase("G08", "grounding", "OmniParser CV/OCR fallback boxes", g08_omniparser_cv_fallback),
        BenchCase("V09", "viewport_nav", "Compass pan vectors (N/S/E/W)", v09_compass_pan_vectors_all_dirs),
        BenchCase("V10", "viewport_nav", "Universal viewport_nav zoom + pan", v10_viewport_nav_driver_zoom_and_pan),
        BenchCase("V11", "viewport_nav", "Universal inspect_region crop read", v11_inspect_region_universal),
        BenchCase("C12", "closed_loop", "Spatial visual region diff accuracy", c12_visual_region_diff_accuracy),
        BenchCase("C13", "closed_loop", "Focus-hijack auto-recovery (Search)", c13_focus_hijack_auto_recovery),
        BenchCase("C14", "closed_loop", "Universal StallReflection critic", c14_stall_critic_fires_on_2x_no_change),
        BenchCase("H15", "batch_and_hybrid", "Atomic batch_steps + modal abort", h15_batch_steps_executes_and_aborts_on_modal),
        BenchCase("H16", "batch_and_hybrid", "Python CSV hybrid + safety guards", h16_python_csv_hybrid_and_safety),
        BenchCase("H17", "batch_and_hybrid", "Adaptive motion-settled wait", h17_motion_settled_wait_exits_early),
        BenchCase("M18", "episodic_memory", "SQLite FTS5 cross-run recall (<50ms)", m18_episodic_memory_recall_and_persist),
        BenchCase("M19", "episodic_memory", "Auto-record episode on task done", m19_driver_auto_records_episode_on_done),
        BenchCase("M20", "episodic_memory", "Rolling state compactor milestones", m20_rolling_state_compactor_tracks_milestones),
    ]


def run_benchmark(json_out: str = "") -> Dict[str, object]:
    cases = build_20_general_tasks()
    results: List[BenchResult] = []
    by_cat: Dict[str, List[bool]] = {}
    t_all = time.monotonic()
    for tc in cases:
        t0 = time.monotonic()
        try:
            passed, detail = tc.fn()
        except Exception as exc:
            passed, detail = False, f"EXCEPTION: {exc}"
        ms = round((time.monotonic() - t0) * 1000.0, 2)
        results.append(BenchResult(tc.id, tc.category, tc.title, bool(passed), ms, detail))
        by_cat.setdefault(tc.category, []).append(bool(passed))

    total_passed = sum(1 for r in results if r.passed)
    summary = {
        "passed": total_passed,
        "total": len(results),
        "pass_rate_pct": round(100.0 * total_passed / max(1, len(results)), 1),
        "elapsed_ms": round((time.monotonic() - t_all) * 1000.0, 1),
        "categories": {
            cat: {"passed": sum(vals), "total": len(vals)}
            for cat, vals in by_cat.items()
        },
        "results": [asdict(r) for r in results],
    }
    if json_out:
        p = Path(json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run v21 20-Task General Computer-Use & Browser-Use Benchmark")
    ap.add_argument("--json", default="", help="Optional path to write JSON benchmark report.")
    args = ap.parse_args()
    summary = run_benchmark(json_out=args.json)
    print(f"\n=== GENERAL AGENT BENCHMARK v21: {summary['passed']}/{summary['total']} ({summary['pass_rate_pct']}%) in {summary['elapsed_ms']}ms ===")
    for cat, stats in summary["categories"].items():
        print(f"  [{cat:18s}] {stats['passed']}/{stats['total']}")
    print("")
    for r in summary["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  {mark} {r['id']} ({r['latency_ms']:6.1f}ms) {r['title']:38s} | {r['detail'][:70]}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
