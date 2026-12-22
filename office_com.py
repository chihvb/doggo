"""UFO-inspired Deterministic Windows Office & File Explorer COM/File Automation Bridge.

Provides reliable 1-step programmatic tools for Excel, Word, PowerPoint, and Windows File Explorer:
  - Uses live Windows COM (`win32com.client` / `comtypes`) when an Office app or Explorer window is open.
  - Falls back gracefully to direct file I/O (`csv`, `openpyxl`, `python-docx`, plain text) when a file path is given.
  - Strictly enforces programmatic safety guards (`classify_file_path`) so sensitive files (.env, keys) are never touched.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from programmatic_tools import classify_file_path
from schemas import SafetyTier


def _get_com_app(prog_id: str) -> Any:
    if sys.platform != "win32":
        return None
    try:
        import win32com.client  # type: ignore

        return win32com.client.GetActiveObject(prog_id)
    except Exception:
        pass
    try:
        import comtypes.client  # type: ignore

        return comtypes.client.GetActiveObject(prog_id)
    except Exception:
        return None


def _get_shell_app() -> Any:
    if sys.platform != "win32":
        return None
    try:
        import win32com.client  # type: ignore

        return win32com.client.Dispatch("Shell.Application")
    except Exception:
        pass
    try:
        import comtypes.client  # type: ignore

        return comtypes.client.CreateObject("Shell.Application")
    except Exception:
        return None


def explorer_get_active_folder() -> Tuple[bool, Dict[str, Any]]:
    """Query live Windows File Explorer via Shell.Application COM for exact open folder paths & selected files."""
    shell = _get_shell_app()
    if shell is None:
        return False, {"error": "Windows Shell.Application COM unavailable."}
    try:
        folders: List[Dict[str, Any]] = []
        for win in shell.Windows():
            try:
                loc = str(getattr(win, "LocationURL", "") or "")
                if not loc.lower().startswith("file:///"):
                    continue
                import urllib.parse

                folder_path = urllib.parse.unquote(loc[8:]).replace("/", "\\")
                selected: List[str] = []
                try:
                    doc = win.Document
                    for item in doc.SelectedItems():
                        selected.append(str(item.Path))
                except Exception:
                    pass
                folders.append({"path": folder_path, "selected": selected[:20]})
            except Exception:
                continue
        if not folders:
            return False, {"error": "No active Windows File Explorer windows found."}
        # Never show the names of secret files (.env, keys, tokens) to the models.
        secret = re.compile(r"(^|[\\/])\.env|secret|token|password|credential|\.pem$|\.key$", re.IGNORECASE)
        for f in folders:
            f["selected"] = [p for p in f["selected"] if not secret.search(p)]
        return True, {"active_folder": folders[0]["path"], "selected": folders[0]["selected"], "all_windows": folders[:8]}
    except Exception as exc:
        return False, {"error": f"Explorer COM failed: {exc}"}


def excel_read_range(
    cell_range: str = "A1:H20",
    sheet: str = "",
    file_path: str = "",
) -> Tuple[bool, Dict[str, Any]]:
    """Read rows from a live open Excel workbook (via COM) OR directly from a .csv / .xlsx file on disk."""
    if file_path:
        tier, reason = classify_file_path(file_path, write=False)
        if tier == SafetyTier.BLOCK:
            return False, {"error": f"BLOCKED: {reason}"}
        p = Path(file_path)
        if not p.exists():
            return False, {"error": f"File not found: {file_path}"}
        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8-sig", newline="") as fh:
                rows = [r[:16] for _, r in zip(range(40), csv.reader(fh))]
            return True, {"source": "csv", "file": str(p), "rows": rows}
        try:
            import openpyxl  # type: ignore

            wb = openpyxl.load_workbook(str(p), data_only=True, read_only=True)
            ws = wb[sheet] if sheet and sheet in wb.sheetnames else wb.active
            rows = [[("" if c is None else c) for c in row[:16]] for row in ws.iter_rows(max_row=40, values_only=True)]
            names = list(wb.sheetnames)
            wb.close()
            return True, {"source": "openpyxl", "sheet": ws.title, "sheets": names, "rows": rows}
        except Exception as exc:
            return False, {"error": f"Failed reading Excel file '{file_path}': {exc}"}

    app = _get_com_app("Excel.Application")
    if app is None:
        return False, {"error": "No active Excel COM instance found (pass file_path for CSV/XLSX on disk)."}
    try:
        wb = app.ActiveWorkbook
        if wb is None:
            return False, {"error": "Excel is open but has no active workbook."}
        ws = wb.Worksheets(sheet) if sheet else wb.ActiveSheet
        vals = ws.Range(cell_range).Value
        if vals is None:
            rows = []
        elif isinstance(vals, tuple):
            rows = [list(r) if isinstance(r, tuple) else [r] for r in vals]
        else:
            rows = [[vals]]
        # Strip trailing empty rows for concise output
        non_empty = [r for r in rows if any(c is not None and str(c).strip() != "" for c in r)]
        return True, {"source": "excel_com", "workbook": str(wb.Name), "sheet": str(ws.Name), "range": cell_range, "rows": non_empty[:30]}
    except Exception as exc:
        return False, {"error": f"Excel COM read failed: {exc}"}


def excel_write_cells(
    cells: Dict[str, Any],
    sheet: str = "",
    file_path: str = "",
) -> Tuple[bool, str]:
    """Write cell values ({'A1': 'Item', 'B2': 42}) into live Excel COM OR a .xlsx/.csv file on disk."""
    if not cells:
        return False, "No cells provided to excel_write_cells."
    if file_path:
        tier, reason = classify_file_path(file_path, write=True)
        if tier == SafetyTier.BLOCK:
            return False, f"BLOCKED: {reason}"
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".csv":
            # Support simple 1-based A1..Z99 coordinate mapping onto a CSV grid
            import re

            grid: List[List[str]] = []
            if p.exists():
                with p.open("r", encoding="utf-8-sig", newline="") as fh:
                    grid = list(csv.reader(fh))
            for coord, val in cells.items():
                m = re.match(r"^([A-Za-z]+)(\d+)$", str(coord).strip())
                if not m:
                    continue
                col_s, row_i = m.group(1).upper(), int(m.group(2)) - 1
                col_i = 0
                for ch in col_s:
                    col_i = col_i * 26 + (ord(ch) - ord("A") + 1)
                col_i -= 1
                while len(grid) <= row_i:
                    grid.append([])
                while len(grid[row_i]) <= col_i:
                    grid[row_i].append("")
                grid[row_i][col_i] = str(val)
            with p.open("w", encoding="utf-8", newline="") as fh:
                csv.writer(fh).writerows(grid)
            return True, f"Wrote {len(cells)} cells to CSV '{p}'."
        try:
            import openpyxl  # type: ignore

            wb = openpyxl.load_workbook(str(p)) if p.exists() else openpyxl.Workbook()
            ws = wb[sheet] if sheet and sheet in wb.sheetnames else wb.active
            for coord, val in cells.items():
                ws[str(coord).upper()] = val
            wb.save(str(p))
            return True, f"Wrote {len(cells)} cells to '{p}' (sheet '{ws.title}')."
        except Exception as exc:
            return False, f"Failed writing Excel file '{file_path}': {exc}"

    app = _get_com_app("Excel.Application")
    if app is None:
        return False, "No active Excel COM instance found (pass file_path for CSV/XLSX on disk)."
    try:
        wb = app.ActiveWorkbook
        if wb is None:
            return False, "Excel has no active workbook."
        ws = wb.Worksheets(sheet) if sheet else wb.ActiveSheet
        for coord, val in cells.items():
            ws.Range(str(coord).upper()).Value = val
        return True, f"Excel COM wrote {len(cells)} cells on '{wb.Name}!{ws.Name}'."
    except Exception as exc:
        return False, f"Excel COM write failed: {exc}"


def word_read_text(file_path: str = "", max_chars: int = 3000) -> Tuple[bool, str]:
    """Read text from the active Microsoft Word document (COM) OR a .docx/.txt file on disk."""
    if file_path:
        tier, reason = classify_file_path(file_path, write=False)
        if tier == SafetyTier.BLOCK:
            return False, f"BLOCKED: {reason}"
        p = Path(file_path)
        if not p.exists():
            return False, f"File not found: {file_path}"
        if p.suffix.lower() in {".txt", ".md"}:
            return True, p.read_text(encoding="utf-8", errors="replace")[:max_chars]
        try:
            import docx  # type: ignore

            doc = docx.Document(str(p))
            txt = "\n".join(par.text for par in doc.paragraphs)
            return True, txt[:max_chars]
        except Exception as exc:
            return False, f"Failed reading Word file '{file_path}': {exc}"

    app = _get_com_app("Word.Application")
    if app is None:
        return False, "No active Word COM instance found."
    try:
        doc = app.ActiveDocument
        return True, str(doc.Content.Text or "")[:max_chars]
    except Exception as exc:
        return False, f"Word COM read failed: {exc}"


def word_append_text(text: str, file_path: str = "") -> Tuple[bool, str]:
    """Append text to the active Microsoft Word document (COM) OR a .docx/.txt file on disk."""
    if not text:
        return False, "Empty text for word_append_text."
    if file_path:
        tier, reason = classify_file_path(file_path, write=True)
        if tier == SafetyTier.BLOCK:
            return False, f"BLOCKED: {reason}"
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in {".txt", ".md"}:
            with p.open("a", encoding="utf-8") as fh:
                fh.write(text)
            return True, f"Appended {len(text)} chars to '{p}'."
        try:
            import docx  # type: ignore

            doc = docx.Document(str(p)) if p.exists() else docx.Document()
            doc.add_paragraph(text)
            doc.save(str(p))
            return True, f"Appended paragraph ({len(text)} chars) to '{p}'."
        except Exception as exc:
            return False, f"Failed writing Word file '{file_path}': {exc}"

    app = _get_com_app("Word.Application")
    if app is None:
        return False, "No active Word COM instance found."
    try:
        doc = app.ActiveDocument
        doc.Content.InsertAfter(text)
        return True, f"Word COM appended {len(text)} chars to '{doc.Name}'."
    except Exception as exc:
        return False, f"Word COM append failed: {exc}"


def execute_office_action(operation: str, payload_json: str = "", file_path: str = "") -> Tuple[bool, str]:
    """Unified dispatcher for UFO-style Office & File Explorer deterministic actions."""
    op = (operation or "").strip().lower()
    params: Dict[str, Any] = {}
    if payload_json:
        try:
            parsed = json.loads(payload_json)
            if isinstance(parsed, dict):
                params = parsed
        except Exception:
            params = {"text": payload_json}

    if op == "explorer_folder":
        ok, data = explorer_get_active_folder()
        return ok, json.dumps(data, ensure_ascii=False)[:320]
    if op == "excel_read":
        ok, data = excel_read_range(
            cell_range=str(params.get("range", "A1:H20")),
            sheet=str(params.get("sheet", "")),
            file_path=file_path or str(params.get("file_path", "")),
        )
        return ok, json.dumps(data, ensure_ascii=False)[:360]
    if op == "excel_write":
        cells = params.get("cells") if isinstance(params.get("cells"), dict) else params
        ok, msg = excel_write_cells(
            cells=cells,
            sheet=str(params.get("sheet", "")),
            file_path=file_path or str(params.get("file_path", "")),
        )
        return ok, msg
    if op == "word_read":
        ok, txt = word_read_text(file_path=file_path or str(params.get("file_path", "")))
        return ok, txt[:360]
    if op == "word_append":
        ok, msg = word_append_text(
            text=str(params.get("text", "")),
            file_path=file_path or str(params.get("file_path", "")),
        )
        return ok, msg
    return False, f"Unsupported office operation '{op}'. Use: explorer_folder, excel_read, excel_write, word_read, word_append."
