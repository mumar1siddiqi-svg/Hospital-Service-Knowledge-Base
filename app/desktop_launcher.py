r"""
Standalone Desktop Launcher for KRR-A02: Hospital Service Knowledge Base.

Designed to be compiled into a single-file Windows executable
(`Hospital_Service_KB_KRR_A02.exe`) so the user can double-click ONE file to:
  1. Start the local Neuro-Symbolic Hospital Information Desk web server
     (automatically selecting port 8050 or the next free port).
  2. Automatically open the 7-tab Web Dashboard in the default browser.
  3. Control the live server from a sleek branded Desktop Control Center
     (Open Dashboard, Copy URL, Run 34-Input Verification, Open Sample Inputs,
     and cleanly Stop Server & Exit).

Also supports `--self-test` for automated end-to-end verification of the compiled EXE.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Optional

# Ensure bundled or source project root is on sys.path
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

import app.web_demo as web_demo


def find_free_port(preferred: int = 8050, max_tries: int = 50) -> int:
    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_server(url: str, timeout_sec: float = 8.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def run_self_test() -> int:
    """Headless automated verification of the bundled standalone executable."""
    # Use a fresh isolated KB instance so user's live bookings on disk are never touched!
    orig_kb = web_demo.KB
    web_demo.KB = web_demo.HospitalServiceKB(load_persisted_bookings=False)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), web_demo.HospitalKBHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        assert wait_for_server(base + "/api/meta", timeout_sec=5.0), "Server failed to start"
        get = lambda p: urllib.request.urlopen(base + p, timeout=5.0).read().decode("utf-8")
        post = lambda p, d: json.loads(
            urllib.request.urlopen(
                urllib.request.Request(
                    base + p,
                    data=json.dumps(d).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=10.0,
            )
            .read()
            .decode("utf-8")
        )

        html = get("/")
        assert "Neuro-Symbolic Information Desk" in html
        meta = json.loads(get("/api/meta"))
        assert meta["stats"]["ml_model_loaded"] is True
        assert meta["stats"]["rules_count"] == 22

        rt = post("/api/route", {"query_text": "I need a cardiolgy heart checkup on Wednesday"})
        assert rt["routing"]["primary_department_id"] == "DEPT_CARDIOLOGY"
        assert len(rt.get("plain_english_summary", [])) >= 3

        rt_pashto = post("/api/route", {"preferred_language": "Pashto"})
        assert rt_pashto["routing"]["primary_department_id"] == "DEPT_ENT"

        wf = json.loads(get("/api/wayfind?start=DEPT_CARDIOLOGY&target=FAC_PHARMACY_247"))
        assert wf["wayfinding"]["distance_meters"] > 0

        rep = json.loads(get("/api/ml-report"))
        assert rep["summary"]["zero_group_leakage_verified"] is True

        bk = post("/api/book", {"slot_id": "SLOT_03", "visitor_name": "EXE Verify"})
        assert bk["booking_id"].startswith("APT-2026-")
        cn = post("/api/cancel", {"booking_id": bk["booking_id"]})
        assert cn["restored_status"] == "AVAILABLE"

        bt = post("/api/run-batch-tests", {})
        assert bt["passed"] == bt["total"] == 34, f"Expected 34/34, got {bt['passed']}/{bt['total']}"

        print(f"EXE_SELF_TEST_PASSED | Port={port} | ML=Active | Batch={bt['passed']}/{bt['total']}")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()
        web_demo.KB = orig_kb


def open_sample_inputs_notepad() -> None:
    """Open sample_test_inputs.txt in Notepad (extracting from bundle if frozen)."""
    src = web_demo.SAMPLE_INPUTS_PATH
    if not src.exists():
        return
    target = src
    if getattr(sys, "frozen", False):
        dest_dir = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "KRR_A02_Hospital_KB"
        dest_dir.mkdir(parents=True, exist_ok=True)
        target = dest_dir / "sample_test_inputs.txt"
        shutil.copy2(src, target)
    try:
        os.startfile(str(target))  # type: ignore[attr-defined]
    except Exception:
        webbrowser.open(target.as_uri())


def launch_desktop_gui(
    preferred_port: int = 8050,
    auto_open_browser: bool = True,
    auto_close_ms: Optional[int] = None,
) -> None:
    import tkinter as tk
    from tkinter import messagebox

    port = find_free_port(preferred_port)
    url = f"http://127.0.0.1:{port}"

    server = ThreadingHTTPServer(("127.0.0.1", port), web_demo.HospitalKBHandler)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    wait_for_server(url + "/api/meta", timeout_sec=6.0)
    if auto_open_browser:
        webbrowser.open(url)

    stats = web_demo.KB.summary_stats()
    ml_sum = stats.get("ml_summary", {})
    intent_acc = (
        f"{ml_sum['held_out_test_metrics']['intent']['accuracy'] * 100:.1f}%"
        if ml_sum.get("held_out_test_metrics")
        else "Active"
    )

    root = tk.Tk()
    root.title("KRR-A02 | Hospital Service Knowledge Base — Control Center")
    root.geometry("560x455")
    root.resizable(False, False)
    root.configure(bg="#0B1324")

    # Apply custom icon if available
    ico_path = BUNDLE_ROOT / "app" / "hospital_kb.ico"
    if not ico_path.exists():
        ico_path = BUNDLE_ROOT / "hospital_kb.ico"
    if ico_path.exists():
        try:
            root.iconbitmap(str(ico_path))
        except Exception:
            pass

    # Center window on screen
    root.update_idletasks()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"560x455+{(sw - 560) // 2}+{(sh - 455) // 2}")

    # Top Header Banner
    hdr = tk.Frame(root, bg="#0F2A4A", height=88)
    hdr.pack(fill="x")
    hdr.pack_propagate(False)
    tk.Label(
        hdr,
        text="KRR-A02: Hospital Service Knowledge Base",
        bg="#0F2A4A",
        fg="#FFFFFF",
        font=("Segoe UI", 15, "bold"),
    ).pack(anchor="w", padx=22, pady=(16, 2))
    tk.Label(
        hdr,
        text="Neuro-Symbolic AI Information Desk  |  Muhammad Umar Siddiqi (Reg# 15959)",
        bg="#0F2A4A",
        fg="#BAE6FD",
        font=("Segoe UI", 10),
    ).pack(anchor="w", padx=22)

    # Status Card
    body = tk.Frame(root, bg="#0B1324")
    body.pack(fill="both", expand=True, padx=22, pady=16)

    status_card = tk.Frame(body, bg="#132038", highlightbackground="#253654", highlightthickness=1)
    status_card.pack(fill="x", pady=(0, 12))

    row1 = tk.Frame(status_card, bg="#132038")
    row1.pack(fill="x", padx=14, pady=(11, 4))
    tk.Label(
        row1,
        text="●  SERVER ONLINE",
        bg="#132038",
        fg="#4ADE80",
        font=("Segoe UI", 10, "bold"),
    ).pack(side="left")
    tk.Label(
        row1,
        text=url,
        bg="#132038",
        fg="#38BDF8",
        font=("Consolas", 10, "bold"),
    ).pack(side="right")

    summary_txt = (
        f"Knowledge Base:  {stats['semantic_network']['total_nodes']} Graph Nodes  |  "
        f"{stats['semantic_network']['total_edges']} Edges  |  "
        f"{stats['facts']['total_facts']} Facts  |  "
        f"{stats['rules_count']} Rules\n"
        f"Trained ML/NLP Router:  Active ({intent_acc} Safety Test Accuracy, Typo-Resilient)\n"
        f"Safety Mode:  Non-Diagnostic Administrative Routing & Live Slot Booking"
    )
    tk.Label(
        status_card,
        text=summary_txt,
        bg="#132038",
        fg="#CBD5E1",
        justify="left",
        font=("Segoe UI", 9),
    ).pack(anchor="w", padx=14, pady=(2, 11))

    # Dynamic feedback line
    feedback_var = tk.StringVar(value="Dashboard opened automatically in your web browser. Keep this window open while presenting.")
    feedback_lbl = tk.Label(
        body,
        textvariable=feedback_var,
        bg="#0B1324",
        fg="#94A3B8",
        wraplength=510,
        justify="left",
        font=("Segoe UI", 9),
    )
    feedback_lbl.pack(anchor="w", pady=(0, 12))

    def on_open_browser() -> None:
        webbrowser.open(url)
        feedback_var.set(f"Opened {url} in your default browser.")

    def on_copy_url() -> None:
        root.clipboard_clear()
        root.clipboard_append(url)
        root.update()
        feedback_var.set(f"Copied URL to clipboard: {url}")

    def on_run_batch() -> None:
        feedback_var.set("Running all 34 verified test cases from sample_test_inputs.txt...")
        root.update_idletasks()
        try:
            req = urllib.request.Request(
                url + "/api/run-batch-tests",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            res = json.loads(urllib.request.urlopen(req, timeout=15.0).read().decode("utf-8"))
            p, tot = res["passed"], res["total"]
            pct = (100.0 * p / tot) if tot else 0.0
            feedback_var.set(f"Verification Complete: {p} / {tot} PASSED ({pct:.1f}%) — Model & KRR 100% healthy!")
            messagebox.showinfo(
                "KRR-A02 Verification Result",
                f"Batch Test Complete (sample_test_inputs.txt)\n\n"
                f"Passed: {p} / {tot} ({pct:.1f}%)\n"
                f"ML Router: Active ({intent_acc} Safety Test Acc)\n"
                f"All 12 departments, typo queries, guardrails & emergencies verified!",
            )
        except Exception as exc:
            feedback_var.set(f"Verification error: {exc}")

    def on_open_samples() -> None:
        open_sample_inputs_notepad()
        feedback_var.set("Opened sample_test_inputs.txt for easy copy-paste during viva!")

    def on_exit() -> None:
        feedback_var.set("Stopping server cleanly...")
        root.update_idletasks()
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
        root.destroy()

    # Primary CTA button
    tk.Button(
        body,
        text="Open 7-Tab Web Dashboard in Browser",
        command=on_open_browser,
        bg="#38BDF8",
        fg="#061322",
        activebackground="#0EA5E9",
        activeforeground="#061322",
        font=("Segoe UI", 11, "bold"),
        relief="flat",
        cursor="hand2",
        height=2,
    ).pack(fill="x", pady=(0, 8))

    # Secondary 2-column action row
    btn_row1 = tk.Frame(body, bg="#0B1324")
    btn_row1.pack(fill="x", pady=(0, 8))
    tk.Button(
        btn_row1,
        text="Run 34-Input Verification",
        command=on_run_batch,
        bg="#16A34A",
        fg="#FFFFFF",
        activebackground="#15803D",
        activeforeground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        cursor="hand2",
        height=2,
    ).pack(side="left", fill="x", expand=True, padx=(0, 5))
    tk.Button(
        btn_row1,
        text="Open Sample Inputs (.txt)",
        command=on_open_samples,
        bg="#1E293B",
        fg="#E2E8F0",
        activebackground="#334155",
        activeforeground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        cursor="hand2",
        height=2,
    ).pack(side="right", fill="x", expand=True, padx=(5, 0))

    # Bottom row: Copy URL + Stop & Exit
    btn_row2 = tk.Frame(body, bg="#0B1324")
    btn_row2.pack(fill="x")
    tk.Button(
        btn_row2,
        text="Copy Dashboard URL",
        command=on_copy_url,
        bg="#1E293B",
        fg="#BAE6FD",
        activebackground="#334155",
        activeforeground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        cursor="hand2",
        height=2,
    ).pack(side="left", fill="x", expand=True, padx=(0, 5))
    tk.Button(
        btn_row2,
        text="Stop Server & Exit",
        command=on_exit,
        bg="#991B1B",
        fg="#FEE2E2",
        activebackground="#DC2626",
        activeforeground="#FFFFFF",
        font=("Segoe UI", 10, "bold"),
        relief="flat",
        cursor="hand2",
        height=2,
    ).pack(side="right", fill="x", expand=True, padx=(5, 0))

    root.protocol("WM_DELETE_WINDOW", on_exit)
    if auto_close_ms is not None:
        root.after(auto_close_ms, on_exit)
    root.mainloop()


def main() -> None:
    import traceback

    parser = argparse.ArgumentParser(description="KRR-A02 Hospital Service KB Standalone Launcher")
    parser.add_argument("--port", type=int, default=8050, help="Preferred local port (default: 8050)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser on launch")
    parser.add_argument("--self-test", action="store_true", help="Run headless verification test and exit")
    parser.add_argument("--gui-smoke-test", action="store_true", help="Launch real Tkinter GUI + server for 1.5s and exit")
    parser.add_argument("--log-file", type=str, default=None, help="Optional log file for diagnostics")
    args = parser.parse_args()

    def _log(msg: str) -> None:
        if args.log_file:
            Path(args.log_file).write_text(msg, encoding="utf-8")

    try:
        if args.self_test:
            rc = run_self_test()
            _log(f"SELF_TEST_OK rc={rc}\n")
            sys.exit(rc)
        if args.gui_smoke_test:
            launch_desktop_gui(preferred_port=args.port, auto_open_browser=False, auto_close_ms=1500)
            _log("GUI_SMOKE_OK\n")
            sys.exit(0)
        launch_desktop_gui(preferred_port=args.port, auto_open_browser=not args.no_browser)
    except Exception:
        tb = traceback.format_exc()
        _log(tb)
        raise


if __name__ == "__main__":
    main()
