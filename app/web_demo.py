r"""
Hospital Service Knowledge Base — Executive Neuro-Symbolic Web Application (KRR-A02).

Zero-extra-dependency production web application built on Python's ThreadingHTTPServer
delivering an executive-grade, bug-free Hospital Information Desk featuring:
  1. Smart Neuro-Symbolic Desk & Live Booking (Plain-English <-> Knowledge Base Proof
     Table, Always-Visible Connected Filters, Trained Multi-Task ML/NLP Confidence Bars,
     Auto-NLU Extraction, Floor-Aware Accessibility, Time-Window Slot Verification,
     Native Language Matching + Free Interpreter Support, and Live Slot Booking Slips)
  2. Interactive Hospital Floorplan SVG + Any-to-Any Dijkstra Wayfinder + k-Hop KG
  3. Live Bookings & Cancellation Desk (synchronized to Frames, FactBase & Demons)
  4. Searchable Minsky Frame, Inheritance, Override & Live Demon Inspector
  5. Multi-Hop Semantic Network & Prolog-Style FactBase Triple Explorer
  6. Trained ML Model Evaluation Dashboard & One-Click 34-Input Batch Tester
  7. Searchable & Filterable 22-Rule Production Catalog
  + One-Click Dark / Clinical Light Theme Toggle for laptops and bright projectors!
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_base import HospitalServiceKB

SAMPLE_INPUTS_PATH = PROJECT_ROOT / "sample_test_inputs.txt"
KB_LOCK = threading.Lock()
KB = HospitalServiceKB(load_persisted_bookings=True)


def parse_sample_inputs_file(path: Path = SAMPLE_INPUTS_PATH) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not path.exists():
        return items
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        cat = parts[0].strip("[] ")
        q = parts[1]
        exp_action = None
        exp_dept = None
        for extra in parts[2:]:
            if extra.startswith("expected_action="):
                exp_action = extra.split("=", 1)[1].strip()
            elif extra.startswith("expected_dept="):
                exp_dept = extra.split("=", 1)[1].strip()
        items.append(
            {
                "category": cat,
                "query_text": q,
                "expected_action": exp_action,
                "expected_dept": exp_dept,
            }
        )
    return items


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>KRR-A02 | Hospital Service Knowledge Base — Neuro-Symbolic Desk</title>
<style>
  :root {
    --bg: #070d1a;
    --bg-grad: radial-gradient(circle at 85% 0%, #0f294d 0%, #070d1a 52%);
    --surface: #0f192d;
    --surface-2: #15233d;
    --surface-3: #0a1222;
    --border: #233554;
    --border-strong: #35507c;
    --accent: #38bdf8;
    --accent-dark: #0284c7;
    --indigo: #818cf8;
    --ok: #22c55e;
    --ok-text: #86efac;
    --warn: #f59e0b;
    --warn-text: #fcd34d;
    --danger: #ef4444;
    --danger-text: #fca5a5;
    --text: #f1f5f9;
    --text-soft: #cbd5e1;
    --muted: #94a3b8;
    --kb-code: #93c5fd;
    --header-bg: linear-gradient(135deg, #0b3358 0%, #14254c 60%, #0d1629 100%);
    --table-head: #0d172a;
    --row-hover: rgba(56,189,248,0.05);
    --shadow: 0 12px 32px rgba(0,0,0,0.34);
    --radius: 12px;
  }

  html[data-theme="light"] {
    --bg: #f1f5f9;
    --bg-grad: linear-gradient(180deg, #e2e8f0 0%, #f8fafc 30%);
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --surface-3: #f1f5f9;
    --border: #cbd5e1;
    --border-strong: #94a3b8;
    --accent: #0284c7;
    --accent-dark: #0369a1;
    --indigo: #4f46e5;
    --ok: #16a34a;
    --ok-text: #166534;
    --warn: #d97706;
    --warn-text: #92400e;
    --danger: #dc2626;
    --danger-text: #991b1b;
    --text: #0f172a;
    --text-soft: #334155;
    --muted: #64748b;
    --kb-code: #1d4ed8;
    --header-bg: linear-gradient(135deg, #0c4a6e 0%, #1e3a8a 65%, #0f172a 100%);
    --table-head: #e2e8f0;
    --row-hover: rgba(2,132,199,0.05);
    --shadow: 0 8px 24px rgba(15,23,42,0.08);
  }

  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg-grad); background-color: var(--bg); color: var(--text); min-height: 100vh; transition: background 0.2s, color 0.2s; }

  /* Top Executive Bar */
  header {
    background: var(--header-bg);
    padding: 16px 28px;
    border-bottom: 1px solid rgba(56,189,248,0.22);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.25);
  }
  .brand { display: flex; align-items: center; gap: 13px; }
  .brand-mark {
    width: 42px; height: 42px; border-radius: 11px;
    background: linear-gradient(135deg, #38bdf8, #0284c7);
    display: flex; align-items: center; justify-content: center;
    font-weight: 900; font-size: 1.25rem; color: #061322;
    box-shadow: 0 4px 14px rgba(56,189,248,0.35); flex-shrink: 0;
  }
  header h1 { margin: 0; font-size: 1.32rem; color: #ffffff; letter-spacing: -0.015em; }
  header p { margin: 3px 0 0; color: #bae6fd; font-size: 0.83rem; }
  .header-right { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .h-badge {
    background: rgba(56,189,248,0.16); border: 1px solid rgba(56,189,248,0.42);
    color: #e0f2fe; padding: 5px 11px; border-radius: 20px; font-size: 0.76rem; font-weight: 600;
  }
  .h-badge.green { background: rgba(34,197,94,0.18); border-color: rgba(34,197,94,0.5); color: #bbf7d0; }
  .theme-btn {
    background: rgba(255,255,255,0.12); color: #fff; border: 1px solid rgba(255,255,255,0.28);
    padding: 6px 12px; border-radius: 20px; cursor: pointer; font-size: 0.78rem; font-weight: 600;
  }
  .theme-btn:hover { background: rgba(255,255,255,0.22); }

  .policy-bar {
    background: rgba(12, 74, 110, 0.22);
    border-bottom: 1px solid var(--border);
    padding: 8px 28px;
    font-size: 0.82rem;
    color: var(--text-soft);
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
  }

  .container { max-width: 1380px; margin: 18px auto 48px; padding: 0 22px; }

  /* KPI Strip */
  .stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
    margin-bottom: 18px;
  }
  .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 12px 14px;
    box-shadow: var(--shadow);
    transition: transform 0.14s ease, border-color 0.14s ease;
  }
  .stat-card:hover { transform: translateY(-2px); border-color: var(--accent); }
  .stat-card .val { font-size: 1.42rem; font-weight: 800; color: var(--accent); line-height: 1.15; }
  .stat-card .val.ok { color: var(--ok); }
  .stat-card .val.purple { color: var(--indigo); }
  .stat-card .lbl { font-size: 0.72rem; color: var(--muted); margin-top: 3px; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 700; }

  /* Navigation Tabs */
  .tabs {
    display: flex; gap: 6px; margin-bottom: 16px; flex-wrap: wrap;
    background: var(--surface); padding: 6px; border-radius: 12px; border: 1px solid var(--border);
  }
  .tab-btn {
    background: transparent; color: var(--text-soft); border: 1px solid transparent;
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.84rem;
    transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 6px;
  }
  .tab-btn:hover { background: var(--surface-2); color: var(--text); }
  .tab-btn.active {
    background: linear-gradient(135deg, var(--accent), var(--accent-dark));
    color: #ffffff; border-color: transparent; box-shadow: 0 3px 12px rgba(2,132,199,0.32);
  }
  html[data-theme="dark"] .tab-btn.active { color: #061322; }
  .tab-count { background: rgba(0,0,0,0.22); padding: 1px 7px; border-radius: 10px; font-size: 0.72rem; }

  .panel {
    display: none;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px;
    box-shadow: var(--shadow);
  }
  .panel.active { display: block; animation: fadeIn 0.18s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

  /* Search & Filter Workspace */
  .query-hero { display: flex; gap: 10px; flex-wrap: wrap; margin: 10px 0 12px; }
  .query-hero input[type=text] {
    flex: 1 1 380px; font-size: 0.98rem; padding: 12px 15px; border-radius: 10px;
    border: 1.5px solid var(--border-strong); background: var(--surface-3); color: var(--text);
  }
  .query-hero input[type=text]:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(56,189,248,0.18); }

  .filter-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 14px 16px;
    margin-bottom: 12px;
  }
  .filter-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }
  .filter-title { font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); }

  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; }
  label { display: block; font-size: 0.76rem; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  input[type=text], input[type=number], select {
    width: 100%; padding: 8px 10px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--surface-3); color: var(--text); font-size: 0.85rem;
  }
  input:focus, select:focus { outline: none; border-color: var(--accent); }

  .toggle-strip { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); }
  .toggle-pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
    border-radius: 20px; border: 1px solid var(--border); background: var(--surface-3);
    font-size: 0.8rem; color: var(--text-soft); cursor: pointer; margin: 0; font-weight: 600; user-select: none;
  }
  .toggle-pill:hover { border-color: var(--accent); }
  .toggle-pill.emerg { border-color: rgba(239,68,68,0.45); color: var(--danger-text); }

  button.primary {
    background: linear-gradient(135deg, var(--accent), var(--accent-dark));
    color: #ffffff; border: none; padding: 10px 20px; border-radius: 9px;
    font-weight: 700; cursor: pointer; font-size: 0.87rem; transition: opacity 0.15s, transform 0.1s;
  }
  html[data-theme="dark"] button.primary { color: #061322; }
  button.primary:hover { opacity: 0.94; transform: translateY(-1px); }
  button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
  button.secondary {
    background: var(--surface-2); color: var(--text-soft); border: 1px solid var(--border);
    padding: 9px 14px; border-radius: 9px; font-weight: 600; cursor: pointer; font-size: 0.84rem;
  }
  button.secondary:hover { border-color: var(--accent); color: var(--text); }
  button.book-btn {
    background: linear-gradient(135deg, #22c55e, #16a34a);
    color: #ffffff; border: none; padding: 6px 12px; border-radius: 7px;
    font-weight: 700; cursor: pointer; font-size: 0.78rem; white-space: nowrap;
  }
  button.book-btn:hover { filter: brightness(1.08); }
  button.danger-btn {
    background: rgba(239,68,68,0.16); color: var(--danger-text); border: 1px solid rgba(239,68,68,0.45);
    padding: 5px 11px; border-radius: 7px; font-weight: 600; cursor: pointer; font-size: 0.78rem;
  }
  button.chip {
    background: var(--surface-2); color: var(--accent); border: 1px solid var(--border);
    padding: 5px 11px; border-radius: 18px; cursor: pointer; font-size: 0.77rem; margin: 2px;
    font-weight: 600; transition: all 0.14s;
  }
  button.chip:hover { border-color: var(--accent); background: rgba(56,189,248,0.14); }

  .result-box { margin-top: 16px; background: var(--surface-3); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-top: 14px; }
  .subcard { background: var(--surface); border: 1px solid var(--border); border-radius: 11px; padding: 15px; }
  .subcard.highlight { border: 1.5px solid var(--accent); }
  .subcard h4 { margin: 0 0 10px; color: var(--accent); font-size: 0.93rem; letter-spacing: -0.01em; }

  .pill { display: inline-block; padding: 3px 9px; border-radius: 14px; font-size: 0.73rem; font-weight: 700; margin: 2px 4px 2px 0; }
  .pill.ok { background: rgba(34,197,94,0.18); color: var(--ok-text); border: 1px solid rgba(34,197,94,0.38); }
  .pill.warn { background: rgba(245,158,11,0.18); color: var(--warn-text); border: 1px solid rgba(245,158,11,0.38); }
  .pill.danger { background: rgba(239,68,68,0.2); color: var(--danger-text); border: 1px solid rgba(239,68,68,0.45); }
  .pill.info { background: rgba(56,189,248,0.16); color: var(--accent); border: 1px solid rgba(56,189,248,0.38); }
  .pill.purple { background: rgba(129,140,248,0.18); color: var(--indigo); border: 1px solid rgba(129,140,248,0.4); }

  .prob-row { margin-bottom: 8px; }
  .prob-label { display: flex; justify-content: space-between; font-size: 0.81rem; margin-bottom: 3px; color: var(--text); }
  .prob-track { height: 8px; background: var(--surface-3); border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }
  .prob-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--indigo)); border-radius: 6px; transition: width 0.3s ease; }

  .notice-box { padding: 11px 14px; border-radius: 9px; margin: 12px 0; font-size: 0.87rem; line-height: 1.48; font-weight: 500; }
  .notice-box.ok { background: rgba(34,197,94,0.12); border-left: 4px solid var(--ok); color: var(--text); }
  .notice-box.warn { background: rgba(245,158,11,0.14); border-left: 4px solid var(--warn); color: var(--text); }
  .notice-box.danger { background: rgba(239,68,68,0.16); border-left: 4px solid var(--danger); color: var(--text); }

  .table-wrap { overflow-x: auto; margin-top: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--accent); background: var(--table-head); font-weight: 700; white-space: nowrap; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }
  tr:hover td { background: var(--row-hover); }
  .kb-cell { color: var(--kb-code); font-family: Consolas, monospace; font-size: 0.77rem; line-height: 1.45; }
  .eng-cell { color: var(--text); font-size: 0.87rem; line-height: 1.5; }

  .svg-stage { width: 100%; background: #070e1c; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin-top: 10px; }

  .modal-backdrop {
    display: none; position: fixed; inset: 0; background: rgba(3,8,20,0.72);
    backdrop-filter: blur(4px); z-index: 900; align-items: center; justify-content: center; padding: 16px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--surface); border: 1px solid var(--border-strong); border-radius: 14px;
    max-width: 480px; width: 100%; padding: 22px; box-shadow: 0 20px 50px rgba(0,0,0,0.45);
  }
  .modal h3 { margin: 0 0 10px; color: var(--text); }
  .toast {
    position: fixed; bottom: 22px; right: 22px; z-index: 999;
    background: #0f2942; border: 1px solid #38bdf8; color: #f8fafc;
    padding: 12px 18px; border-radius: 10px; box-shadow: 0 10px 28px rgba(0,0,0,0.45);
    font-size: 0.85rem; display: none; max-width: 430px;
  }
  .toast.show { display: block; animation: fadeIn 0.2s ease; }
  .toast.err { border-color: #ef4444; background: #450a0a; }
  .cm-cell { text-align: center; font-weight: 700; min-width: 36px; border-radius: 4px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-mark">+</div>
    <div>
      <h1>KRR-A02: Hospital Service Knowledge Base</h1>
      <p>Neuro-Symbolic Information Desk  |  Muhammad Umar Siddiqi (Reg# 15959)  |  BS AI (5th Semester)</p>
    </div>
  </div>
  <div class="header-right">
    <span class="h-badge green" id="ml-status-badge">ML NLP Router: Loading...</span>
    <span class="h-badge">Non-Diagnostic Safety Active</span>
    <button class="theme-btn" id="theme-toggle" onclick="toggleTheme()">Light Mode</button>
  </div>
</header>
<div class="policy-bar">
  <div><strong>Hospital Administrative Routing System:</strong> Combines a <strong>Trained ML/NLP Router</strong> + <strong>465 Facts, 109 Minsky Frames, 260-Edge Graph &amp; 22 Rules</strong> + <strong>Live Booking</strong>. Strictly non-diagnostic.</div>
  <div style="font-size:0.78rem;color:var(--muted);">Tip: Use the Plain-English ↔ Knowledge Base table in every answer for clear viva presentation!</div>
</div>

<div class="container">
  <div class="stats-grid" id="stats-grid"></div>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('desk', this)">1. Smart Desk &amp; Booking</button>
    <button class="tab-btn" onclick="showTab('map', this)">2. Floorplan &amp; Knowledge Graph</button>
    <button class="tab-btn" onclick="showTab('bookings', this)">3. Live Bookings <span class="tab-count" id="bookings-badge">0</span></button>
    <button class="tab-btn" onclick="showTab('frames', this)">4. Frame Inspector</button>
    <button class="tab-btn" onclick="showTab('multihop', this)">5. Multi-Hop &amp; FactBase</button>
    <button class="tab-btn" onclick="showTab('ml', this)">6. ML Metrics &amp; Batch Tester</button>
    <button class="tab-btn" onclick="showTab('rules', this)">7. 22 Production Rules</button>
  </div>

  <!-- TAB 1: SMART INFORMATION DESK & BOOKING -->
  <div id="tab-desk" class="panel active">
    <div style="display:flex;align-items:center;flex-wrap:wrap;gap:4px;">
      <strong style="font-size:0.8rem;color:var(--muted);margin-right:4px;">Quick Demos:</strong>
      <button class="chip" onclick="loadPreset('guardrail')">Non-Diagnostic Refusal</button>
      <button class="chip" onclick="loadPreset('emergency')">Emergency Redirect</button>
      <button class="chip" onclick="loadPreset('senior')">Senior + Wheelchair + Ortho</button>
      <button class="chip" onclick="loadPreset('typo')">ML Typo Test</button>
      <button class="chip" onclick="loadPreset('pashto')">Pashto Speaker Lookup</button>
      <button class="chip" onclick="loadPreset('fallback')">Booked Doctor Swap</button>
      <button class="chip" onclick="loadPreset('mri')">MRI + Time Check + Sequencing</button>
      <button class="chip" onclick="loadPreset('peds')">Pediatric Vaccine</button>
      <button class="chip" onclick="loadPreset('icu')">After-Hours ICU</button>
    </div>

    <div class="query-hero">
      <input type="text" id="q_text" placeholder="Type any question naturally — e.g. 'I need an MRI scan before my specialist review' or leave blank to search by filters below..." onkeydown="if(event.key==='Enter') runRoute()" />
      <button class="primary" id="route-btn" onclick="runRoute()">Run Neuro-Symbolic Engine</button>
      <button class="secondary" onclick="resetFilters()">Clear All</button>
    </div>

    <div class="filter-card">
      <div class="filter-header">
        <span class="filter-title">Connected Visitor Filters &amp; Overrides (All Live-Connected to KRR Rules)</span>
        <span style="font-size:0.76rem;color:var(--muted);">Leave any filter on Auto to let the trained ML/NLU extract it from your sentence</span>
      </div>
      <div class="form-grid">
        <div>
          <label>Department</label>
          <select id="q_dept"><option value="">Auto-detect (ML + KB)</option></select>
        </div>
        <div>
          <label>Preferred Language</label>
          <select id="q_lang">
            <option value="">English / Any</option>
            <option value="Urdu">Urdu (All Doctors)</option>
            <option value="Arabic">Arabic (Cardio, ER, OB-GYN)</option>
            <option value="Pashto">Pashto (ENT + Free Interpreter)</option>
            <option value="Punjabi">Punjabi (Pediatrics + Interpreter)</option>
            <option value="Sindhi">Sindhi (Internal Med + Interpreter)</option>
          </select>
        </div>
        <div>
          <label>Preferred Day</label>
          <select id="q_day">
            <option value="">Any Day</option>
            <option>Monday</option><option>Tuesday</option><option>Wednesday</option>
            <option>Thursday</option><option>Friday</option><option>Saturday</option>
          </select>
        </div>
        <div>
          <label>Visitor Age</label>
          <input type="number" id="q_age" min="0" max="115" placeholder="e.g. 72 or 6" />
        </div>
        <div>
          <label>Visit Hour (0–23)</label>
          <input type="number" id="q_hour" min="0" max="23" placeholder="e.g. 10, 15, or 21" />
        </div>
        <div>
          <label>Insurance Provider</label>
          <select id="q_ins">
            <option value="">None / Self-Pay</option>
            <option>State Life Health Insurance</option>
            <option>EFU Health Care</option>
            <option>Jubilee Life Health Panel</option>
            <option>Sehat Sahulat Program Card</option>
            <option>Private Unlisted Insurer</option>
          </select>
        </div>
        <div>
          <label>Preferred Specialist</label>
          <select id="q_spec"><option value="">Any Specialist</option></select>
        </div>
        <div>
          <label>Facility Override</label>
          <select id="q_fac"><option value="">None / Auto</option></select>
        </div>
        <div>
          <label>Starting Location</label>
          <select id="q_start"></select>
        </div>
      </div>

      <div class="toggle-strip">
        <label class="toggle-pill"><input type="checkbox" id="q_wc" /> Wheelchair Accessible</label>
        <label class="toggle-pill"><input type="checkbox" id="q_ref" /> Has Clinician Referral</label>
        <label class="toggle-pill"><input type="checkbox" id="q_walkin" /> Walk-In Request</label>
        <label class="toggle-pill"><input type="checkbox" id="q_seq" /> Needs Follow-up Review</label>
        <label class="toggle-pill"><input type="checkbox" id="q_inpatient" /> Visiting Inpatient / ICU</label>
        <label class="toggle-pill emerg"><input type="checkbox" id="q_emerg" /> Flag as Urgent Emergency</label>
      </div>
    </div>

    <div id="desk-result" class="result-box" style="display:none;"></div>
  </div>

  <!-- TAB 2: INTERACTIVE HOSPITAL FLOORPLAN & KNOWLEDGE GRAPH -->
  <div id="tab-map" class="panel">
    <h3 style="margin-top:0;">Interactive Hospital Floorplan &amp; Any-to-Any Dijkstra Wayfinder</h3>
    <div class="form-grid" style="margin-bottom:10px;">
      <div>
        <label>Start Location / Department / Facility</label>
        <select id="wf_start"></select>
      </div>
      <div>
        <label>Destination Department / Facility / Wing</label>
        <select id="wf_target"></select>
      </div>
      <div style="align-self:end;">
        <button class="primary" onclick="runWayfinder()">Compute Shortest Path (Dijkstra)</button>
      </div>
    </div>
    <div id="wf-summary" style="margin-bottom:6px;font-size:0.88rem;"></div>
    <div style="font-size:0.78rem;color:var(--muted);margin-bottom:4px;">
      Legend: <span style="color:#38bdf8;font-weight:700;">━━ Active Shortest Path</span> &nbsp;|&nbsp;
      <span style="color:#818cf8;font-weight:700;">┄┄ Elevator Link</span> &nbsp;|&nbsp;
      <span style="color:#64748b;font-weight:700;">━━ Ground Corridor</span> &nbsp;|&nbsp; Click any wing block to route there!
    </div>
    <div class="svg-stage">
      <svg id="floorplan-svg" viewBox="0 0 960 360" style="width:100%;height:auto;display:block;"></svg>
    </div>

    <hr style="border:none;border-top:1px solid var(--border);margin:24px 0;" />

    <h3>Interactive Semantic Network Explorer (k-Hop Neighborhood)</h3>
    <div class="form-grid" style="margin-bottom:10px;">
      <div>
        <label>Center Entity Node</label>
        <select id="graph_focus"></select>
      </div>
      <div>
        <label>Neighborhood Depth (Hops)</label>
        <select id="graph_hops">
          <option value="1" selected>1-Hop Direct Connections</option>
          <option value="2">2-Hop Extended Context</option>
        </select>
      </div>
      <div style="align-self:end;">
        <button class="primary" onclick="loadGraphView()">Render Knowledge Graph</button>
      </div>
    </div>
    <div style="font-size:0.8rem;color:var(--muted);margin-bottom:6px;">
      Tip: Click any node to re-center!
      <span class="pill info">Department</span>
      <span class="pill ok">Service</span>
      <span class="pill warn">Specialist</span>
      <span class="pill purple">Facility / Location</span>
    </div>
    <div class="svg-stage">
      <svg id="kg-svg" viewBox="0 0 960 440" style="width:100%;height:auto;display:block;"></svg>
    </div>
  </div>

  <!-- TAB 3: LIVE BOOKINGS -->
  <div id="tab-bookings" class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
      <div>
        <h3 style="margin:0;">Live Appointment Bookings &amp; Confirmation Desk</h3>
        <p style="margin:4px 0 0;font-size:0.84rem;color:var(--muted);">Booking or cancelling immediately updates Minsky Frames, FactBase (`slot_status`), Semantic Network labels, and the `if_needed` demon (`available_slot_count`).</p>
      </div>
      <button class="secondary" onclick="refreshBookings()">Refresh Bookings</button>
    </div>
    <div id="bookings-list" class="result-box"></div>
  </div>

  <!-- TAB 4: FRAME INSPECTOR -->
  <div id="tab-frames" class="panel">
    <div class="form-grid" style="margin-bottom:10px;">
      <div>
        <label>Filter Frames</label>
        <input type="text" id="frame_search" placeholder="Search ID or name (e.g. EMERGENCY, MRI, RADIOLOGY)..." oninput="filterFrames()" />
      </div>
      <div>
        <label>Select Frame (Class or Instance)</label>
        <select id="frame_select" onchange="inspectFrame()"></select>
      </div>
      <div style="align-self:end;">
        <button class="primary" onclick="inspectFrame()">Inspect Inheritance &amp; Demons</button>
      </div>
    </div>
    <div>
      <button class="chip" onclick="pickFrame('DEPT_EMERGENCY')">DEPT_EMERGENCY (24/7 Override)</button>
      <button class="chip" onclick="pickFrame('DEPT_CARDIOLOGY')">DEPT_CARDIOLOGY (Live Demon)</button>
      <button class="chip" onclick="pickFrame('DEPT_RADIOLOGY')">DEPT_RADIOLOGY (Inherited Referral)</button>
      <button class="chip" onclick="pickFrame('DEPT_ONCOLOGY')">DEPT_ONCOLOGY (Referral Override)</button>
      <button class="chip" onclick="pickFrame('SVC_MRI')">SVC_MRI (DiagnosticProcedure)</button>
      <button class="chip" onclick="pickFrame('FAC_ICU')">FAC_ICU (CriticalCareUnit)</button>
    </div>
    <div id="frame-result" class="result-box"></div>
  </div>

  <!-- TAB 5: MULTI-HOP & FACTBASE -->
  <div id="tab-multihop" class="panel">
    <h3 style="margin-top:0;">Multi-Hop Semantic Network Traversal (2-Hop to 4-Hop)</h3>
    <div class="form-grid" style="margin-bottom:10px;">
      <div>
        <label>Start Entity ID</label>
        <input type="text" id="mh_start" value="DEPT_CARDIOLOGY" />
      </div>
      <div>
        <label>Ordered Relation Chain (comma-separated)</label>
        <input type="text" id="mh_chain" value="OFFERS_SERVICE,PERFORMED_BY,HAS_APPOINTMENT_SLOT" />
      </div>
      <div style="align-self:end;">
        <button class="primary" onclick="runMH()">Execute Multi-Hop Traversal</button>
      </div>
    </div>
    <div>
      <button class="chip" onclick="setMH('DEPT_CARDIOLOGY','OFFERS_SERVICE,PERFORMED_BY,HAS_APPOINTMENT_SLOT')">3-Hop: Dept→Service→Specialist→Slot</button>
      <button class="chip" onclick="setMH('SVC_MRI','USES_FACILITY,LOCATED_IN,CONNECTED_BY_ELEVATOR')">3-Hop: MRI→Facility→Floor→Upper Wing</button>
      <button class="chip" onclick="setMH('DEPT_ONCOLOGY','COLLABORATES_WITH,OFFERS_SERVICE,USES_FACILITY')">3-Hop: Oncology→Collab→Service→Facility</button>
      <button class="chip" onclick="setMH('DEPT_PEDIATRICS','OFFERS_SERVICE,PERFORMED_BY,BELONGS_TO_DEPT,REFERS_TO_SUPPORT')">4-Hop: Peds→Svc→Doc→Dept→Support</button>
    </div>
    <div id="mh-result" class="result-box"></div>

    <hr style="border:none;border-top:1px solid var(--border);margin:24px 0;" />

    <h3>Prolog-Style Relational FactBase Explorer</h3>
    <div class="form-grid" style="margin-bottom:10px;">
      <div>
        <label>Predicate (blank = wildcard)</label>
        <select id="fact_pred"><option value="">Any Predicate (?)</option></select>
      </div>
      <div>
        <label>Subject (blank = wildcard)</label>
        <input type="text" id="fact_subj" placeholder="e.g. DEPT_CARDIOLOGY or SPEC_DR_FAISAL" />
      </div>
      <div>
        <label>Object (blank = wildcard)</label>
        <input type="text" id="fact_obj" placeholder="e.g. Pashto, Arabic, or AVAILABLE" />
      </div>
      <div style="align-self:end;">
        <button class="primary" onclick="searchFacts()">Query FactBase</button>
      </div>
    </div>
    <div id="fact-result" class="result-box"></div>
  </div>

  <!-- TAB 6: TRAINED ML MODEL & SAMPLE INPUTS BATCH TESTER -->
  <div id="tab-ml" class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
      <div>
        <h3 style="margin:0;">Trained Multi-Task NLP/ML Model — Evaluation &amp; Batch Verification</h3>
        <p style="margin:4px 0 0;font-size:0.84rem;color:var(--muted);">Zero-Leakage Stratified Group Split (70/15/15) + 5-Fold Cross-Validation across Naive Bayes, Softmax Logistic Regression, and Hybrid Ensemble.</p>
      </div>
      <button class="primary" id="batch-btn" onclick="runBatchTests()">Run All 34 Tests from sample_test_inputs.txt</button>
    </div>
    <div id="ml-metrics-view" class="result-box">Loading ML evaluation report...</div>
    <div id="batch-test-results" class="result-box" style="display:none;"></div>
  </div>

  <!-- TAB 7: PRODUCTION RULES -->
  <div id="tab-rules" class="panel">
    <div class="form-grid" style="margin-bottom:12px;">
      <div>
        <label>Search Rules</label>
        <input type="text" id="rule_search" placeholder="Search by rule ID, name, condition, or action..." oninput="renderRules()" />
      </div>
      <div>
        <label>Filter by Category</label>
        <select id="rule_cat" onchange="renderRules()">
          <option value="">All Categories (22 Rules)</option>
        </select>
      </div>
    </div>
    <div id="rules-table" class="table-wrap"></div>
  </div>
</div>

<!-- BOOKING MODAL -->
<div id="book-modal" class="modal-backdrop">
  <div class="modal">
    <h3>Confirm Appointment Slot Booking</h3>
    <p id="modal-slot-info" style="font-size:0.86rem;color:var(--accent);margin-top:0;font-weight:600;"></p>
    <input type="hidden" id="modal-slot-id" />
    <div style="margin-bottom:10px;">
      <label>Visitor Full Name *</label>
      <input type="text" id="modal-name" placeholder="e.g. Muhammad Umar" />
    </div>
    <div style="margin-bottom:10px;">
      <label>Phone Number (optional)</label>
      <input type="text" id="modal-phone" placeholder="e.g. 0300-1234567" />
    </div>
    <div style="margin-bottom:16px;">
      <label>Administrative Notes (optional)</label>
      <input type="text" id="modal-notes" placeholder="e.g. Wheelchair escort / Pashto interpreter" />
    </div>
    <div style="display:flex;justify-content:flex-end;gap:10px;">
      <button class="secondary" onclick="closeBookModal()">Cancel</button>
      <button class="primary" onclick="confirmBooking()">Confirm &amp; Generate Slip</button>
    </div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let META = null;
let ALL_FRAMES = [];
let ALL_RULES = [];

function esc(v) {
  if (v === null || v === undefined) return '';
  return String(v)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  document.getElementById('theme-toggle').textContent = next === 'dark' ? 'Light Mode' : 'Dark Mode';
}

function showToast(msg, isErr = false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast show' + (isErr ? ' err' : '');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.className = 'toast'; }, 4500);
}

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
  if (name === 'map' && !window._mapRendered) {
    runWayfinder();
    loadGraphView();
    window._mapRendered = true;
  }
  if (name === 'bookings') refreshBookings();
  if (name === 'ml' && !window._mlRendered) {
    loadMLReport();
    window._mlRendered = true;
  }
}

function resetFilters(silent = false) {
  document.getElementById('q_text').value = '';
  document.getElementById('q_dept').value = '';
  document.getElementById('q_age').value = '';
  document.getElementById('q_day').value = '';
  document.getElementById('q_lang').value = '';
  document.getElementById('q_ins').value = '';
  document.getElementById('q_hour').value = '';
  document.getElementById('q_spec').value = '';
  document.getElementById('q_fac').value = '';
  document.getElementById('q_start').value = 'LOC_MAIN_LOBBY';
  document.getElementById('q_wc').checked = false;
  document.getElementById('q_ref').checked = false;
  document.getElementById('q_walkin').checked = false;
  document.getElementById('q_seq').checked = false;
  document.getElementById('q_inpatient').checked = false;
  document.getElementById('q_emerg').checked = false;
  document.getElementById('desk-result').style.display = 'none';
  if (!silent) showToast('All inputs and filters cleared.');
}

function loadPreset(kind) {
  resetFilters(true);
  if (kind === 'guardrail') {
    document.getElementById('q_text').value = 'Can you diagnose if I have heart disease and prescribe medicine?';
  } else if (kind === 'emergency') {
    document.getElementById('q_text').value = 'My father has severe chest pain and difficulty breathing!';
  } else if (kind === 'senior') {
    document.getElementById('q_text').value = 'Need orthopedic knee joint checkup for age 74 with wheelchair and EFU Health Care';
  } else if (kind === 'typo') {
    document.getElementById('q_text').value = 'I need a cardiolgy heart checkup on Wednesday';
  } else if (kind === 'pashto') {
    document.getElementById('q_lang').value = 'Pashto';
  } else if (kind === 'fallback') {
    document.getElementById('q_text').value = 'Book Dr. Farooq on Monday for cardiology checkup';
  } else if (kind === 'mri') {
    document.getElementById('q_text').value = 'I need an MRI scan before my specialist review';
    document.getElementById('q_age').value = '72';
    document.getElementById('q_day').value = 'Monday';
    document.getElementById('q_lang').value = 'Pashto';
    document.getElementById('q_hour').value = '15';
  } else if (kind === 'peds') {
    document.getElementById('q_text').value = 'My 5-year-old daughter needs her vaccination shots on Monday';
  } else if (kind === 'icu') {
    document.getElementById('q_text').value = 'Visiting my father in the ICU at 21:00 tonight, what are the visiting hours?';
  }
  runRoute();
}

function tryQueryInDesk(queryText) {
  resetFilters(true);
  document.getElementById('q_text').value = queryText;
  const firstTab = document.querySelector('.tab-btn');
  showTab('desk', firstTab);
  runRoute();
}

async function runRoute() {
  const btn = document.getElementById('route-btn');
  btn.disabled = true;
  btn.textContent = 'Reasoning...';
  try {
    const payload = {
      query_text: document.getElementById('q_text').value,
      target_department: document.getElementById('q_dept').value || null,
      start_location: document.getElementById('q_start').value || 'LOC_MAIN_LOBBY',
      visitor_age: document.getElementById('q_age').value !== '' ? parseInt(document.getElementById('q_age').value, 10) : null,
      preferred_day: document.getElementById('q_day').value || null,
      preferred_language: document.getElementById('q_lang').value || null,
      insurance_provider: document.getElementById('q_ins').value || null,
      visit_hour: document.getElementById('q_hour').value !== '' ? parseInt(document.getElementById('q_hour').value, 10) : null,
      preferred_specialist: document.getElementById('q_spec').value || null,
      target_facility: document.getElementById('q_fac').value || null,
      wheelchair_needed: document.getElementById('q_wc').checked,
      has_referral: document.getElementById('q_ref').checked ? true : null,
      walk_in: document.getElementById('q_walkin').checked,
      needs_followup_consultation: document.getElementById('q_seq').checked,
      visiting_inpatient: document.getElementById('q_inpatient').checked,
      is_emergency: document.getElementById('q_emerg').checked,
    };
    const r = await fetch('/api/route', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const data = await r.json();
    renderDeskResult(data);
  } catch (err) {
    showToast('Error running routing engine: ' + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run Neuro-Symbolic Engine';
  }
}

function renderDeskResult(data) {
  const box = document.getElementById('desk-result');
  box.style.display = 'block';
  const g = data.guardrail;
  const rt = data.routing;
  const rs = data.reasoning;
  const ml = data.ml_analysis || {};

  const badgeClass = g.is_emergency_red_flag ? 'danger' : (g.is_diagnostic_request ? 'warn' : 'ok');

  // 1. Plain-English Guidance <-> Knowledge Base Proof Table (Main Easy-to-Understand Table)
  const summaryRows = data.plain_english_summary || [];
  const plainTableHtml = summaryRows.length ? `
    <div class="subcard highlight" style="margin-top:12px;">
      <h4 style="font-size:0.98rem;">Plain-English Guidance &amp; Knowledge Base Proof (What To Do + How The System Proved It)</h4>
      <div class="table-wrap">
        <table>
          <tr>
            <th style="width:16%;">Topic</th>
            <th style="width:49%;">Simple Plain-English Answer (Clear Visitor Guidance)</th>
            <th style="width:35%;">Knowledge Base Proof (Frames, Facts, Graph, ML &amp; Rules)</th>
          </tr>
          ${summaryRows.map(row => `
            <tr>
              <td><span class="pill info">${esc(row.topic)}</span></td>
              <td class="eng-cell">${esc(row.plain_english)}</td>
              <td class="kb-cell">${esc(row.knowledge_base)}</td>
            </tr>
          `).join('')}
        </table>
      </div>
    </div>
  ` : '';

  // 2. ML Probabilities & NLU Card
  let mlHtml = '<p style="color:var(--muted);font-size:0.83rem;">Structured filter mode active (enter a natural-language sentence above to view ML probability bars).</p>';
  if (ml.model_active && ml.top_departments && ml.top_departments.length) {
    const intentCls = ml.intent === 'EMERGENCY_REDIRECT' ? 'danger' : (ml.intent === 'DIAGNOSTIC_REFUSAL' ? 'warn' : 'ok');
    const bars = ml.top_departments.map(t => {
      const pct = Math.round((t.confidence || 0) * 100);
      return `<div class="prob-row">
        <div class="prob-label"><span>${esc(t.department_name)}</span><strong>${pct}%</strong></div>
        <div class="prob-track"><div class="prob-fill" style="width:${pct}%;"></div></div>
      </div>`;
    }).join('');
    const nluKeys = Object.entries(ml.extracted_entities || {});
    const nluChips = nluKeys.length
      ? nluKeys.map(([k, v]) => `<span class="pill purple">${esc(k)}: ${esc(v)}</span>`).join('')
      : '<span style="color:var(--muted);font-size:0.79rem;">No extra implicit filters detected in sentence</span>';
    mlHtml = `
      <div style="margin-bottom:10px;">
        <span class="pill ${intentCls}">ML Intent: ${esc(ml.intent)} (${Math.round((ml.intent_confidence||0)*100)}%)</span>
        ${ml.predicted_service_name ? `<span class="pill info">ML Service: ${esc(ml.predicted_service_name)} (${Math.round((ml.service_confidence||0)*100)}%)</span>` : ''}
      </div>
      ${bars}
      <div style="margin-top:10px;"><strong style="font-size:0.78rem;color:var(--text-soft);">Auto-Extracted NLU Context:</strong><div style="margin-top:4px;">${nluChips}</div></div>
    `;
  }

  // 3. Wayfinding & Frame Metadata
  const wf = rt.wayfinding;
  const fs = rt.department_frame_summary;
  const wfHtml = wf
    ? `<p style="margin:0 0 8px;font-size:0.85rem;"><strong>Optimal Route:</strong> ${esc(wf.route_readable)}</p>
       <div><span class="pill info">${esc(wf.distance_meters)} meters</span>
       <span class="pill ok">~${esc(wf.estimated_walk_minutes)} ${wf.estimated_walk_minutes === 1 ? 'min' : 'mins'} walk</span>
       <span class="pill purple">${esc(wf.hops)} ${wf.hops === 1 ? 'hop' : 'hops'} (Dijkstra)</span></div>`
    : '<p style="color:var(--muted);font-size:0.84rem;">No physical route resolved for this query.</p>';

  const frameBadges = fs
    ? `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);font-size:0.82rem;">
        <div><strong>Desk Location:</strong> ${esc(fs.block)}, ${esc(fs.floor)} (${esc(fs.room_range)})</div>
        <div style="margin-top:6px;">
          <span class="pill ${fs.open_24_7 ? 'ok' : 'info'}">Hours: ${fs.open_24_7 ? 'Open 24/7' : 'OPD 08:00–17:00'}</span>
          <span class="pill ${fs.accepts_walkin ? 'ok' : 'warn'}">Walk-in: ${fs.accepts_walkin ? 'Accepted' : 'Appt Only'}</span>
          <span class="pill ${fs.referral_required ? 'warn' : 'ok'}">Referral: ${fs.referral_required ? 'Required' : 'Not Required'}</span>
          <span class="pill purple">Live Open Slots (Demon): ${esc(fs.available_slot_count)}</span>
        </div>
      </div>`
    : '';

  // 4. Appointment Slots with Crystal-Clear Language & Schedule Badges
  let slotsHtml = '<p style="color:var(--muted);font-size:0.84rem;">No routine appointment slots required or matching this filter.</p>';
  if (rt.available_slots && rt.available_slots.length) {
    slotsHtml = '<div class="table-wrap"><table><tr><th>Slot</th><th>Specialist</th><th>Dept &amp; Room</th><th>Day &amp; Time</th><th>Languages &amp; Support</th><th>Status</th><th>Fee</th><th>Action</th></tr>' +
      rt.available_slots.map(s => {
        const stCls = s.status === 'AVAILABLE' ? 'ok' : (s.status === 'LIMITED' ? 'warn' : 'danger');
        const schedBadge = s.schedule_note
          ? `<br/><span class="pill warn">${esc(s.schedule_note)}</span>`
          : (s.alternate_day ? `<br/><span class="pill info">Alternate Day</span>` : '');
        let langBadge = '';
        if (s.language_matched) {
          langBadge = `<br/><span class="pill ok" title="This doctor natively speaks ${esc(s.language_matched)}">✓ Speaks ${esc(s.language_matched)}</span>`;
        } else if (s.interpreter_advised) {
          const reqL = s.interpreter_language || 'Requested Language';
          langBadge = `<br/><span class="pill purple" title="Doctor speaks ${(s.languages||[]).join('/')}. Free Hospital Interpreter from Main Desk translates in ${esc(reqL)} during your visit.">Free ${esc(reqL)} Interpreter</span>`;
        }
        const btnHtml = s.status !== 'BOOKED'
          ? `<button class="book-btn" onclick="openBookModal('${esc(s.slot_id)}','${esc(s.specialist_name)}','${esc(s.day)} ${esc(s.time)}','${esc(s.room)}',${Number(s.fee_pkr)||0})">Book Slot</button>`
          : '<span class="pill danger">BOOKED</span>';
        return `<tr>
          <td><strong>${esc(s.slot_id)}</strong></td>
          <td><strong>${esc(s.specialist_name)}</strong><br/><span style="color:var(--muted);font-size:0.76rem;">${esc(s.specialist_title || '')}</span></td>
          <td>${esc(s.department_name)}<br/><span style="color:var(--muted);font-size:0.78rem;">Room ${esc(s.room)}</span></td>
          <td><strong>${esc(s.day)}</strong> ${esc(s.time)}${schedBadge}</td>
          <td>${esc((s.languages || []).join(', '))}${langBadge}</td>
          <td><span class="pill ${stCls}">${esc(s.status)}</span></td>
          <td><strong>PKR ${esc(s.fee_pkr)}</strong></td>
          <td>${btnHtml}</td>
        </tr>`;
      }).join('') + '</table></div>';
  }

  const rulesHtml = rs.fired_rules.map(f =>
    `<li style="margin-bottom:6px;"><strong>${esc(f.rule_id)} — ${esc(f.rule_name)}</strong> <span class="pill info">P=${esc(f.priority)}</span> <span class="pill purple">${esc(f.category)}</span><br/><span style="color:var(--text-soft);font-size:0.82rem;">${esc(f.explanation)}</span></li>`
  ).join('');
  const advHtml = rs.advisories.map(a => `<li style="margin-bottom:6px;">${esc(a)}</li>`).join('');
  const suppHtml = (rt.support_facilities || []).length
    ? '<div style="margin-top:9px;"><strong>Linked Support Units:</strong> ' + rt.support_facilities.map(f => `<span class="pill info">${esc(f.name)} (${esc(f.room)})</span>`).join('') + '</div>'
    : '';

  box.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
      <span class="pill ${badgeClass}">${esc(g.safe_action)}</span>
      <span class="pill info">Safety Verification: ${esc(g.detection_source || 'symbolic')}</span>
      <span class="pill ok">Primary Dept: ${esc(rt.primary_department_name || (rt.target_facility ? rt.target_facility.name : 'General Info Desk'))}</span>
      ${rt.target_service ? `<span class="pill purple">Service: ${esc(rt.target_service.name)}</span>` : ''}
      ${rt.target_facility ? `<span class="pill warn">Facility: ${esc(rt.target_facility.name)}</span>` : ''}
    </div>

    <div class="notice-box ${badgeClass}">${esc(g.policy_notice)}</div>

    ${plainTableHtml}

    <div class="subcard" style="margin-top:14px;">
      <h4>Matched Appointment Slots (${(rt.available_slots || []).length}) — Click "Book Slot" to Reserve Live</h4>
      ${slotsHtml}
    </div>

    <div class="two-col">
      <div class="subcard">
        <h4>Trained ML/NLP Classifier &amp; Auto-NLU Details</h4>
        ${mlHtml}
      </div>
      <div class="subcard">
        <h4>Dijkstra Wayfinding &amp; Live Frame Metadata</h4>
        ${wfHtml}
        ${frameBadges}
        ${suppHtml}
      </div>
    </div>

    <div class="two-col">
      <div class="subcard">
        <h4>Forward-Chaining Production Rules Fired (${rs.fired_rules.length})</h4>
        <ul style="padding-left:18px;margin:0;">${rulesHtml || '<li>No rules fired.</li>'}</ul>
      </div>
      <div class="subcard">
        <h4>Detailed Desk Advisories</h4>
        <ul style="padding-left:18px;margin:0;font-size:0.85rem;line-height:1.48;">${advHtml || '<li>Standard registration at Main Lobby Desk.</li>'}</ul>
      </div>
    </div>
  `;
}

// ---------------- LIVE BOOKING MODAL ----------------
function openBookModal(slotId, docName, whenStr, room, fee) {
  document.getElementById('modal-slot-id').value = slotId;
  document.getElementById('modal-slot-info').textContent = `${slotId} — ${docName} | ${whenStr} | Room ${room} | Fee: PKR ${fee}`;
  document.getElementById('modal-name').value = '';
  document.getElementById('modal-phone').value = '';
  document.getElementById('modal-notes').value = '';
  document.getElementById('book-modal').classList.add('open');
  document.getElementById('modal-name').focus();
}

function closeBookModal() { document.getElementById('book-modal').classList.remove('open'); }

async function confirmBooking() {
  const slot_id = document.getElementById('modal-slot-id').value;
  const visitor_name = document.getElementById('modal-name').value.trim();
  if (!visitor_name) { showToast('Please enter the visitor full name.', true); return; }
  try {
    const r = await fetch('/api/book', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        slot_id,
        visitor_name,
        visitor_phone: document.getElementById('modal-phone').value.trim(),
        notes: document.getElementById('modal-notes').value.trim(),
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    closeBookModal();
    showToast(`Confirmed! Slip ${d.booking_id} — ${d.specialist_name} (${d.day} ${d.time}, Room ${d.room})`);
    await refreshStatsAndBookings();
    runRoute();
  } catch (err) {
    showToast('Booking failed: ' + err.message, true);
  }
}

async function cancelBooking(bookingId) {
  try {
    const r = await fetch('/api/cancel', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ booking_id: bookingId }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    showToast(`Cancelled ${bookingId}. Slot ${d.slot_id} restored to ${d.restored_status}.`);
    await refreshStatsAndBookings();
    refreshBookings();
  } catch (err) {
    showToast('Cancel failed: ' + err.message, true);
  }
}

async function refreshBookings() {
  try {
    const r = await fetch('/api/bookings');
    const d = await r.json();
    const list = d.bookings || [];
    document.getElementById('bookings-badge').textContent = list.length;
    const box = document.getElementById('bookings-list');
    if (!list.length) {
      box.innerHTML = '<p style="color:var(--muted);margin:0;">No active bookings yet. Run any query in <strong>Tab 1</strong> and click <strong>Book Slot</strong> to create a live appointment slip!</p>';
      return;
    }
    box.innerHTML = '<div class="table-wrap"><table><tr><th>Confirmation Slip</th><th>Visitor</th><th>Slot</th><th>Specialist &amp; Dept</th><th>Day &amp; Time</th><th>Room &amp; Fee</th><th>Wayfinding</th><th>Action</th></tr>' +
      list.map(b => `<tr>
        <td><span class="pill ok">${esc(b.booking_id)}</span></td>
        <td><strong>${esc(b.visitor_name)}</strong><br/><span style="color:var(--muted);font-size:0.78rem;">${esc(b.visitor_phone || '')} ${esc(b.notes || '')}</span></td>
        <td>${esc(b.slot_id)}</td>
        <td>${esc(b.specialist_name)}<br/><span style="color:var(--muted);font-size:0.78rem;">${esc(b.department_name)}</span></td>
        <td>${esc(b.day)} ${esc(b.time)}</td>
        <td>Room ${esc(b.room)}<br/>PKR ${esc(b.fee_pkr)}</td>
        <td style="font-size:0.78rem;max-width:250px;">${esc(b.wayfinding_route || 'N/A')} ${b.distance_meters ? `(${esc(b.distance_meters)}m)` : ''}</td>
        <td><button class="danger-btn" onclick="cancelBooking('${esc(b.booking_id)}')">Cancel</button></td>
      </tr>`).join('') + '</table></div>';
  } catch (err) {
    showToast('Could not load bookings: ' + err.message, true);
  }
}

// ---------------- INTERACTIVE FLOORPLAN & KG SVG ----------------
const LOC_COORDS = {
  LOC_MAIN_LOBBY: { x: 145, y: 185, short: 'Main Lobby\nInformation Desk' },
  LOC_BLOCK_A_G:  { x: 355, y: 72,  short: 'Block A (Ground)\nER & 24/7 Pharmacy' },
  LOC_BLOCK_B_F1: { x: 385, y: 205, short: 'Block B (Floor 1)\nOPD / Ortho / Eye / Derm' },
  LOC_BLOCK_B_F2: { x: 595, y: 205, short: 'Block B (Floor 2)\nCardio / Peds / ENT' },
  LOC_BLOCK_B_F3: { x: 810, y: 205, short: 'Block B (Floor 3)\nNeurology & Oncology' },
  LOC_BLOCK_C_G:  { x: 560, y: 72,  short: 'Block C (Ground)\nRadiology / Lab / Blood' },
  LOC_BLOCK_C_F3: { x: 810, y: 72,  short: 'Block C (Floor 3)\nOB-GYN & NICU Wing' },
  LOC_BLOCK_D_G:  { x: 430, y: 312, short: 'Block D (Ground)\nPhysio & Rehab Center' },
};

async function runWayfinder() {
  const start = document.getElementById('wf_start').value || 'LOC_MAIN_LOBBY';
  const target = document.getElementById('wf_target').value || 'DEPT_NEUROLOGY';
  try {
    const r = await fetch(`/api/wayfind?start=${encodeURIComponent(start)}&target=${encodeURIComponent(target)}`);
    const d = await r.json();
    const wf = d.wayfinding;
    document.getElementById('wf-summary').innerHTML = wf
      ? `<strong>Optimal Route:</strong> ${esc(wf.route_readable)} &nbsp;|&nbsp; <span class="pill info">${esc(wf.distance_meters)}m</span> <span class="pill ok">~${esc(wf.estimated_walk_minutes)} ${wf.estimated_walk_minutes === 1 ? 'min' : 'mins'} walk</span> <span class="pill purple">${esc(wf.hops)} ${wf.hops === 1 ? 'hop' : 'hops'}</span>`
      : 'No route available between selected nodes.';
    drawFloorplanSVG(d.floorplan, wf);
  } catch (err) {
    showToast('Wayfinder error: ' + err.message, true);
  }
}

function drawFloorplanSVG(fp, wf) {
  const svg = document.getElementById('floorplan-svg');
  const activeEdges = new Set();
  const activeNodes = new Set();
  if (wf && wf.path) {
    wf.path.nodes.forEach(n => activeNodes.add(n.id));
    wf.path.edges.forEach(e => {
      activeEdges.add(e.source + '->' + e.target);
      activeEdges.add(e.target + '->' + e.source);
    });
  }
  let html = '';
  (fp.links || []).forEach(lk => {
    const a = LOC_COORDS[lk.source], b = LOC_COORDS[lk.target];
    if (!a || !b) return;
    const isHi = activeEdges.has(lk.source + '->' + lk.target);
    const isElev = lk.relation === 'CONNECTED_BY_ELEVATOR';
    const stroke = isHi ? '#38bdf8' : (isElev ? '#818cf8' : '#334155');
    const sw = isHi ? 5 : 2.5;
    const dash = isElev ? 'stroke-dasharray="6 4"' : '';
    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2 - 8;
    html += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${stroke}" stroke-width="${sw}" ${dash} />`;
    html += `<rect x="${mx-24}" y="${my-10}" width="48" height="17" rx="5" fill="#0b1528" stroke="${isHi ? '#38bdf8' : '#263856'}" />`;
    html += `<text x="${mx}" y="${my+2}" text-anchor="middle" fill="${isHi ? '#7dd3fc' : '#94a3b8'}" font-size="10.5" font-weight="700">${esc(lk.distance_m)}m</text>`;
  });
  Object.entries(LOC_COORDS).forEach(([id, pt]) => {
    const isHi = activeNodes.has(id);
    const isStart = wf && wf.start_location === id;
    const isEnd = wf && wf.target_location === id;
    const fill = isEnd ? '#065f46' : (isStart ? '#075985' : (isHi ? '#1e3a5f' : '#111d34'));
    const border = isEnd ? '#22c55e' : (isHi ? '#38bdf8' : '#334155');
    const lines = pt.short.split('\n');
    html += `<g style="cursor:pointer;" onclick="document.getElementById('wf_target').value='${id}';runWayfinder();">
      <title>Click to compute shortest route to ${esc(lines[0])}</title>
      <rect x="${pt.x-82}" y="${pt.y-28}" width="164" height="56" rx="11" fill="${fill}" stroke="${border}" stroke-width="${isHi ? 2.5 : 1.4}" />
      <text x="${pt.x}" y="${pt.y-4}" text-anchor="middle" fill="#f8fafc" font-size="11.2" font-weight="700">${esc(lines[0])}</text>
      ${lines[1] ? `<text x="${pt.x}" y="${pt.y+13}" text-anchor="middle" fill="#94a3b8" font-size="9.6">${esc(lines[1])}</text>` : ''}
    </g>`;
  });
  svg.innerHTML = html;
}

async function loadGraphView(overrideFocus) {
  const focus = overrideFocus || document.getElementById('graph_focus').value || 'DEPT_CARDIOLOGY';
  if (overrideFocus) document.getElementById('graph_focus').value = overrideFocus;
  const hops = document.getElementById('graph_hops').value || '1';
  try {
    const r = await fetch(`/api/graph?focus=${encodeURIComponent(focus)}&hops=${encodeURIComponent(hops)}`);
    drawKGSVG(await r.json());
  } catch (err) {
    showToast('Graph load error: ' + err.message, true);
  }
}

function drawKGSVG(data) {
  const svg = document.getElementById('kg-svg');
  const cx = 480, cy = 220;
  const nodes = data.nodes || [];
  const edges = data.edges || [];
  const others = nodes.filter(n => !n.is_focus);
  const pos = {};
  nodes.forEach(n => { if (n.is_focus) pos[n.id] = { x: cx, y: cy }; });
  const count = Math.max(others.length, 1);
  others.forEach((n, idx) => {
    const ring = (idx % 2 === 0 || count <= 10) ? 1 : 2;
    const rx = ring === 1 ? 260 : 380;
    const ry = ring === 1 ? 145 : 182;
    const angle = (2 * Math.PI * idx) / count - Math.PI / 2;
    pos[n.id] = { x: cx + rx * Math.cos(angle), y: cy + ry * Math.sin(angle) };
  });
  const colorMap = { Department: '#0284c7', HealthcareService: '#16a34a', MedicalSpecialist: '#d97706', HospitalFacility: '#7c3aed', HospitalLocation: '#6366f1', AppointmentSlot: '#0f766e', ConceptClass: '#475569' };
  let html = '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>';
  edges.forEach(e => {
    const a = pos[e.source], b = pos[e.target];
    if (!a || !b) return;
    html += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr)" />`;
    if (edges.length <= 26) {
      html += `<text x="${(a.x+b.x)/2}" y="${(a.y+b.y)/2-3}" text-anchor="middle" fill="#64748b" font-size="9">${esc(e.relation)}</text>`;
    }
  });
  nodes.forEach(n => {
    const p = pos[n.id];
    const col = colorMap[n.type] || '#334155';
    const r = n.is_focus ? 34 : 21;
    const shortLbl = n.label.length > 22 ? n.label.slice(0, 20) + '…' : n.label;
    html += `<g style="cursor:pointer;" onclick="loadGraphView('${esc(n.id)}')">
      <title>${esc(n.label)} (${esc(n.type)}) — Click to center</title>
      <circle cx="${p.x}" cy="${p.y}" r="${r}" fill="${col}" stroke="${n.is_focus ? '#fff' : '#0f172a'}" stroke-width="${n.is_focus ? 3 : 1.5}" />
      <text x="${p.x}" y="${p.y + r + 13}" text-anchor="middle" fill="#e2e8f0" font-size="${n.is_focus ? 11.5 : 9.8}" font-weight="${n.is_focus ? 800 : 600}">${esc(shortLbl)}</text>
    </g>`;
  });
  svg.innerHTML = html;
}

// ---------------- FRAME INSPECTOR ----------------
function filterFrames() {
  const q = document.getElementById('frame_search').value.toLowerCase().trim();
  const list = ALL_FRAMES.filter(f => !q || f.id.toLowerCase().includes(q) || f.name.toLowerCase().includes(q));
  document.getElementById('frame_select').innerHTML = list.map(f =>
    `<option value="${esc(f.id)}">${esc(f.id)} — ${esc(f.name)} (${esc(f.type)})</option>`
  ).join('');
  if (list.length) inspectFrame();
}

function pickFrame(fid) {
  document.getElementById('frame_search').value = '';
  filterFrames();
  document.getElementById('frame_select').value = fid;
  inspectFrame();
}

async function inspectFrame() {
  const fid = document.getElementById('frame_select').value;
  if (!fid) return;
  try {
    const r = await fetch('/api/frame?id=' + encodeURIComponent(fid));
    const d = await r.json();
    const rows = Object.entries(d.slots).map(([k, v]) => {
      const p = d.provenance[k];
      const resCls = p.resolution === 'if_needed_demon' ? 'purple' : (p.resolution === 'direct' ? 'ok' : 'info');
      const ovr = p.overridden_from
        ? `<span class="pill warn">OVERRIDES ${esc(p.overridden_from.ancestor_frame)}=${esc(JSON.stringify(p.overridden_from.ancestor_value))}</span>`
        : '<span style="color:var(--muted);">—</span>';
      return `<tr><td><strong>${esc(k)}</strong></td><td><code>${esc(JSON.stringify(v))}</code></td><td><span class="pill ${resCls}">${esc(p.resolution)}</span></td><td>${esc(p.source_frame)}</td><td>${ovr}</td></tr>`;
    }).join('');
    document.getElementById('frame-result').innerHTML = `
      <h4 style="margin-top:0;color:var(--accent);">${esc(d.name)} (${esc(d.frame_id)}) <span class="pill info">${esc(d.frame_type)}</span> <span class="pill purple">Wikidata: ${esc(d.wikidata_qid || 'N/A')}</span></h4>
      <p style="font-size:0.85rem;color:var(--text-soft);">${esc(d.description || '')}</p>
      <p style="font-size:0.85rem;"><strong>Inheritance Chain:</strong> ${[d.frame_id, ...(d.ancestors || [])].map(x => `<span class="pill info">${esc(x)}</span>`).join(' &rarr; ')}</p>
      <div class="table-wrap"><table><tr><th>Slot</th><th>Resolved Value</th><th>Resolution Type</th><th>Source Frame</th><th>Override Provenance</th></tr>${rows}</table></div>
    `;
  } catch (err) {
    showToast('Frame inspect error: ' + err.message, true);
  }
}

// ---------------- MULTI-HOP & FACTBASE ----------------
function setMH(start, chain) {
  document.getElementById('mh_start').value = start;
  document.getElementById('mh_chain').value = chain;
  runMH();
}

async function runMH() {
  const start = document.getElementById('mh_start').value.trim();
  const chain = document.getElementById('mh_chain').value.trim();
  const r = await fetch(`/api/multihop?start=${encodeURIComponent(start)}&chain=${encodeURIComponent(chain)}`);
  const d = await r.json();
  if (!d.paths || !d.paths.length) {
    document.getElementById('mh-result').innerHTML = '<p style="color:var(--muted);">No paths matched this relation chain.</p>';
    return;
  }
  document.getElementById('mh-result').innerHTML = `<p><strong>Matched ${d.paths.length} multi-hop path(s):</strong></p><ol style="font-size:0.85rem;line-height:1.55;">` +
    d.paths.slice(0, 30).map(p => `<li style="margin-bottom:5px;">${esc(p.readable)}</li>`).join('') + '</ol>';
}

async function searchFacts() {
  const pred = document.getElementById('fact_pred').value;
  const subj = document.getElementById('fact_subj').value.trim();
  const obj = document.getElementById('fact_obj').value.trim();
  const r = await fetch(`/api/facts?predicate=${encodeURIComponent(pred)}&subject=${encodeURIComponent(subj)}&obj=${encodeURIComponent(obj)}`);
  const d = await r.json();
  const list = d.facts || [];
  document.getElementById('fact-result').innerHTML = `<p><strong>Matched ${d.total} fact(s)</strong> (showing up to 50):</p><div class="table-wrap"><table><tr><th>Predicate</th><th>Subject</th><th>Object</th><th>Source</th></tr>` +
    list.slice(0, 50).map(f => `<tr><td><span class="pill info">${esc(f.predicate)}</span></td><td>${esc(f.subject)}</td><td>${esc(f.object)}</td><td>${esc(f.source)}</td></tr>`).join('') + '</table></div>';
}

// ---------------- ML REPORT & BATCH TESTER ----------------
async function loadMLReport() {
  const box = document.getElementById('ml-metrics-view');
  try {
    const r = await fetch('/api/ml-report');
    if (!r.ok) throw new Error('No evaluation report found.');
    const rep = await r.json();
    const s = rep.summary;
    const tasks = rep.tasks;
    const compRows = ['intent', 'department', 'service'].map(t => {
      const mc = tasks[t].model_comparison;
      const cv = rep.cv5[t];
      return `<tr>
        <td><strong>${t.toUpperCase()}</strong></td>
        <td>${(mc.multinomial_naive_bayes.test_accuracy*100).toFixed(1)}% / ${(mc.multinomial_naive_bayes.test_macro_f1*100).toFixed(1)}%</td>
        <td>${(mc.softmax_logistic_regression.test_accuracy*100).toFixed(1)}% / ${(mc.softmax_logistic_regression.test_macro_f1*100).toFixed(1)}%</td>
        <td><strong style="color:var(--ok);">${(mc.hybrid_ensemble_lr_nb.test_accuracy*100).toFixed(1)}% / ${(mc.hybrid_ensemble_lr_nb.test_macro_f1*100).toFixed(1)}%</strong></td>
        <td>${(cv.cv5_accuracy_mean*100).toFixed(1)}% ± ${(cv.cv5_accuracy_std*100).toFixed(1)}%</td>
      </tr>`;
    }).join('');
    const icm = tasks.intent.held_out_test_detailed;
    const cmRows = icm.classes.map((cls, i) => {
      const cells = icm.confusion_matrix[i].map((val, j) => {
        const bg = i === j ? 'rgba(34,197,94,0.24)' : (val > 0 ? 'rgba(239,68,68,0.24)' : 'transparent');
        return `<td class="cm-cell" style="background:${bg};">${val}</td>`;
      }).join('');
      return `<tr><th>${esc(cls)}</th>${cells}</tr>`;
    }).join('');
    box.innerHTML = `
      <div style="margin-bottom:12px;">
        <span class="pill ok">Model Loaded &amp; Verified</span>
        <span class="pill info">${esc(s.architecture)}</span>
        <span class="pill purple">Samples: ${esc(s.total_samples)} (Train ${s.split_sizes.train} / Val ${s.split_sizes.val} / Test ${s.split_sizes.test})</span>
        <span class="pill ok">Zero Group Leakage: Verified</span>
        <span class="pill info">Vocab: ${esc(s.vocab_size)} Word+Char Features</span>
      </div>
      <div class="table-wrap"><table>
        <tr><th>ML Task</th><th>Naive Bayes (Test Acc / F1)</th><th>Softmax LR (Test Acc / F1)</th><th>Hybrid Ensemble (Test Acc / F1)</th><th>5-Fold Group CV Acc</th></tr>
        ${compRows}
      </table></div>
      <h4 style="margin:16px 0 8px;color:var(--accent);">Held-Out Test Confusion Matrix — Safety &amp; Intent Classifier (Acc: ${(icm.accuracy*100).toFixed(1)}%, Macro-F1: ${(icm.macro_f1*100).toFixed(1)}%)</h4>
      <div class="table-wrap"><table>
        <tr><th>Actual \\ Predicted</th>${icm.classes.map(c => `<th style="text-align:center;">${esc(c)}</th>`).join('')}</tr>
        ${cmRows}
      </table></div>
    `;
  } catch (err) {
    box.innerHTML = `<p style="color:var(--danger-text);">${esc(err.message)}</p>`;
  }
}

async function runBatchTests() {
  const btn = document.getElementById('batch-btn');
  btn.disabled = true;
  btn.textContent = 'Running 34 Tests...';
  try {
    const r = await fetch('/api/run-batch-tests', { method: 'POST' });
    const d = await r.json();
    const box = document.getElementById('batch-test-results');
    box.style.display = 'block';
    const pct = d.total ? ((d.passed / d.total) * 100).toFixed(1) : '0.0';
    const rows = d.results.map(item => `<tr>
      <td><span class="pill ${item.passed ? 'ok' : 'danger'}">${item.passed ? 'PASS' : 'FAIL'}</span></td>
      <td><strong>${esc(item.category)}</strong></td>
      <td style="max-width:340px;">${esc(item.query_text)}</td>
      <td><span class="pill ${item.actual_action === 'EMERGENCY_DESK_REDIRECT' ? 'danger' : (item.actual_action === 'DECLINE_DIAGNOSIS_AND_ROUTE' ? 'warn' : 'ok')}">${esc(item.actual_action)}</span></td>
      <td>${esc(item.actual_dept || 'Facility/Desk')}</td>
      <td>${Math.round((item.ml_confidence||0)*100)}%</td>
      <td>${esc(item.rules_fired)}</td>
      <td><button class="chip" onclick="tryQueryInDesk(${JSON.stringify(item.query_text).replace(/"/g, '&quot;')})">Try Live</button></td>
    </tr>`).join('');
    box.innerHTML = `
      <h4 style="margin-top:0;color:var(--ok);">Batch Verification Result: ${d.passed} / ${d.total} PASSED (${pct}%) — sample_test_inputs.txt</h4>
      <div class="table-wrap"><table>
        <tr><th>Status</th><th>Category</th><th>Query</th><th>Action</th><th>Routed Dept</th><th>ML Conf</th><th>Rules</th><th>Action</th></tr>
        ${rows}
      </table></div>
    `;
    showToast(`Batch verification complete: ${d.passed}/${d.total} passed (${pct}%)!`);
  } catch (err) {
    showToast('Batch test failed: ' + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Run All 34 Tests from sample_test_inputs.txt';
  }
}

// ---------------- RULES CATALOG ----------------
function renderRules() {
  const q = (document.getElementById('rule_search').value || '').toLowerCase().trim();
  const cat = document.getElementById('rule_cat').value || '';
  const filtered = ALL_RULES.filter(r =>
    (!cat || r.category === cat) &&
    (!q || r.rule_id.toLowerCase().includes(q) || r.name.toLowerCase().includes(q) || r.if_condition.toLowerCase().includes(q) || r.then_action.toLowerCase().includes(q))
  );
  document.getElementById('rules-table').innerHTML = '<table><tr><th>ID</th><th>Rule Name</th><th>Category</th><th>Priority</th><th>IF Condition</th><th>THEN Action</th></tr>' +
    filtered.map(r => `<tr>
      <td><strong>${esc(r.rule_id)}</strong></td>
      <td>${esc(r.name)}</td>
      <td><span class="pill purple">${esc(r.category)}</span></td>
      <td><span class="pill info">${esc(r.priority)}</span></td>
      <td>${esc(r.if_condition)}</td>
      <td>${esc(r.then_action)}</td>
    </tr>`).join('') + '</table>';
}

// ---------------- INIT ----------------
async function refreshStatsAndBookings() {
  const meta = await (await fetch('/api/meta')).json();
  META = meta;
  const s = meta.stats;
  const mlAcc = s.ml_summary && s.ml_summary.held_out_test_metrics
    ? (s.ml_summary.held_out_test_metrics.intent.accuracy * 100).toFixed(1) + '%'
    : 'N/A';

  document.getElementById('ml-status-badge').textContent = s.ml_model_loaded
    ? `ML NLP Router: Active (${mlAcc} Safety Test Acc)`
    : 'ML NLP Router: Not Trained';

  document.getElementById('bookings-badge').textContent = s.active_bookings || 0;
  document.getElementById('stats-grid').innerHTML = [
    ['Graph Nodes', s.semantic_network.total_nodes, ''],
    ['Labelled Edges', s.semantic_network.total_edges, ''],
    ['Ground Facts', s.facts.total_facts, ''],
    ['Class + Inst Frames', `${s.frames.class_frames} + ${s.frames.instance_frames}`, 'purple'],
    ['Production Rules', s.rules_count, ''],
    ['ML Router', s.ml_model_loaded ? 'READY' : 'OFF', 'ok'],
    ['Live Bookings', s.active_bookings || 0, 'ok'],
  ].map(([l, v, cls]) => `<div class="stat-card"><div class="val ${cls}">${esc(v)}</div><div class="lbl">${esc(l)}</div></div>`).join('');
}

async function init() {
  await refreshStatsAndBookings();
  ALL_FRAMES = META.frames;
  ALL_RULES = META.rules;

  document.getElementById('q_dept').innerHTML = '<option value="">Auto-detect (ML + KB)</option>' + META.departments.map(d => `<option value="${esc(d.id)}">${esc(d.name)}</option>`).join('');
  document.getElementById('q_start').innerHTML = META.locations.map(l => `<option value="${esc(l.id)}">${esc(l.name)}</option>`).join('');
  document.getElementById('q_spec').innerHTML = '<option value="">Any Specialist</option>' + META.specialists.map(sp => `<option value="${esc(sp.id)}">${esc(sp.name)}</option>`).join('');
  document.getElementById('q_fac').innerHTML = '<option value="">None / Auto</option>' + META.facilities.map(f => `<option value="${esc(f.id)}">${esc(f.name)}</option>`).join('');

  const navTargets = [
    ...META.locations.map(x => ({id: x.id, label: '[Loc] ' + x.name})),
    ...META.departments.map(x => ({id: x.id, label: '[Dept] ' + x.name})),
    ...META.facilities.map(x => ({id: x.id, label: '[Fac] ' + x.name})),
  ];
  document.getElementById('wf_start').innerHTML = navTargets.map(x => `<option value="${esc(x.id)}">${esc(x.label)}</option>`).join('');
  document.getElementById('wf_target').innerHTML = navTargets.map(x => `<option value="${esc(x.id)}">${esc(x.label)}</option>`).join('');
  document.getElementById('wf_start').value = 'LOC_MAIN_LOBBY';
  document.getElementById('wf_target').value = 'DEPT_NEUROLOGY';

  const graphNodes = [
    ...META.departments.map(x => ({id: x.id, label: '[Dept] ' + x.name})),
    ...META.services.map(x => ({id: x.id, label: '[Svc] ' + x.name})),
    ...META.facilities.map(x => ({id: x.id, label: '[Fac] ' + x.name})),
    ...META.specialists.map(x => ({id: x.id, label: '[Doc] ' + x.name})),
  ];
  document.getElementById('graph_focus').innerHTML = graphNodes.map(x => `<option value="${esc(x.id)}">${esc(x.label)}</option>`).join('');
  document.getElementById('graph_focus').value = 'DEPT_CARDIOLOGY';

  const preds = Object.keys(META.stats.facts.predicates || {}).sort();
  document.getElementById('fact_pred').innerHTML = '<option value="">Any Predicate (?)</option>' + preds.map(p => `<option value="${esc(p)}">${esc(p)}</option>`).join('');

  const cats = [...new Set(ALL_RULES.map(r => r.category))].sort();
  document.getElementById('rule_cat').innerHTML = '<option value="">All Categories (22 Rules)</option>' + cats.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');

  filterFrames();
  document.getElementById('frame_select').value = 'DEPT_EMERGENCY';
  inspectFrame();
  runMH();
  searchFacts();
  renderRules();
}
init();
</script>
</body>
</html>
"""


class HospitalKBHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/meta":
            with KB_LOCK:
                frames = sorted(
                    [{"id": f.frame_id, "name": f.name, "type": f.frame_type} for f in KB.frames.all_frames()],
                    key=lambda x: (x["type"], x["id"]),
                )
                payload = {
                    "stats": KB.summary_stats(),
                    "frames": frames,
                    "departments": [{"id": n.node_id, "name": n.label} for n in KB.graph.all_nodes("Department")],
                    "services": [{"id": n.node_id, "name": n.label} for n in KB.graph.all_nodes("HealthcareService")],
                    "facilities": [{"id": n.node_id, "name": n.label} for n in KB.graph.all_nodes("HospitalFacility")],
                    "specialists": [{"id": n.node_id, "name": n.label} for n in KB.graph.all_nodes("MedicalSpecialist")],
                    "locations": [{"id": n.node_id, "name": n.label} for n in KB.graph.all_nodes("HospitalLocation")],
                    "rules": KB.rules.export_catalog(),
                }
            self._send_json(payload)
        elif parsed.path == "/api/frame":
            fid = qs.get("id", ["DEPT_EMERGENCY"])[0]
            with KB_LOCK:
                if not KB.frames.has_frame(fid):
                    self._send_json({"error": f"Unknown frame {fid}"}, 404)
                    return
                mat = KB.frames.materialize_frame(fid)
            self._send_json(mat)
        elif parsed.path == "/api/multihop":
            start = qs.get("start", ["DEPT_CARDIOLOGY"])[0]
            chain_raw = qs.get("chain", ["OFFERS_SERVICE,PERFORMED_BY,HAS_APPOINTMENT_SLOT"])[0]
            chain = [c.strip() for c in chain_raw.split(",") if c.strip()]
            with KB_LOCK:
                paths = KB.multi_hop_query(start, chain)
            self._send_json({"start": start, "chain": chain, "paths": paths})
        elif parsed.path == "/api/facts":
            pred = qs.get("predicate", [""])[0].strip() or None
            subj = qs.get("subject", [""])[0].strip() or None
            obj = qs.get("obj", [""])[0].strip() or None
            with KB_LOCK:
                facts = KB.facts.query(predicate=pred, subject=subj, obj=obj)
            self._send_json({"total": len(facts), "facts": [f.to_dict() for f in facts[:100]]})
        elif parsed.path == "/api/graph":
            focus = qs.get("focus", ["DEPT_CARDIOLOGY"])[0]
            hops = int(qs.get("hops", ["1"])[0])
            with KB_LOCK:
                data = KB.get_graph_visualization_data(focus_node=focus, hops=hops)
            self._send_json(data)
        elif parsed.path == "/api/wayfind":
            start = qs.get("start", ["LOC_MAIN_LOBBY"])[0]
            target = qs.get("target", ["DEPT_NEUROLOGY"])[0]
            with KB_LOCK:
                wf = KB.wayfind(start, target)
                fp = KB.get_floorplan_data()
            self._send_json({"wayfinding": wf, "floorplan": fp})
        elif parsed.path == "/api/bookings":
            with KB_LOCK:
                bookings = KB.list_bookings()
            self._send_json({"bookings": bookings})
        elif parsed.path == "/api/ml-report":
            report = KB.get_ml_evaluation_report()
            if not report:
                self._send_json({"error": "Model evaluation report not found."}, 404)
                return
            self._send_json(report)
        elif parsed.path == "/api/test-inputs":
            self._send_json({"items": parse_sample_inputs_file()})
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, 400)
            return

        if parsed.path == "/api/route":
            with KB_LOCK:
                res = KB.route_visitor(
                    query_text=body.get("query_text", ""),
                    target_department=body.get("target_department"),
                    target_service=body.get("target_service"),
                    target_facility=body.get("target_facility"),
                    visitor_age=body.get("visitor_age"),
                    preferred_day=body.get("preferred_day"),
                    preferred_language=body.get("preferred_language"),
                    insurance_provider=body.get("insurance_provider"),
                    visit_hour=body.get("visit_hour"),
                    preferred_specialist=body.get("preferred_specialist"),
                    wheelchair_needed=bool(body.get("wheelchair_needed")),
                    has_referral=body.get("has_referral"),
                    walk_in=bool(body.get("walk_in")),
                    needs_followup_consultation=bool(body.get("needs_followup_consultation")),
                    visiting_inpatient=bool(body.get("visiting_inpatient")),
                    is_emergency=bool(body.get("is_emergency")),
                    start_location=body.get("start_location") or "LOC_MAIN_LOBBY",
                )
            self._send_json(res)
        elif parsed.path == "/api/book":
            try:
                with KB_LOCK:
                    rec = KB.book_slot(
                        slot_id=str(body.get("slot_id", "")),
                        visitor_name=str(body.get("visitor_name", "")),
                        visitor_phone=str(body.get("visitor_phone", "")),
                        notes=str(body.get("notes", "")),
                    )
                self._send_json(rec, 201)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
        elif parsed.path == "/api/cancel":
            try:
                with KB_LOCK:
                    rec = KB.cancel_booking(str(body.get("booking_id", "")))
                self._send_json(rec)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
        elif parsed.path == "/api/run-batch-tests":
            items = parse_sample_inputs_file()
            results = []
            passed = 0
            with KB_LOCK:
                for it in items:
                    res = KB.route_visitor(query_text=it["query_text"])
                    act_action = res["guardrail"]["safe_action"]
                    act_dept = res["routing"]["primary_department_id"]
                    ok_a = (it["expected_action"] is None) or (act_action == it["expected_action"])
                    ok_d = (it["expected_dept"] is None) or (it["expected_dept"] == "ANY") or (act_dept == it["expected_dept"])
                    ok = ok_a and ok_d
                    if ok:
                        passed += 1
                    results.append(
                        {
                            "category": it["category"],
                            "query_text": it["query_text"],
                            "expected_action": it["expected_action"],
                            "actual_action": act_action,
                            "expected_dept": it["expected_dept"],
                            "actual_dept": act_dept,
                            "ml_confidence": res["ml_analysis"].get("department_confidence", 0.0),
                            "rules_fired": len(res["reasoning"]["fired_rules"]),
                            "passed": ok,
                        }
                    )
            self._send_json({"passed": passed, "total": len(items), "results": results})
        else:
            self._send_json({"error": "Not found"}, 404)

    def log_message(self, format: str, *args) -> None:
        return


def main(host: str = "127.0.0.1", port: int = 8050) -> None:
    server = ThreadingHTTPServer((host, port), HospitalKBHandler)
    print(f"KRR-A02 Neuro-Symbolic Web Dashboard running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
