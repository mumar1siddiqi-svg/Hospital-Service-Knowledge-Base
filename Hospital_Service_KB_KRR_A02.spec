# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['G:/KRR Major Project/app/desktop_launcher.py'],
    pathex=['G:/KRR Major Project'],
    binaries=[],
    datas=[('G:/KRR Major Project/data/hospital_kb_prepared.json', 'data'), ('G:/KRR Major Project/models/hospital_nlp_router.npz', 'models'), ('G:/KRR Major Project/models/hospital_nlp_router_meta.json', 'models'), ('G:/KRR Major Project/models/model_evaluation_report.json', 'models'), ('G:/KRR Major Project/sample_test_inputs.txt', '.'), ('G:/KRR Major Project/app/hospital_kb.ico', 'app')],
    hiddenimports=['app.web_demo', 'src.knowledge_base', 'src.ml_router', 'src.facts', 'src.frames', 'src.semantic_network', 'src.rule_engine', 'src.safety_guardrails'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'networkx', 'PIL', 'pytest', 'docx', 'pptx', 'lxml', 'pypdf', 'xlsxwriter', 'requests', 'urllib3', 'fontTools', 'contourpy', 'kiwisolver', 'cycler', 'pyparsing', 'Pygments'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Hospital_Service_KB_KRR_A02',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['G:/KRR Major Project/app/hospital_kb.ico'],
)
