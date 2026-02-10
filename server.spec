# -*- mode: python ; coding: utf-8 -*-
import pathlib
from pathlib import Path
import glob
from PyInstaller.utils.hooks import collect_all, collect_data_files

# =============================================
# Project root (where you run pyinstaller server.spec)
# =============================================
project_root = pathlib.Path().absolute()
print('Project root:', project_root)

# ─────────────────────────────────────────────
# Main script & icon – updated paths
# ─────────────────────────────────────────────
main_script = project_root / 'setup_service.py'           # ← corrected: directly in root
icon_path    = project_root / 'src' / 'intelligence_base' / 'assets' / 'konaai.ico'

if not main_script.is_file():
    raise FileNotFoundError(
        f"Main script not found: {main_script}\n"
        "Check the exact filename (case-sensitive) and make sure you're running PyInstaller "
        "from the project root folder (containing setup_service.py, src/, automl/, server.spec, etc.)"
    )

if not icon_path.is_file():
    print(f"Warning: Icon file not found → {icon_path}. Building without custom icon.")

datas = []
binaries = []
hiddenimports = []

# =============================================
# 1. Include files from src/intelligence_base/assets/
# =============================================
assets_dir = project_root / 'src' / 'intelligence_base' / 'assets'

if assets_dir.is_dir():
    print(f"Collecting assets from: {assets_dir}")
    for file_path in assets_dir.rglob("*"):
        if file_path.is_file():
            rel_path = file_path.relative_to(project_root).as_posix()
            dest_folder = file_path.parent.relative_to(project_root).as_posix()
            print(f'  → {rel_path}  →  {dest_folder}')
            datas.append((str(file_path), dest_folder))
else:
    print(f"Assets folder not found: {assets_dir}")

# =============================================
# 2. Include .ini / .sql files from selected folders (recursive)
# =============================================
config_folders = [
    project_root / 'automl',
    project_root / 'features',
]

for folder in config_folders:
    if folder.is_dir():
        print(f"Collecting config & sql files from: {folder}")
        for ext_pattern in ["**/*.ini", "**/*.sql"]:
            for file_path in folder.glob(ext_pattern):
                rel_path = file_path.relative_to(project_root).as_posix()
                dest_folder = file_path.parent.relative_to(project_root).as_posix()
                print(f'  → {rel_path}  →  {dest_folder}')
                datas.append((str(file_path), dest_folder))
    else:
        print(f"Folder not found: {folder}")


# =============================================
# 3. Collect third-party library data & binaries
# =============================================

# NiceGUI
ng_data, ng_bins, ng_hidden = collect_all('nicegui')
datas += ng_data
binaries += ng_bins
hiddenimports += ng_hidden

# Celery
cel_data, cel_bins, cel_hidden = collect_all('celery')
datas += cel_data
binaries += cel_bins
hiddenimports += cel_hidden

# XGBoost + imblearn
datas += collect_data_files('xgboost')
datas += collect_data_files('imblearn')

# pandas, numpy, dask, pyarrow
for module in ['pandas', 'numpy', 'dask', 'pyarrow']:
    m_data, m_bins, m_hidden = collect_all(module)
    datas += m_data
    binaries += m_bins
    hiddenimports += m_hidden

# =============================================
# 4. pandas aggregations.pyd workaround
# =============================================
import pandas
pandas_window_dir = Path(pandas.__path__[0]) / "_libs" / "window"
agg_pyd = next(pandas_window_dir.glob("aggregations*.pyd"), None)

if agg_pyd and agg_pyd.exists():
    print(f"Adding pandas aggregations: {agg_pyd}")
    binaries.append((str(agg_pyd), "pandas\\_libs\\window"))
else:
    print("Warning: aggregations*.pyd not found")

# =============================================
# 5. Extra hidden imports (your list)
# =============================================
extra_hidden = [
    'kombu.transport.pyamqp',
    'pandas._libs.tslibs.timedeltas',
    'pandas._libs.tslibs.timestamps',
    'pandas._libs.tslibs.np_datetime',
    'pandas._libs.tslibs.nattype',
    'pandas._libs.tslibs.timezones',
    'pandas._libs.window.aggregations',
    'dask.dataframe',
    'dask.array',
    'dask.delayed',
    'dask.config',
]

hiddenimports = list(set(hiddenimports + extra_hidden))

# =============================================
# 6. PyInstaller Analysis
# =============================================
a = Analysis(
    [str(main_script)],                    # ← now points to correct location
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

# =============================================
# 7. Create the executable
# =============================================
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='KonaAI Intelligence Server',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,                   # ← change to False if you want windowed (no console)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    singlefile=True,
    icon=str(icon_path) if icon_path.is_file() else None
)