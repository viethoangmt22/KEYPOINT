# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

project_dir = os.path.abspath(os.getcwd())

# Include runtime data files
extra_datas = []
extra_datas += [(os.path.join(project_dir, "image_monitor_simple_kp_config.yaml"), ".")]
extra_datas += [(os.path.join(project_dir, "keypoint_fc.csv"), ".")]

# Include models directory (all .pt files)
models_dir = os.path.join(project_dir, "models")
if os.path.isdir(models_dir):
    for root, _, files in os.walk(models_dir):
        for f in files:
            if f.lower().endswith(".pt"):
                full_path = os.path.join(root, f)
                rel_dir = os.path.relpath(root, project_dir)
                extra_datas.append((full_path, rel_dir))

# Collect package data
extra_datas += collect_data_files("ultralytics", include_py_files=False)
extra_datas += collect_data_files("cv2", include_py_files=False)

hiddenimports = []
hiddenimports += collect_submodules("ultralytics")
hiddenimports += collect_submodules("torch")
hiddenimports += collect_submodules("torchvision")
hiddenimports += collect_submodules("yaml")
hiddenimports += collect_submodules("serial")
hiddenimports += collect_submodules("watchdog")


a = Analysis(
    [os.path.join(project_dir, "image_monitor_simple_kp.py")],
    pathex=[project_dir],
    binaries=[],
    datas=extra_datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="image_monitor_simple_kp",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="image_monitor_simple_kp",
)
