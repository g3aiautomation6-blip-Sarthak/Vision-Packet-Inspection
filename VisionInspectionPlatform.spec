# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build of the Vision Platform (folder build, CPU, Windows x64).

    python -m pip install -r requirements.txt pyinstaller
    python -m PyInstaller --noconfirm --clean VisionInspectionPlatform.spec
    dist\\VisionInspectionPlatform\\VisionInspectionPlatform.exe

Stop the platform first. The build folder carries the products that have a deployed model, with their recipes, model and
classifier (tools/production_workspace.py), so it runs wherever it is copied to; run_exe.py decides which workspace to open.
Not bundled: datasets, other models, recordings, history, vision_platform/gui (legacy PySide6 desktop UI).
"""
import ast
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, copy_metadata

NAME = "VisionInspectionPlatform"
ROOT = Path(SPECPATH)
ENGINE = ROOT / "engine" / "poc2"
TORCH_CACHE = Path(os.environ.get("TORCH_HOME") or Path.home() / ".cache" / "torch") / "hub" / "checkpoints"

# vision_platform resolves these relative to its own folder (<build>/_internal). The engine stays as plain .py files:
# it is imported through sys.path from engine_root and derives its model and config paths from its own location.
datas = [
    (str(ROOT / "platform_config.yaml"), "."),
    (str(ROOT / "assets" / "base_weights"), "assets/base_weights"),
    (str(TORCH_CACHE / "mobilenet_v3_*.pth"), "assets/torch/hub/checkpoints"),   # look-alike classifier training, offline
    (str(ROOT / "vision_platform" / "web" / "templates"), "vision_platform/web/templates"),
    (str(ROOT / "vision_platform" / "web" / "static"), "vision_platform/web/static"),
    (str(ENGINE / "models"), "engine/poc2/models"),
    (str(ENGINE / "packet_vision" / "*.py"), "engine/poc2/packet_vision"),
    (str(ENGINE / "packet_vision" / "config.yaml"), "engine/poc2/packet_vision"),
]
binaries = []

# Modules imported inside functions or by name, so they are not all found by following run_exe.py
hiddenimports = [".".join(f.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
                 for f in (ROOT / "vision_platform").rglob("*.py") if "gui" not in f.relative_to(ROOT).parts]

# The engine is not analysed (see above), so its imports are declared here
for f in (ENGINE / "packet_vision").glob("*.py"):
    for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
        hiddenimports += [n for n in names if importlib.util.find_spec(n.split(".")[0])]   # fcntl: not on Windows

# Packages with data files, plugins or native libraries found only at run time
for package in ("ultralytics", "aiortc", "aioice", "av", "pylibsrtp", "google_crc32c", "lap", "openvino", "onnxruntime",
                "onnx", "onnxslim"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h

# ultralytics reads installed package versions at run time
for package in ("torch", "torchvision", "opencv-python", "numpy", "pillow", "pyyaml"):
    datas += copy_metadata(package)

a = Analysis(
    ["run_exe.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    runtime_hooks=[],
    # Installed here but not used by the platform: optional ultralytics integrations, the legacy UI, development tools
    excludes=["vision_platform.gui", "PySide6", "PyQt5", "PyQt6", "streamlit", "gradio", "tensorboard", "tensorflow",
              "torchaudio", "IPython", "notebook", "pytest", "PyInstaller", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    console=True,                   # the server's status and errors, and Ctrl+C for a clean stop
    upx=False,                      # would break torch / OpenVINO DLLs and slow every start
)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)

# What inspecting needs, as plain files beside the exe (too large for PyInstaller's own data handling)
sys.path.insert(0, str(ROOT / "tools"))
from production_workspace import build as production_workspace

carried = Path(DISTPATH) / NAME / "workspace_bundled"
shutil.rmtree(carried, ignore_errors=True)
print("workspace_bundled:", production_workspace(ROOT / "workspace", carried, ROOT / "platform_config.yaml"))
