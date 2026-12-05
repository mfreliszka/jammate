"""Tests for `scripts/build_macos_installer.py` (.pkg staging and postinstall model seeding)."""

from __future__ import annotations

import html
import importlib.util
import os
import plistlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

from jammate.ai.model_manager import inspect_model_assets, populate_placeholder_model_assets


def _load_installer_script() -> ModuleType:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_macos_installer.py"
    spec = importlib.util.spec_from_file_location("build_macos_installer", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(module=mod)
    return mod


def _make_minimal_app(app_path: Path) -> Path:
    (app_path / "Contents" / "MacOS").mkdir(parents=True)
    (app_path / "Contents" / "Resources").mkdir(parents=True)
    (app_path / "Contents" / "Info.plist").write_text("<plist/>", encoding="utf-8")
    exe = app_path / "Contents" / "MacOS" / "JamMate"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)
    return app_path


def test_stage_installer_tree_and_postinstall_seeds_mrt2_base(tmp_path: Path) -> None:
    mod = _load_installer_script()

    fake_app = _make_minimal_app(tmp_path / "dist" / "Frelixon JamMate.app")
    magenta_root = tmp_path / "src_magenta" / "magenta-rt-v2"
    populate_placeholder_model_assets(magenta_root, model_size="mrt2_base")
    (magenta_root / "models" / "mrt2_base").mkdir(parents=True, exist_ok=True)
    (magenta_root / "models" / "mrt2_base" / "mrt2_base.mlxfn").write_bytes(b"MLXFN")
    (magenta_root / "models" / "mrt2_base" / "mrt2_base_state.safetensors").write_bytes(b"STATE")

    stage_dir = tmp_path / "stage"
    layout = mod.stage_installer_tree(
        stage_dir,
        app_path=fake_app,
        version="0.2.0",
        include_models=True,
        magenta_root=magenta_root,
    )

    plist_in_payload = (
        layout.payload_root / "Applications" / "Frelixon JamMate.app" / "Contents" / "Info.plist"
    )
    assert plist_in_payload.is_file()
    seed_root = layout.payload_root / mod.MODEL_SEED_REL_DIR
    assert (seed_root / "models" / "mrt2_base" / "mrt2_base.mlxfn").is_file()
    assert (seed_root / "resources" / "musiccoca" / "text_encoder.tflite").is_file()
    assert (seed_root / "resources" / "spectrostream" / "decoder.safetensors").is_file()

    comp_plist = plistlib.loads(layout.component_plist_path.read_bytes())
    assert comp_plist[0]["BundleIsRelocatable"] is False
    assert comp_plist[0]["RootRelativeBundlePath"] == "Applications/Frelixon JamMate.app"

    dist_root = ET.fromstring(layout.distribution_xml_path.read_text(encoding="utf-8"))
    options = dist_root.find("options")
    assert options is not None
    assert options.attrib["hostArchitectures"] == "arm64"

    welcome_bytes = (stage_dir / "resources" / "welcome.html").read_bytes()
    conclusion_bytes = (stage_dir / "resources" / "conclusion.html").read_bytes()
    assert welcome_bytes.isascii()
    assert conclusion_bytes.isascii()
    welcome_text = html.unescape(welcome_bytes.decode("ascii"))
    conclusion_text = html.unescape(conclusion_bytes.decode("ascii"))
    assert '<meta charset="utf-8"/>' in welcome_text
    assert '<meta charset="utf-8"/>' in conclusion_text
    assert "Frelixon JamMate" in welcome_text
    assert "Frelixon JamMate" in conclusion_text
    for expected in ("zespół", "aplikację", "przyszłe", "działały", "kliknięciem"):
        assert expected in welcome_text
    for expected in ("Możesz grać", "Podłącz"):
        assert expected in conclusion_text

    # Run postinstall in a sandboxed root + target user home
    sandbox_root = tmp_path / "sandbox_install"
    (sandbox_root / "Applications").mkdir(parents=True)
    (sandbox_root / "Applications" / "Frelixon JamMate.app").mkdir(parents=True)
    # Move payload seed tree into sandbox_root as Installer would
    import shutil

    shutil.copytree(
        layout.payload_root / "Library",
        sandbox_root / "Library",
    )
    user_home = tmp_path / "friend_home"
    user_home.mkdir()

    env = dict(os.environ)
    env["JAMMATE_INSTALL_ROOT"] = str(sandbox_root)
    env["JAMMATE_TARGET_USER"] = "friend"
    env["JAMMATE_TARGET_USER_HOME"] = str(user_home)

    subprocess.run([str(layout.postinstall_path)], check=True, env=env)

    installed_magenta = user_home / "Documents" / "Magenta" / "magenta-rt-v2"
    report = inspect_model_assets(installed_magenta, model_size="mrt2_base")
    assert report.is_ready is True
    assert (installed_magenta / "models" / "mrt2_base" / "mrt2_base.mlxfn").read_bytes() == b"MLXFN"
    seed_dir = sandbox_root / "Library" / "Application Support" / "JamMate" / "model-seed"
    assert not seed_dir.exists()
