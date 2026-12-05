"""Build a standalone macOS `.pkg` installer (`Frelixon-JamMate-Full-Installer.pkg`).

Installs:
1. `/Applications/Frelixon JamMate.app` (standalone Apple Silicon bundle, owned by the active user
   so subsequent in-app updates do not require administrator credentials).
2. `~/Documents/Magenta/magenta-rt-v2/` (automatically seeded with `mrt2_base`, `musiccoca`, and
   `spectrostream` weights when present, without copying into `/Applications/Frelixon JamMate.app`).

Usage examples:
    uv run python scripts/build_macos_installer.py
    uv run python scripts/build_macos_installer.py --without-models
    uv run python scripts/build_macos_installer.py --stage-only /tmp/jammate_pkg_stage
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from jammate.ai.model_manager import inspect_model_assets, resolve_magenta_root
from jammate.updater import DEFAULT_GITHUB_REPO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FULL_PKG_NAME = "Frelixon-JamMate-Full-Installer.pkg"
DEFAULT_APP_ONLY_PKG_NAME = "Frelixon-JamMate-Installer.pkg"
APP_BUNDLE_NAME = "Frelixon JamMate.app"
MODEL_SEED_REL_DIR = (
    Path("Library") / "Application Support" / "JamMate" / "model-seed" / "magenta-rt-v2"
)


def _load_app_builder() -> ModuleType:
    script_path = Path(__file__).resolve().parent / "build_macos_app.py"
    spec = importlib.util.spec_from_file_location("build_macos_app", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True, slots=True)
class StagedInstallerLayout:
    """Paths created when staging a `.pkg` installer."""

    stage_dir: Path
    payload_root: Path
    scripts_dir: Path
    component_plist_path: Path
    distribution_xml_path: Path
    postinstall_path: Path
    version: str
    include_models: bool


def build_postinstall_script() -> str:
    """Return `postinstall` script fixing ownership and seeding `mrt2_base` weights."""
    return r"""#!/bin/bash
set -euo pipefail

INSTALL_ROOT="${JAMMATE_INSTALL_ROOT:-}"
if [ "$INSTALL_ROOT" = "/" ]; then
    INSTALL_ROOT=""
fi

CONSOLE_USER="${JAMMATE_TARGET_USER:-}"
if [ -z "$CONSOLE_USER" ]; then
    CONSOLE_USER="$(stat -f '%Su' /dev/console 2>/dev/null || true)"
fi
if [ -z "$CONSOLE_USER" ] || [ "$CONSOLE_USER" = "root" ] \
   || [ "$CONSOLE_USER" = "loginwindow" ]; then
    CONSOLE_USER="${SUDO_USER:-${USER:-}}"
fi

USER_HOME="${JAMMATE_TARGET_USER_HOME:-}"
if [ -z "$USER_HOME" ] && [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ]; then
    if command -v dscl >/dev/null 2>&1; then
        USER_HOME="$(
            dscl . -read "/Users/$CONSOLE_USER" NFSHomeDirectory 2>/dev/null \
            | awk '{print $2}' || true
        )"
    fi
    if [ -z "$USER_HOME" ]; then
        USER_HOME="/Users/$CONSOLE_USER"
    fi
fi

APP_TARGET="${INSTALL_ROOT}/Applications/Frelixon JamMate.app"
if [ -d "$APP_TARGET" ]; then
    if [ "$(id -u)" -eq 0 ] && [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ]; then
        chown -R "${CONSOLE_USER}:staff" "$APP_TARGET" 2>/dev/null || true
    fi
    /usr/bin/xattr -cr "$APP_TARGET" 2>/dev/null || true
    if [ -z "$INSTALL_ROOT" ] \
       && /usr/bin/codesign -dv "$APP_TARGET" 2>&1 | grep -q "Signature=adhoc"; then
        /usr/bin/tccutil reset Microphone com.jammate.app 2>/dev/null || true
        if [ "$(id -u)" -eq 0 ] && [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ]; then
            su - "$CONSOLE_USER" -c "/usr/bin/tccutil reset Microphone com.jammate.app" \
                2>/dev/null || true
        fi
    fi
fi

SEED_ROOT="${INSTALL_ROOT}/Library/Application Support/JamMate/model-seed/magenta-rt-v2"
if [ -d "$SEED_ROOT" ] && [ -n "$USER_HOME" ] && [ -d "$USER_HOME" ]; then
    DEST_ROOT="${USER_HOME}/Documents/Magenta/magenta-rt-v2"
    mkdir -p "$DEST_ROOT"
    while IFS= read -r -d '' src_file; do
        rel_path="${src_file#${SEED_ROOT}/}"
        dst_file="${DEST_ROOT}/${rel_path}"
        mkdir -p "$(dirname "$dst_file")"
        if [ -s "$dst_file" ]; then
            rm -f "$src_file"
        else
            mv -f "$src_file" "$dst_file"
        fi
    done < <(find "$SEED_ROOT" -type f -print0)

    if [ "$(id -u)" -eq 0 ] && [ -n "$CONSOLE_USER" ] && [ "$CONSOLE_USER" != "root" ]; then
        chown -R "${CONSOLE_USER}:staff" "${USER_HOME}/Documents/Magenta" 2>/dev/null || true
    fi
    rm -rf "${INSTALL_ROOT}/Library/Application Support/JamMate/model-seed"
fi

exit 0
"""


def build_component_plist() -> list[dict[str, object]]:
    """Return a non-relocatable plist locking target to `/Applications/Frelixon JamMate.app`."""
    return [
        {
            "BundleHasStrictIdentifier": True,
            "BundleIsRelocatable": False,
            "BundleIsVersionChecked": True,
            "BundleOverwriteAction": "upgrade",
            "RootRelativeBundlePath": "Applications/Frelixon JamMate.app",
        }
    ]


def _to_installer_html(html_doc: str) -> str:
    """Encode non-ASCII characters as HTML numeric entities for macOS `Installer.app`."""
    return html_doc.encode("ascii", "xmlcharrefreplace").decode("ascii")


def build_distribution_xml(
    *,
    component_pkg_filename: str,
    version: str,
    include_models: bool,
) -> str:
    """Generate `Distribution.xml` enforcing Apple Silicon (`arm64`) and macOS 14.0+."""
    title = html.escape(
        f"Frelixon JamMate {version}" + (" (+ Magenta RT2 AI Model)" if include_models else "")
    )
    pkg_ref = html.escape(component_pkg_filename)
    model_note = (
        "<li>Automatycznie skopiuje model AI <b>mrt2_base</b> (ok. 3,6 GB) do "
        "<code>~/Documents/Magenta/magenta-rt-v2</code> — bez pobierania z internetu.</li>"
        if include_models
        else "<li>Instaluje samą aplikację (tryb Groove Synth działa od razu bez wag AI).</li>"
    )
    meta_head = (
        '<head><meta charset="utf-8"/>'
        '<meta http-equiv="Content-Type" content="text/html; charset=utf-8"/></head>'
    )
    body_style = (
        'style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 13px;"'
    )
    welcome_html = f"""<!DOCTYPE html>
<html>{meta_head}<body {body_style}>
<h2>Witaj w instalatorze Frelixon JamMate {html.escape(version)}</h2>
<p>Ten pakiet zainstaluje lokalny zespół AI dla gitary elektrycznej i basu
(Apple Silicon M1/M2/M3/M4):</p>
<ul>
  <li>Zainstaluje aplikację w <code>/Applications/Frelixon JamMate.app</code>.</li>
  {model_note}
  <li>Ustawi uprawnienia tak, aby przyszłe aktualizacje przez przycisk <b>Update</b>
  w aplikacji działały jednym kliknięciem.</li>
</ul>
</body></html>"""

    conclusion_html = f"""<!DOCTYPE html>
<html>{meta_head}<body {body_style}>
<h2>Gotowe! Możesz grać.</h2>
<p>Otwórz <b>Frelixon JamMate</b> z folderu <b>Aplikacje</b> (Launchpad / Spotlight).</p>
<p>Podłącz gitarę lub bas przez interfejs USB, kliknij <b>START JAM</b> i zacznij grać.</p>
<p>Gdy pojawią się poprawki, w prawym górnym rogu okna zobaczysz przycisk <b>Update</b>.</p>
</body></html>"""

    return f"""<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>{title}</title>
    <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
    <volume-check>
        <allowed-os-versions>
            <os-version min="14.0"/>
        </allowed-os-versions>
    </volume-check>
    <welcome file="welcome.html" mime-type="text/html"/>
    <conclusion file="conclusion.html" mime-type="text/html"/>
    <choices-outline>
        <line choice="default">
            <line choice="com.jammate.pkg"/>
        </line>
    </choices-outline>
    <choice id="default"/>
    <choice id="com.jammate.pkg" visible="false">
        <pkg-ref id="com.jammate.pkg"/>
    </choice>
    <pkg-ref id="com.jammate.pkg" version="{html.escape(version)}"
             onConclusion="none">{pkg_ref}</pkg-ref>
</installer-gui-script>
<!-- WELCOME_HTML_START
{welcome_html}
WELCOME_HTML_END -->
<!-- CONCLUSION_HTML_START
{conclusion_html}
CONCLUSION_HTML_END -->
"""


def _extract_embedded_html(xml_text: str, start_marker: str, end_marker: str) -> str:
    start_idx = xml_text.index(start_marker) + len(start_marker)
    end_idx = xml_text.index(end_marker)
    return xml_text[start_idx:end_idx].strip() + "\n"


def _copy_magenta_seed_assets(
    magenta_root: Path,
    seed_root: Path,
    *,
    include_small: bool = False,
    app_mod: ModuleType | None = None,
) -> None:
    """Copy `mrt2_base`, `musiccoca`, and `spectrostream` assets into `seed_root`."""
    loader = app_mod or _load_app_builder()
    subdirs: list[str] = ["resources/musiccoca", "resources/spectrostream"]
    if (magenta_root / "models" / "mrt2_base").is_dir():
        subdirs.append("models/mrt2_base")
    if include_small and (magenta_root / "models" / "mrt2_small").is_dir():
        subdirs.append("models/mrt2_small")

    for rel in subdirs:
        src = magenta_root / rel
        if src.is_dir():
            dst = seed_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            loader.copytree_fast(src, dst)

    # Also copy raw checkpoint safetensors if exported .mlxfn was not present
    if not (seed_root / "models" / "mrt2_base").is_dir():
        ckpt = magenta_root / "checkpoints" / "mrt2_base.safetensors"
        if ckpt.is_file():
            dst_ckpt = seed_root / "checkpoints" / "mrt2_base.safetensors"
            dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ckpt, dst_ckpt)


def stage_installer_tree(
    stage_dir: Path,
    *,
    app_path: Path,
    version: str,
    include_models: bool = True,
    include_small: bool = False,
    magenta_root: Path | None = None,
    app_mod: ModuleType | None = None,
) -> StagedInstallerLayout:
    """Assemble installer payload, `component.plist`, `postinstall`, and `Distribution.xml`."""
    loader = app_mod or _load_app_builder()
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    payload_root = stage_dir / "payload"
    scripts_dir = stage_dir / "scripts"
    resources_dir = stage_dir / "resources"
    apps_dir = payload_root / "Applications"
    apps_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    loader.copytree_fast(app_path, apps_dir / APP_BUNDLE_NAME)

    if include_models:
        resolved_magenta = resolve_magenta_root(magenta_root)
        report = inspect_model_assets(resolved_magenta, model_size="mrt2_base")
        if not report.is_ready:
            raise FileNotFoundError(
                f"Cannot bundle mrt2_base from {resolved_magenta}: {report.summary_line()}. "
                "Run `uv run mrt models init && uv run mrt models download mrt2_base` first, "
                "or pass `--without-models`."
            )
        seed_root = payload_root / MODEL_SEED_REL_DIR
        _copy_magenta_seed_assets(
            resolved_magenta,
            seed_root,
            include_small=include_small,
            app_mod=loader,
        )

    postinstall_path = scripts_dir / "postinstall"
    postinstall_path.write_text(build_postinstall_script(), encoding="utf-8")
    postinstall_path.chmod(0o755)

    component_plist_path = stage_dir / "component.plist"
    component_plist_path.write_bytes(plistlib.dumps(build_component_plist()))

    raw_dist = build_distribution_xml(
        component_pkg_filename="JamMate-component.pkg",
        version=version,
        include_models=include_models,
    )
    (resources_dir / "welcome.html").write_text(
        _to_installer_html(
            _extract_embedded_html(raw_dist, "<!-- WELCOME_HTML_START", "WELCOME_HTML_END -->")
        ),
        encoding="ascii",
    )
    (resources_dir / "conclusion.html").write_text(
        _to_installer_html(
            _extract_embedded_html(
                raw_dist, "<!-- CONCLUSION_HTML_START", "CONCLUSION_HTML_END -->"
            )
        ),
        encoding="ascii",
    )
    clean_dist = raw_dist.split("<!-- WELCOME_HTML_START")[0].rstrip() + "\n"
    distribution_xml_path = stage_dir / "Distribution.xml"
    distribution_xml_path.write_text(clean_dist, encoding="utf-8")

    return StagedInstallerLayout(
        stage_dir=stage_dir,
        payload_root=payload_root,
        scripts_dir=scripts_dir,
        component_plist_path=component_plist_path,
        distribution_xml_path=distribution_xml_path,
        postinstall_path=postinstall_path,
        version=version,
        include_models=include_models,
    )


def build_macos_pkg(
    output_pkg: Path,
    *,
    app_path: Path,
    version: str,
    include_models: bool = True,
    include_small: bool = False,
    magenta_root: Path | None = None,
    progress: object | None = None,
    step_offset: int = 3,
    step_total: int = 6,
    app_mod: ModuleType | None = None,
) -> Path:
    """Build a distributable `.pkg` installer using `pkgbuild` (LZFSE) and `productbuild`."""
    pkgbuild_bin = shutil.which("pkgbuild")
    productbuild_bin = shutil.which("productbuild")
    if pkgbuild_bin is None or productbuild_bin is None:
        raise RuntimeError("macOS `pkgbuild` and `productbuild` tools are required in PATH")

    loader = app_mod or _load_app_builder()
    output_pkg.parent.mkdir(parents=True, exist_ok=True)
    if output_pkg.exists():
        output_pkg.unlink()

    def _run_step(idx: int, label: str, *, watch_path: Path | None = None, expected_bytes: int = 0):
        if progress is not None and hasattr(progress, "step"):
            return progress.step(  # type: ignore[attr-defined]
                idx,
                step_total,
                label,
                watch_path=watch_path,
                expected_bytes=expected_bytes,
            )
        import contextlib

        return contextlib.nullcontext()

    with tempfile.TemporaryDirectory(prefix="jammate_pkg_") as tmp:
        stage_dir = Path(tmp) / "stage"
        stage_label = (
            f"Klonowanie plików instalatora na APFS ({APP_BUNDLE_NAME} + wagi mrt2_base)"
            if include_models
            else f"Klonowanie plików instalatora na APFS ({APP_BUNDLE_NAME})"
        )
        with _run_step(step_offset + 1, stage_label, watch_path=stage_dir):
            layout = stage_installer_tree(
                stage_dir,
                app_path=app_path,
                version=version,
                include_models=include_models,
                include_small=include_small,
                magenta_root=magenta_root,
                app_mod=loader,
            )

        payload_bytes = loader._path_size_bytes(layout.payload_root)
        payload_mb = payload_bytes / (1024.0 * 1024.0)
        component_pkg = stage_dir / "JamMate-component.pkg"

        with _run_step(
            step_offset + 2,
            f"Kompresowanie pakietu instalacyjnego ({payload_mb:.0f} MB -> pkgbuild LZFSE)",
        ):
            subprocess.run(
                [
                    pkgbuild_bin,
                    "--root",
                    str(layout.payload_root),
                    "--component-plist",
                    str(layout.component_plist_path),
                    "--scripts",
                    str(layout.scripts_dir),
                    "--identifier",
                    "com.jammate.pkg",
                    "--version",
                    version,
                    "--min-os-version",
                    "14.0",
                    "--compression",
                    "latest",
                    "--install-location",
                    "/",
                    str(component_pkg),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        comp_bytes = component_pkg.stat().st_size if component_pkg.is_file() else 0
        with _run_step(
            step_offset + 3,
            f"Składanie finalnego instalatora {output_pkg.name} (productbuild)",
            watch_path=output_pkg,
            expected_bytes=comp_bytes,
        ):
            subprocess.run(
                [
                    productbuild_bin,
                    "--distribution",
                    str(layout.distribution_xml_path),
                    "--resources",
                    str(stage_dir / "resources"),
                    "--package-path",
                    str(stage_dir),
                    str(output_pkg),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
    return output_pkg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a macOS .pkg installer (JamMate.app + optional mrt2_base AI weights).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "dist",
        help="output directory for the .pkg installer (default: dist/)",
    )
    parser.add_argument(
        "--pkg-name",
        default=None,
        help="installer filename (default: JamMate-Full-Installer.pkg or JamMate-Installer.pkg)",
    )
    parser.add_argument(
        "--magenta-root",
        type=Path,
        default=None,
        help="path to Magenta RT2 assets dir (default: MAGENTA_HOME or ~/Documents/Magenta)",
    )
    parser.add_argument(
        "--without-models",
        action="store_true",
        help="skip bundling the 3.6 GB mrt2_base weights (builds a lightweight app-only .pkg)",
    )
    parser.add_argument(
        "--include-small",
        action="store_true",
        help="also include mrt2_small weights alongside mrt2_base",
    )
    parser.add_argument(
        "--reuse-app",
        action="store_true",
        help="reuse existing dist/JamMate.app instead of rebuilding it first",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="override installer version (default: pyproject.toml version)",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_GITHUB_REPO,
        help=f"GitHub OWNER/REPO embedded in build-info.json (default: {DEFAULT_GITHUB_REPO})",
    )
    parser.add_argument(
        "--stage-only",
        type=Path,
        default=None,
        help="stage installer payload/scripts into this directory without running pkgbuild",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    app_mod = _load_app_builder()

    version = (args.version or app_mod.read_project_version(REPO_ROOT)).strip().lstrip("vV")
    include_models = not args.without_models
    total_steps = 4 if args.stage_only is not None else 6
    progress = app_mod.TerminalProgress()
    pkg_name = args.pkg_name or (
        DEFAULT_FULL_PKG_NAME if include_models else DEFAULT_APP_ONLY_PKG_NAME
    )

    progress.banner(f"Frelixon JamMate v{version} — Budowanie instalatora pendrive ({pkg_name})")
    overall_start = time.monotonic()

    with progress.step(1, total_steps, "Sprawdzanie konfiguracji i modelu AI mrt2_base"):
        if include_models:
            resolved_magenta = resolve_magenta_root(args.magenta_root)
            model_report = inspect_model_assets(resolved_magenta, model_size="mrt2_base")
            if not model_report.is_ready:
                raise FileNotFoundError(
                    f"Brak kompletnego modelu mrt2_base w {resolved_magenta}: "
                    f"{model_report.summary_line()}. Uruchom najpierw "
                    "`uv run mrt models init && uv run mrt models download mrt2_base`."
                )

    app_path = args.output_dir / app_mod.APP_BUNDLE_NAME
    if args.reuse_app and app_path.is_dir():
        with progress.step(
            2, total_steps, f"Użycie istniejącego dist/{app_mod.APP_BUNDLE_NAME} (--reuse-app)"
        ):
            pass
    else:
        with progress.step(
            2,
            total_steps,
            f"Budowanie samodzielnej aplikacji {app_mod.APP_BUNDLE_NAME} "
            "(Python 3.12 + MLX + C++20)",
            watch_path=app_path,
        ):
            app_path = app_mod.build_app_bundle(
                args.output_dir,
                repo_root=REPO_ROOT,
                sign=True,
                copy_models=False,
                standalone=True,
                version=version,
                github_repo=args.repo,
            )

    with progress.step(
        3, total_steps, f"Weryfikacja struktury i podpisu cyfrowego {app_mod.APP_BUNDLE_NAME}"
    ):
        bundle_errors = app_mod.verify_built_bundle(app_path)
        if bundle_errors:
            raise RuntimeError("Błąd walidacji bundla: " + "; ".join(bundle_errors))
        codesign_bin = shutil.which("codesign")
        if codesign_bin is not None:
            subprocess.run(
                [codesign_bin, "--verify", "--deep", "--strict", str(app_path)],
                check=True,
                capture_output=True,
                text=True,
            )

    if args.stage_only is not None:
        with progress.step(
            4,
            total_steps,
            "Klonowanie plików instalatora na APFS (stage-only)",
            watch_path=args.stage_only,
        ):
            layout = stage_installer_tree(
                args.stage_only,
                app_path=app_path,
                version=version,
                include_models=include_models,
                include_small=args.include_small,
                magenta_root=args.magenta_root,
                app_mod=app_mod,
            )
        print(f"\n✓ Staged installer tree at {layout.stage_dir}")
        return 0

    output_pkg = args.output_dir / pkg_name
    build_macos_pkg(
        output_pkg,
        app_path=app_path,
        version=version,
        include_models=include_models,
        include_small=args.include_small,
        magenta_root=args.magenta_root,
        progress=progress,
        step_offset=3,
        step_total=total_steps,
        app_mod=app_mod,
    )
    size_bytes = output_pkg.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    size_gb = size_bytes / (1024.0 * 1024.0 * 1024.0)
    total_elapsed = time.monotonic() - overall_start
    size_str = f"{size_gb:.2f} GB" if size_gb >= 1.0 else f"{size_mb:.1f} MB"
    print(f"\n✅ Gotowe w {total_elapsed:.1f}s: {output_pkg} ({size_str})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
