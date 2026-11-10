"""AST-based architectural DAG & engineering invariant checker for JamMate.

Verifies the layered architecture contracts defined in `GEMINI.md`:
1. `jammate.audio` never imports `analysis`, `music`, `drums`, `ai`, `midi`, or `ui`.
2. `jammate.music` never imports `sounddevice`, `magenta_rt`, or `PySide6`.
3. `magenta_rt` is imported exclusively inside `src/jammate/ai/mrt.py`.
4. `PySide6` is imported exclusively inside `src/jammate/ui/`.
5. `tests/` never calls `time.sleep(...)` (deterministic sample-frame testing rule).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_JAMMATE = REPO_ROOT / "src" / "jammate"
TESTS_DIR = REPO_ROOT / "tests"

FORBIDDEN_AUDIO_SUBPACKAGES = frozenset({"analysis", "music", "drums", "ai", "midi", "ui"})
FORBIDDEN_MUSIC_EXTERNALS = frozenset({"sounddevice", "magenta_rt", "PySide6"})


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    file: str
    line: int
    detail: str


def _iter_imported_modules(tree: ast.AST) -> list[tuple[int, str]]:
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.append((node.lineno, node.module))
    return imports


def check_repository(repo_root: Path = REPO_ROOT) -> list[Violation]:
    src_jammate = repo_root / "src" / "jammate"
    tests_dir = repo_root / "tests"
    violations: list[Violation] = []

    for py_path in sorted(src_jammate.rglob("*.py")):
        rel = py_path.relative_to(repo_root).as_posix()
        rel_pkg = py_path.relative_to(src_jammate).parts
        top_pkg = rel_pkg[0] if len(rel_pkg) > 1 else ""
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)

        for lineno, mod in _iter_imported_modules(tree):
            root_mod = mod.split(".")[0]
            sub_mod = mod.split(".")[1] if mod.startswith("jammate.") and "." in mod else ""

            if top_pkg == "audio" and sub_mod in FORBIDDEN_AUDIO_SUBPACKAGES:
                violations.append(
                    Violation(
                        rule="audio-layer-isolation",
                        file=rel,
                        line=lineno,
                        detail=f"jammate.audio must not import jammate.{sub_mod} ({mod})",
                    )
                )

            if top_pkg == "music" and root_mod in FORBIDDEN_MUSIC_EXTERNALS:
                violations.append(
                    Violation(
                        rule="music-layer-isolation",
                        file=rel,
                        line=lineno,
                        detail=f"jammate.music must not import {root_mod} ({mod})",
                    )
                )

            if root_mod == "magenta_rt" and rel != "src/jammate/ai/mrt.py":
                violations.append(
                    Violation(
                        rule="magenta-rt-adapter-isolation",
                        file=rel,
                        line=lineno,
                        detail=f"Only src/jammate/ai/mrt.py may import magenta_rt (found {mod})",
                    )
                )

            if root_mod == "PySide6" and top_pkg != "ui":
                violations.append(
                    Violation(
                        rule="qt-ui-isolation",
                        file=rel,
                        line=lineno,
                        detail=f"Only src/jammate/ui/ may import PySide6 (found {mod})",
                    )
                )

    if tests_dir.is_dir():
        for test_path in sorted(tests_dir.rglob("*.py")):
            rel = test_path.relative_to(repo_root).as_posix()
            tree = ast.parse(test_path.read_text(encoding="utf-8"), filename=rel)
            imported_sleep_aliases: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "time":
                    for alias in node.names:
                        if alias.name == "sleep":
                            imported_sleep_aliases.add(alias.asname or "sleep")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    is_time_sleep = (
                        isinstance(func, ast.Attribute)
                        and func.attr == "sleep"
                        and isinstance(func.value, ast.Name)
                        and func.value.id == "time"
                    ) or (isinstance(func, ast.Name) and func.id in imported_sleep_aliases)
                    if is_time_sleep:
                        violations.append(
                            Violation(
                                rule="deterministic-tests-no-sleep",
                                file=rel,
                                line=node.lineno,
                                detail="Tests must use sample frames/FakeClock, not sleep()",
                            )
                        )

    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify JamMate layered architecture invariants.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON report.")
    args = parser.parse_args(argv)

    violations = check_repository(REPO_ROOT)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": len(violations) == 0,
                    "violation_count": len(violations),
                    "violations": [asdict(v) for v in violations],
                },
                indent=2,
            )
        )
    else:
        if not violations:
            print("Architecture DAG & test determinism check passed (0 violations).")
        else:
            for v in violations:
                print(f"[{v.rule}] {v.file}:{v.line}: {v.detail}", file=sys.stderr)
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
