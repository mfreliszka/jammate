#!/bin/sh
set -eu
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
exec uv --directory "$REPO_ROOT" run python "$REPO_ROOT/tools/mcp/jammate_mcp.py"
