#!/bin/bash
# Every test suite that needs no NPU, headless: nothing opens on your screen.
#   tests/run_all.sh            (uses $OPENNPU_PY, else ~/.local/share/opennpu/env/bin/python)
# The desktop app tests run in a virtual X display (xvfb-run), never on the real one.
set -u
cd "$(dirname "$0")/.."
PY=${OPENNPU_PY:-$HOME/.local/share/opennpu/env/bin/python}
fail=0
echo "== lint";            "$PY" -m ruff check opennpu tests || fail=1
echo "== unit + api";      "$PY" -m pytest -q -p no:cacheprovider tests/unit tests/qa/test_api.py 2>&1 | tail -2 || fail=1
echo "== desktop (virtual display)"
env -u WAYLAND_DISPLAY -u DISPLAY GDK_BACKEND=x11 OPENNPU_PY="$PY" \
  xvfb-run -a -s "-screen 0 1280x800x24" /usr/bin/python3 -m pytest -q -p no:cacheprovider tests/qa/test_desktop_app.py 2>&1 | tail -2 || fail=1
echo "== web (headless browser)"
(cd tests/e2e && OPENNPU_PY="$PY" npx playwright test --reporter=line 2>&1 | grep -E "✘|passed|failed" | tail -6) || fail=1
exit $fail
