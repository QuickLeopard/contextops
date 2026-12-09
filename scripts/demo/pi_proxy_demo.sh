#!/usr/bin/env bash
# Live demo: Pi coding agent through the contextops proxy.
# Recorded with: asciinema rec --idle-time-limit 2 -c scripts/demo/pi_proxy_demo.sh
# Self-contained: fresh task dir, fresh log DB, writes+restores ~/.pi/agent/models.json.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
VENV="$REPO/.venv/bin"
PORT=8377
DEMO_DIR="$(mktemp -d /tmp/contextops_demo.XXXXXX)"
DB="$DEMO_DIR/calls.db"
MODELS_JSON="$HOME/.pi/agent/models.json"
MODELS_BACKUP=""

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

cleanup() {
  [ -n "$MODELS_BACKUP" ] && mv "$MODELS_BACKUP" "$MODELS_JSON" 2>/dev/null || rm -f "$MODELS_JSON"
  [ -n "${PROXY_PID:-}" ] && kill "$PROXY_PID" 2>/dev/null || true
  rm -rf "$DEMO_DIR"
}
trap cleanup EXIT

cd "$REPO"
# Quietly load the provider key into the environment (never printed).
set -a; . ./.env; set +a

say "1. Start the ContextOps proxy (reorders + cache-marks + logs every call)"
"$VENV/contextops" proxy --upstream zen --model claude-haiku-4-5 --port "$PORT" --db "$DB" &
PROXY_PID=$!
sleep 2
curl -s "http://127.0.0.1:$PORT/healthz"

say "2. Point Pi at the proxy — one baseUrl override, zero code changes"
[ -f "$MODELS_JSON" ] && MODELS_BACKUP="$(mktemp)" && cp "$MODELS_JSON" "$MODELS_BACKUP"
cat > "$MODELS_JSON" << 'JSON'
{ "providers": { "anthropic": { "baseUrl": "http://127.0.0.1:8377" } } }
JSON
cat "$MODELS_JSON"

say "4. Task 1: implement md2html to spec until the 12-test pytest gate passes"
mkdir -p "$DEMO_DIR/repo/tests"
cp "$REPO/scripts/demo/SPEC.md" "$DEMO_DIR/repo/SPEC.md"
cp "$REPO/scripts/demo/test_md2html.py" "$DEMO_DIR/repo/tests/test_md2html.py"
cd "$DEMO_DIR/repo"
ls

say "5. Run Pi (claude-haiku-4-5 via Zen, through the proxy) — untouched agent"
ANTHROPIC_API_KEY=dummy pi --provider anthropic --model claude-haiku-4-5 \
  --api-key dummy -p "Read SPEC.md and implement md2html.py so that 'python -m pytest tests/ -q' passes completely. Iterate until green. Do NOT modify anything under tests/. Report which tests passed." 2>&1 | tail -8

say "6. Task 2: a second feature, new module + gate, same proxy session"
cp "$REPO/scripts/demo/FEATURE2.md" "$DEMO_DIR/repo/FEATURE2.md"
cp "$REPO/scripts/demo/test_logstats.py" "$DEMO_DIR/repo/tests/test_logstats.py"
ANTHROPIC_API_KEY=dummy pi --provider anthropic --model claude-haiku-4-5 \
  --api-key dummy -p "Read FEATURE2.md and implement logstats.py so that the new logstats tests pass (run 'python -m pytest tests/test_logstats.py -q'). Do NOT modify anything under tests/. Iterate until green." 2>&1 | tail -8

say "7. Prove it: both gates green"
"$VENV/python" -m pytest tests/ -q 2>&1 | tail -2

say "8. What did the proxy see? (live health endpoint)"
curl -s "http://127.0.0.1:$PORT/healthz" | "$VENV/python" -m json.tool

say "9. The doctor's verdict on this session"
"$VENV/contextops" doctor --db "$DB"

say "10. The artifact: real HTML, built by an agent, cached prefix on every call"
printf '# Hello ContextOps\n\nBuilt **by an agent** through the proxy.\n' > page.md
python3 md2html.py page.md -o page.html && cat page.html
