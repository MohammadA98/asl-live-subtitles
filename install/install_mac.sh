#!/usr/bin/env bash
# ============================================================
#  ASL Live Subtitles — installer for macOS
#  Run:  bash install/install_mac.sh
# ============================================================
set -e
cd "$(dirname "$0")/.."

echo
echo " ASL Live Subtitles — installing..."
echo

if ! command -v python3 >/dev/null; then
    echo " [!] python3 not found. Install it with:  brew install python@3.12"
    echo "     (or from https://www.python.org/downloads/)"
    exit 1
fi

python3 -c 'import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,12) else 1)' || {
    echo " [!] Unsupported Python version (need 3.9–3.12)."; exit 1; }

[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -e .

cat > "ASL Live Subtitles.command" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")"
source .venv/bin/activate
python -m asl_subtitles
EOF
chmod +x "ASL Live Subtitles.command"

echo
echo " ============================================"
echo "  Done! Double-click 'ASL Live Subtitles.command'"
echo "  to launch the app."
echo
echo "  For Zoom/Discord support, also install OBS"
echo "  Studio once (https://obsproject.com) and"
echo "  start/stop its Virtual Camera one time."
echo " ============================================"
