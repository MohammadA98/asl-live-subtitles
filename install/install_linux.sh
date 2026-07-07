#!/usr/bin/env bash
# ============================================================
#  ASL Live Subtitles — installer for Linux
#  Run:  bash install/install_linux.sh
# ============================================================
set -e
cd "$(dirname "$0")/.."

echo
echo " ASL Live Subtitles — installing..."
echo

if ! command -v python3 >/dev/null; then
    echo " [!] python3 not found. Install with your package manager, e.g.:"
    echo "     sudo apt install python3 python3-venv python3-tk"
    exit 1
fi

python3 -c 'import tkinter' 2>/dev/null || {
    echo " [!] tkinter missing. Install it first:  sudo apt install python3-tk"; exit 1; }

[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -e .

cat > run.sh <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")"
source .venv/bin/activate
python -m asl_subtitles
EOF
chmod +x run.sh

echo
echo " ============================================"
echo "  Done! Launch with:  ./run.sh"
echo
echo "  For the virtual camera (Zoom/Discord):"
echo "    sudo apt install v4l2loopback-dkms"
echo "    sudo modprobe v4l2loopback devices=1 \\"
echo "         card_label='ASL Live Subtitles'"
echo " ============================================"
