#!/bin/bash
# ── Primary School Classmates Collage – Setup ─────────────────────────────
# Run this once to create the virtual environment and install dependencies.
# Usage: bash setup.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/venv"

echo ""
echo "📦  Creating Python virtual environment …"
python3 -m venv "$VENV"

echo "📥  Installing Pillow and OpenCV (face detection) …"
"$VENV/bin/pip" install --upgrade pip --quiet
"$VENV/bin/pip" install Pillow opencv-python --quiet

echo ""
echo "✅  Setup complete!"
echo ""
echo "To generate the collage, run:"
echo "   $VENV/bin/python3 $SCRIPT_DIR/generate_collage.py"
echo ""
echo "Or activate the environment first:"
echo "   source $VENV/bin/activate"
echo "   python3 generate_collage.py"
echo ""
