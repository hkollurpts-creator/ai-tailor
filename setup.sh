#!/usr/bin/env bash
# Portable setup script for AI Tailor.
# Run this on a new Mac or Linux machine to install Rust, fetch dependencies,
# run unit tests, and prepare the models directory.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "==> Setting up AI Tailor in: $PROJECT_DIR"

# 1. Install Rust toolchain (rustup + cargo) if missing
if ! command -v cargo >/dev/null 2>&1; then
  echo "==> Rust not found. Installing via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
  # shellcheck source=/dev/null
  source "$HOME/.cargo/env"
else
  echo "==> Rust already installed: $(rustc --version)"
fi

# Ensure cargo is in PATH for the rest of this script
if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck source=/dev/null
  source "$HOME/.cargo/env"
fi

# 2. Create models directory
mkdir -p "$PROJECT_DIR/models"

# 3. Fetch Rust crate dependencies and run unit tests
echo "==> Fetching Rust dependencies..."
cargo fetch

echo "==> Running unit tests..."
cargo test

# 4. Run demo check
echo "==> Verifying CLI with --demo mode..."
cargo run --quiet -- --demo --height "175 cm"

cat <<'EOF'

==> Setup complete!

Next steps:
1. Place your ONNX model files in ./models/:
   - models/yolov8n-pose.onnx  (export with: pip install ultralytics && yolo export model=yolov8n-pose.pt format=onnx imgsz=640)
   - models/rmbg-1.4.onnx      (or u2net.onnx / modnet.onnx)

2. Run on real photos:
   cargo run --release -- \
     --front path/to/front.jpg \
     --side path/to/side.jpg \
     --height "5'9\""
EOF
