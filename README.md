# AI Tailor (Rust)

Estimate tailoring body measurements in **centimeters (cm)** and **inches** from:
1. A **front photo**
2. A **side photo**
3. The person's **height** (text input, e.g. `"175 cm"`, `"1.75 m"`, `"5'9\""`, `"69 in"`)

---

## Project Structure

```text
ai-tailor/
├── Cargo.toml                 # Dependencies (ort, image, ndarray, clap, serde)
└── src/
    ├── main.rs                # CLI entrypoint (--front, --side, --height, --fit, --validate)
    ├── units.rs               # Flexible height parser & cm/inch Measurement type
    ├── geometry.rs            # Pixel-to-cm calibration, torso slicing, Ramanujan ellipse math
    ├── suit.rs                # SuitFit ease profiles & training feature logging
    ├── validate.rs            # MAE & ±2cm accuracy validation against tape-measure CSVs
    ├── tailor.rs              # High-level AiTailor pipeline + synthetic --demo mode
    └── models/
        ├── mod.rs
        ├── segmentation.rs    # ONNX Runtime wrapper for RMBG-1.4 / U²-Net / MODNet
        └── pose.rs            # ONNX Runtime wrapper for YOLOv8-Pose (17 COCO keypoints)
```

---

## 1. One-Command Setup (New Machine)

Run the included setup script to install Rust, download Cargo packages, run tests, and verify `--demo` mode:

```bash
chmod +x setup.sh
./setup.sh
```

Or install Rust manually on macOS:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

---

## 2. Quick Test (Demo Mode — No Model Weights Needed)

```bash
cargo run -- --demo --height "175 cm"
cargo run -- --demo --height "69 in" --json
```

---

## 3. Running on Real Photos

### Download / Export the 2 ONNX Models
Place the `.onnx` files in a `models/` folder:

1. **YOLOv8-Pose** (`models/yolov8n-pose.onnx`):
   ```bash
   pip install ultralytics
   yolo export model=yolov8n-pose.pt format=onnx imgsz=640
   ```
2. **Foreground Segmentation** (`models/rmbg-1.4.onnx` or `u2net.onnx`):
   - Download `RMBG-1.4` ONNX from Hugging Face (`briaai/RMBG-1.4`) or export `U²-Net` / `MODNet` to ONNX.

### Run Inference
```bash
cargo run --release -- \
  --front path/to/front.jpg \
  --side path/to/side.jpg \
  --height "5'9\"" \
  --seg-model models/rmbg-1.4.onnx \
  --seg-size 1024 \
  --pose-model models/yolov8n-pose.onnx
```

---

## 4. Photo Guidelines for Best Accuracy
- **Pose**: Stand straight in a relaxed **A-pose** (arms slightly away from the sides).
- **Clothing**: Fitted clothing (avoid baggy jackets/hoodies).
- **Camera**: Roughly waist/chest height, ~2–3 meters away, full body head-to-toe visible.
- **Background**: Plain, contrasting background.

---

## 5. Where to Get Real Training & Validation Data
- **Amazon BodyM (`s3://amazon-bodym/`)**: Real-world front & side silhouettes paired with real tailor tape measurements (chest, waist, hip, height, weight).
- **Local Tailor / Volunteer Collection**: 50–200 real people with standardized front + side photos and tape-measured ground truth is ideal for calibrating a regression layer on top of the geometry pipeline.
