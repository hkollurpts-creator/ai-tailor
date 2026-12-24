# AI Tailor — System Design (Simple Guide)

## 1. What Does AI Tailor Do?
You give the system:
1. **Front photo** (standing straight, arms slightly away from the body)
2. **Side photo** (90° side profile)
3. **Height** (in `cm` or `inches`, e.g. `"175 cm"` or `"5'9\""`)
4. **Suit Fit** (`slim`, `tailored`, `classic`, or `relaxed`)

It outputs **body and suit garment measurements** (neck, shoulder width, chest, waist, hip, sleeve length, inseam, outseam, thigh) in **both cm and inches**.

---

## 2. How the System Works (Step-by-Step)

```text
  [Front Photo] + [Side Photo] + [Height Text] + [Suit Fit]
                          │
        ┌─────────────────┴─────────────────┐
        ▼                                   ▼
  Model 1: Segmentation               Model 2: Pose
  (RMBG-1.4 / U²-Net)                 (YOLOv8-Pose)
  "Cuts out the person"               "Finds 17 body joints"
        │                                   │
        └─────────────────┬─────────────────┘
                          ▼
             Geometry & Scale Engine
        - Converts pixels → real cm using height
        - Finds chest/waist/hip width (front) & depth (side)
        - Computes circumferences + adds suit fit ease
                          │
                          ▼
        Output Table / JSON (cm & inches)
```

---

## 3. Which ML Models We Used & Why

### Model 1: Foreground Segmentation — **RMBG-1.4** (or **U²-Net** / **MODNet**)
- **What it does (in simple words):**
  It looks at a photo and separates the **person** from the **background** (wall, door, furniture). It produces a black-and-white silhouette mask (`1.0` = person, `0.0` = background).
- **Why we chose it:**
  - **RMBG-1.4** gives very sharp edges around clothing and hair.
  - **U²-Net / MODNet** are smaller, faster alternatives if you want lightweight CPU inference.
  - Both are **already pretrained**—you don't have to train a segmentation model from scratch.
- **Why AI Tailor needs it:**
  1. To measure your **top-to-bottom pixel height** (head to feet) so we can convert pixels into real centimeters.
  2. To measure how **wide** your chest, waist, and hips are from the front, and how **thick (deep)** they are from the side.

### Model 2: 2D Pose Estimation — **YOLOv8-Pose** (17 COCO Keypoints)
- **What it does (in simple words):**
  It finds the exact `(x, y)` coordinates of **17 body joints/landmarks**:
  - **Head:** nose, eyes, ears
  - **Upper body:** left & right shoulders, elbows, wrists
  - **Lower body:** left & right hips, knees, ankles
- **Why we chose it:**
  - **Fast and accurate** on standard CPU hardware.
  - **Pretrained on COCO**, a massive standard human-pose dataset.
  - Exports cleanly to `.onnx` in one command.
- **Why AI Tailor needs it:**
  - A silhouette alone doesn't know *where* your chest, waist, or shoulders are.
  - YOLOv8-Pose tells us the exact heights to slice the silhouette and gives direct lengths like **shoulder width**, **sleeve length** (shoulder → elbow → wrist), and **outseam** (hip → ankle).

### Why ONNX Runtime (`ort`) in Rust?
- Most AI models are trained in Python, which is heavy to deploy.
- **ONNX** (`.onnx`) is a universal model format: you export a model once, and **Rust** runs it directly at native speed with low memory usage and a single binary.

---

## 4. How Measurements Are Calculated (The Math)

1. **Pixel-to-cm Calibration:**
   $$\text{cm per pixel} = \frac{\text{Real Height (cm)}}{\text{Person's Silhouette Height (pixels)}}$$
   We calibrate the front and side photos **separately**, so even if you stood slightly closer in one photo, both stay accurate.

2. **Arm-Safe Torso Slicing:**
   In an A-pose, your arms are visible next to your torso. Our code (`central_span_px` in `src/geometry.rs`) measures only the **central connected body segment** around your spine center so arms don't inflate your chest or waist.

3. **Circumferences (Chest, Waist, Hip, Neck, Thigh):**
   Using front **width** ($w$) and side **depth** ($d$), we treat the cross-section as an ellipse and compute its perimeter using **Ramanujan's ellipse formula**.

4. **Suit Fit Ease:**
   Suits aren't skin-tight—tailors add breathing room ("ease") based on your chosen fit (`slim`, `tailored`, `classic`, `relaxed`).

---

## 5. Accuracy Targets & Continuous Learning Loop

### Realistic Accuracy Limits
- **Why 0.05 cm (0.5 mm) is not physically possible from 2D photos:**
  - At ~2.5 m camera distance, **1 pixel ≈ 0.15–0.25 cm**.
  - Normal breathing changes chest/waist circumference by **1–2 cm**.
  - Even two human tailors using a physical tape typically differ by **0.5–1.0 cm**.
- **Target Accuracy:** **~0.5–1.5 cm**, which is tailor-grade for custom suits (suits include **6–15 cm** of garment ease and seam allowances).

### How the Model Keeps Learning
- **Stage 1 (Current):** Pretrained Segmentation + Pose + Geometry.
- **Stage 2 (Continuous Learning Loop):**
  1. **Control Inputs:** Fitted clothing, plain background, camera at waist height (~2.5 m away), neutral A-pose.
  2. **Log Features:** Save raw extracted features (`--save-features`) on every measurement run.
  3. **Record Tailor Corrections:** Whenever a tailor adjusts a measurement, pair `(raw_features → final_tailor_cm)`.
  4. **Retrain Calibrator:** Periodically train a lightweight regression/neural model (`suit_calibrator.onnx`) on all accumulated corrections.
  5. **Validation Gate (`--validate`):** Only deploy a new calibrator if Mean Absolute Error (MAE) improves on a held-out real-customer test CSV.
- **Stage 3 (Suit Visualization / Virtual Try-On):**
  - Feed `(front photo, pose, suit reference photo)` into a GPU Virtual Try-On model (e.g., **CatVTON** / **IDM-VTON**) to show how the customer looks wearing the tailored suit.

---

## 6. Code Map

| File | Responsibility |
|---|---|
| `src/main.rs` | CLI flags (`--front`, `--side`, `--height`, `--fit`, `--serve`, `--validate`) |
| `src/web.rs` & `static/index.html` | Browser upload UI & API endpoint |
| `src/units.rs` | Parses `"175 cm"`, `"5'9\""`, `"69 in"` and converts `cm ↔ inches` |
| `src/models/segmentation.rs` | Runs RMBG-1.4 / U²-Net ONNX model |
| `src/models/pose.rs` | Runs YOLOv8-Pose ONNX model |
| `src/geometry.rs` | Scale calibration, torso slicing, ellipse circumference |
| `src/suit.rs` | Suit fit ease allowances & training feature export |
| `src/validate.rs` | Benchmarks predictions against real tape-measure CSVs |
| `src/tailor.rs` | Connects everything into the final `TailorMeasurements` |
