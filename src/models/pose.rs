//! 2D Human Pose Estimation wrapper for YOLOv8-Pose (17 COCO keypoints) in ONNX format.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array4;
use ort::{session::Session, value::Tensor};

use crate::geometry::Point2D;

const YOLO_INPUT_SIZE: u32 = 640;
const NUM_COCO_KEYPOINTS: usize = 17;

/// Standard 17 COCO body keypoints predicted by YOLOv8-Pose.
#[derive(Debug, Clone)]
pub struct PoseKeypoints {
    pub nose: Point2D,
    pub left_eye: Point2D,
    pub right_eye: Point2D,
    pub left_ear: Point2D,
    pub right_ear: Point2D,
    pub left_shoulder: Point2D,
    pub right_shoulder: Point2D,
    pub left_elbow: Point2D,
    pub right_elbow: Point2D,
    pub left_wrist: Point2D,
    pub right_wrist: Point2D,
    pub left_hip: Point2D,
    pub right_hip: Point2D,
    pub left_knee: Point2D,
    pub right_knee: Point2D,
    pub left_ankle: Point2D,
    pub right_ankle: Point2D,
}

impl PoseKeypoints {
    pub fn shoulder_center(&self) -> Point2D {
        self.left_shoulder.midpoint(&self.right_shoulder)
    }

    pub fn hip_center(&self) -> Point2D {
        self.left_hip.midpoint(&self.right_hip)
    }

    pub fn ankle_center(&self) -> Point2D {
        self.left_ankle.midpoint(&self.right_ankle)
    }

    pub fn ear_center(&self) -> Point2D {
        self.left_ear.midpoint(&self.right_ear)
    }
}

/// Wraps a YOLOv8-Pose ONNX model (`yolov8n-pose.onnx`, `yolov8m-pose.onnx`, etc.).
pub struct PoseModel {
    session: Session,
}

impl PoseModel {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self> {
        let env = ort::init()
            .build()
            .map_err(|e| anyhow!("failed to initialize ONNX Runtime: {e}"))?;
        let session = Session::builder(&env)
            .map_err(|e| anyhow!("failed to create ONNX session builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("failed to configure ONNX threads: {e}"))?
            .commit_from_file(model_path.as_ref())
            .with_context(|| {
                format!(
                    "failed to load pose ONNX model from {}",
                    model_path.as_ref().display()
                )
            })?;

        Ok(Self { session })
    }

    /// Detects the highest-confidence person and returns their 17 COCO keypoints
    /// mapped back into original image pixel coordinates.
    pub fn predict(&mut self, image: &DynamicImage) -> Result<PoseKeypoints> {
        let (orig_w, orig_h) = image.dimensions();
        let (tensor, scale, pad_x, pad_y) = letterbox_to_tensor(image, YOLO_INPUT_SIZE);

        let input_tensor = Tensor::from_array(tensor)?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;

        // YOLOv8-Pose output shape is typically [1, 56, 8400]
        // where 56 = 4 (cx, cy, w, h) + 1 (person conf) + 17 * 3 (x, y, conf).
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        if shape.len() != 3 || shape[1] < 56 {
            return Err(anyhow!("unexpected YOLOv8-Pose output shape: {:?}", shape));
        }

        let num_anchors = shape[2] as usize;
        let stride = num_anchors;

        // Pick the anchor with the highest person confidence (row 4).
        let mut best_anchor = None;
        let mut best_conf = 0.25_f32;
        for a in 0..num_anchors {
            let conf = data[4 * stride + a];
            if conf > best_conf {
                best_conf = conf;
                best_anchor = Some(a);
            }
        }

        let anchor = best_anchor.ok_or_else(|| {
            anyhow!("no person detected with confidence >= 0.25 in the image")
        })?;

        let mut kps = Vec::with_capacity(NUM_COCO_KEYPOINTS);
        for k in 0..NUM_COCO_KEYPOINTS {
            let base_row = 5 + k * 3;
            let raw_x = data[base_row * stride + anchor];
            let raw_y = data[(base_row + 1) * stride + anchor];
            let kp_conf = data[(base_row + 2) * stride + anchor];

            // Undo letterbox padding and scaling to recover original pixel coordinates.
            let x = ((raw_x - pad_x) / scale).clamp(0.0, orig_w as f32);
            let y = ((raw_y - pad_y) / scale).clamp(0.0, orig_h as f32);
            kps.push(Point2D {
                x,
                y,
                confidence: kp_conf,
            });
        }

        Ok(PoseKeypoints {
            nose: kps[0],
            left_eye: kps[1],
            right_eye: kps[2],
            left_ear: kps[3],
            right_ear: kps[4],
            left_shoulder: kps[5],
            right_shoulder: kps[6],
            left_elbow: kps[7],
            right_elbow: kps[8],
            left_wrist: kps[9],
            right_wrist: kps[10],
            left_hip: kps[11],
            right_hip: kps[12],
            left_knee: kps[13],
            right_knee: kps[14],
            left_ankle: kps[15],
            right_ankle: kps[16],
        })
    }
}

/// Resizes image preserving aspect ratio into a `size x size` square with gray (114) padding.
fn letterbox_to_tensor(image: &DynamicImage, size: u32) -> (Array4<f32>, f32, f32, f32) {
    let (orig_w, orig_h) = image.dimensions();
    let scale = (size as f32 / orig_w as f32).min(size as f32 / orig_h as f32);
    let new_w = (orig_w as f32 * scale).round() as u32;
    let new_h = (orig_h as f32 * scale).round() as u32;

    let pad_x = ((size - new_w) as f32) * 0.5;
    let pad_y = ((size - new_h) as f32) * 0.5;

    let resized = image.resize_exact(new_w, new_h, FilterType::Triangle).to_rgb8();
    let mut tensor = Array4::<f32>::from_elem((1, 3, size as usize, size as usize), 114.0 / 255.0);

    let ox = pad_x.floor() as usize;
    let oy = pad_y.floor() as usize;

    for y in 0..new_h as usize {
        for x in 0..new_w as usize {
            let px = resized.get_pixel(x as u32, y as u32);
            tensor[[0, 0, oy + y, ox + x]] = px[0] as f32 / 255.0;
            tensor[[0, 1, oy + y, ox + x]] = px[1] as f32 / 255.0;
            tensor[[0, 2, oy + y, ox + x]] = px[2] as f32 / 255.0;
        }
    }

    (tensor, scale, pad_x, pad_y)
}
