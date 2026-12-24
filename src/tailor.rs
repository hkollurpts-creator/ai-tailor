//! High-level AI Tailor pipeline: combines front/side photos, height, and suit fit into measurements.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use image::DynamicImage;
use serde::Serialize;

use crate::geometry::{
    calibrate_cm_per_pixel, ramanujan_ellipse_circumference_cm, BodyMask, Point2D,
};
use crate::models::pose::{PoseKeypoints, PoseModel};
use crate::models::segmentation::SegmentationModel;
use crate::suit::{RawBodyFeatures, SuitFit, TrainingFeatureRecord};
use crate::units::Measurement;

const MASK_THRESHOLD: f32 = 0.5;

/// Complete set of body and suit garment measurements in both centimeters and inches.
#[derive(Debug, Clone, Serialize)]
pub struct TailorMeasurements {
    pub fit: SuitFit,
    pub height: Measurement,
    pub neck: Measurement,
    pub shoulder_width: Measurement,
    pub body_chest: Measurement,
    pub suit_chest: Measurement,
    pub body_waist: Measurement,
    pub suit_waist: Measurement,
    pub body_hip: Measurement,
    pub suit_hip: Measurement,
    pub sleeve_length: Measurement,
    pub inseam: Measurement,
    pub outseam: Measurement,
    pub body_thigh: Measurement,
    pub suit_thigh: Measurement,
}

impl TailorMeasurements {
    /// Prints a clean, human-readable tailoring measurement table.
    pub fn print_table(&self) {
        println!("\n=== AI Tailor Measurements (Suit Fit: {}) ===", self.fit);
        println!("{:<18} | {:>10} | {:>10}", "Measurement", "cm", "inches");
        println!("{:-<18}-+-{:-<10}-+-{:-<10}", "", "", "");
        let rows = [
            ("Height", self.height),
            ("Neck", self.neck),
            ("Shoulder Width", self.shoulder_width),
            ("Body Chest", self.body_chest),
            ("Suit Chest", self.suit_chest),
            ("Body Waist", self.body_waist),
            ("Suit Waist", self.suit_waist),
            ("Body Hip", self.body_hip),
            ("Suit Hip", self.suit_hip),
            ("Sleeve Length", self.sleeve_length),
            ("Inseam", self.inseam),
            ("Outseam", self.outseam),
            ("Body Thigh", self.body_thigh),
            ("Suit Thigh", self.suit_thigh),
        ];
        for (name, m) in rows {
            println!("{:<18} | {:>8.1}   | {:>8.1}", name, m.cm, m.inches);
        }
        println!();
    }
}

/// Orchestrates segmentation + pose estimation + anthropometric geometry.
pub struct AiTailor {
    segmentation: SegmentationModel,
    pose: PoseModel,
}

impl AiTailor {
    /// Loads the segmentation and pose ONNX models from disk.
    pub fn load(
        seg_model_path: impl AsRef<Path>,
        pose_model_path: impl AsRef<Path>,
        seg_input_size: (u32, u32),
    ) -> Result<Self> {
        let segmentation =
            SegmentationModel::load(seg_model_path, seg_input_size.0, seg_input_size.1)?;
        let pose = PoseModel::load(pose_model_path)?;
        Ok(Self { segmentation, pose })
    }

    /// Estimates body & suit measurements from front image, side image, real height (cm), and fit.
    pub fn measure_from_images(
        &mut self,
        front_img: &DynamicImage,
        side_img: &DynamicImage,
        height_cm: f64,
        fit: SuitFit,
    ) -> Result<(TailorMeasurements, TrainingFeatureRecord)> {
        let front_mask = self
            .segmentation
            .predict(front_img)
            .context("front image segmentation failed")?;
        let side_mask = self
            .segmentation
            .predict(side_img)
            .context("side image segmentation failed")?;

        let front_pose = self
            .pose
            .predict(front_img)
            .context("front image pose detection failed")?;
        let side_pose = self
            .pose
            .predict(side_img)
            .context("side image pose detection failed")?;

        compute_measurements(
            height_cm,
            fit,
            &front_mask,
            &side_mask,
            &front_pose,
            &side_pose,
        )
    }
}

/// Computes all body + suit measurements and returns a training-ready feature record.
pub fn compute_measurements(
    height_cm: f64,
    fit: SuitFit,
    front_mask: &BodyMask,
    side_mask: &BodyMask,
    front_pose: &PoseKeypoints,
    side_pose: &PoseKeypoints,
) -> Result<(TailorMeasurements, TrainingFeatureRecord)> {
    let front_cm_per_px = calibrate_cm_per_pixel(height_cm, front_mask, MASK_THRESHOLD)
        .ok_or_else(|| anyhow!("could not detect full body silhouette in front photo"))?;
    let side_cm_per_px = calibrate_cm_per_pixel(height_cm, side_mask, MASK_THRESHOLD)
        .ok_or_else(|| anyhow!("could not detect full body silhouette in side photo"))?;

    let front_shoulder_c = front_pose.shoulder_center();
    let front_hip_c = front_pose.hip_center();
    let side_shoulder_c = side_pose.shoulder_center();
    let side_hip_c = side_pose.hip_center();

    let front_torso_h = (front_hip_c.y - front_shoulder_c.y).max(1.0);
    let side_torso_h = (side_hip_c.y - side_shoulder_c.y).max(1.0);

    let front_neck_y = (front_shoulder_c.y - 0.14 * front_torso_h).max(0.0);
    let side_neck_y = (side_shoulder_c.y - 0.14 * side_torso_h).max(0.0);

    let front_chest_y = front_shoulder_c.y + 0.28 * front_torso_h;
    let side_chest_y = side_shoulder_c.y + 0.28 * side_torso_h;

    let front_waist_y = front_shoulder_c.y + 0.68 * front_torso_h;
    let side_waist_y = side_shoulder_c.y + 0.68 * side_torso_h;

    let neck_cm = slice_circumference(
        front_mask,
        side_mask,
        front_neck_y,
        front_shoulder_c.x,
        side_neck_y,
        side_shoulder_c.x,
        front_cm_per_px,
        side_cm_per_px,
    );

    let chest_cm = slice_circumference(
        front_mask,
        side_mask,
        front_chest_y,
        front_shoulder_c.x,
        side_chest_y,
        side_shoulder_c.x,
        front_cm_per_px,
        side_cm_per_px,
    );

    let waist_cm = slice_circumference(
        front_mask,
        side_mask,
        front_waist_y,
        front_hip_c.x,
        side_waist_y,
        side_hip_c.x,
        front_cm_per_px,
        side_cm_per_px,
    );

    let hip_cm = slice_circumference(
        front_mask,
        side_mask,
        front_hip_c.y,
        front_hip_c.x,
        side_hip_c.y,
        side_hip_c.x,
        front_cm_per_px,
        side_cm_per_px,
    );

    let front_thigh_y =
        front_pose.left_hip.y + 0.25 * (front_pose.left_knee.y - front_pose.left_hip.y);
    let side_thigh_y =
        side_pose.left_hip.y + 0.25 * (side_pose.left_knee.y - side_pose.left_hip.y);
    let thigh_cm = slice_circumference(
        front_mask,
        side_mask,
        front_thigh_y,
        front_pose.left_hip.x,
        side_thigh_y,
        side_pose.left_hip.x,
        front_cm_per_px,
        side_cm_per_px,
    );

    let shoulder_width_cm =
        front_pose.left_shoulder.distance_to(&front_pose.right_shoulder) * front_cm_per_px;

    let left_sleeve_cm = (front_pose.left_shoulder.distance_to(&front_pose.left_elbow)
        + front_pose.left_elbow.distance_to(&front_pose.left_wrist))
        * front_cm_per_px;
    let right_sleeve_cm = (front_pose.right_shoulder.distance_to(&front_pose.right_elbow)
        + front_pose.right_elbow.distance_to(&front_pose.right_wrist))
        * front_cm_per_px;
    let sleeve_length_cm = (left_sleeve_cm + right_sleeve_cm) * 0.5;

    let outseam_cm = front_pose.left_hip.distance_to(&front_pose.left_ankle) * front_cm_per_px;
    let inseam_cm = outseam_cm * 0.92;

    let (chest_ease, waist_ease, hip_ease, thigh_ease) = fit.ease_cm();

    let measurements = TailorMeasurements {
        fit,
        height: Measurement::from_cm(height_cm),
        neck: Measurement::from_cm(neck_cm),
        shoulder_width: Measurement::from_cm(shoulder_width_cm),
        body_chest: Measurement::from_cm(chest_cm),
        suit_chest: Measurement::from_cm(chest_cm + chest_ease),
        body_waist: Measurement::from_cm(waist_cm),
        suit_waist: Measurement::from_cm(waist_cm + waist_ease),
        body_hip: Measurement::from_cm(hip_cm),
        suit_hip: Measurement::from_cm(hip_cm + hip_ease),
        sleeve_length: Measurement::from_cm(sleeve_length_cm),
        inseam: Measurement::from_cm(inseam_cm),
        outseam: Measurement::from_cm(outseam_cm),
        body_thigh: Measurement::from_cm(thigh_cm),
        suit_thigh: Measurement::from_cm(thigh_cm + thigh_ease),
    };

    let features = TrainingFeatureRecord {
        height_cm,
        fit,
        front_cm_per_px,
        side_cm_per_px,
        raw_body_cm: RawBodyFeatures {
            neck: neck_cm,
            shoulder_width: shoulder_width_cm,
            chest: chest_cm,
            waist: waist_cm,
            hip: hip_cm,
            sleeve_length: sleeve_length_cm,
            inseam: inseam_cm,
            outseam: outseam_cm,
            thigh: thigh_cm,
        },
    };

    Ok((measurements, features))
}

#[allow(clippy::too_many_arguments)]
fn slice_circumference(
    front_mask: &BodyMask,
    side_mask: &BodyMask,
    front_y: f32,
    front_cx: f32,
    side_y: f32,
    side_cx: f32,
    front_cm_per_px: f64,
    side_cm_per_px: f64,
) -> f64 {
    let width_px = front_mask.central_span_px(front_y, front_cx, 3, MASK_THRESHOLD);
    let depth_px = side_mask.central_span_px(side_y, side_cx, 3, MASK_THRESHOLD);

    let width_cm = width_px * front_cm_per_px;
    let depth_cm = depth_px * side_cm_per_px;
    ramanujan_ellipse_circumference_cm(width_cm, depth_cm)
}

/// Generates a synthetic front/side silhouette and pose for `--demo` mode so users
/// can test the measurement pipeline before downloading `.onnx` weights.
pub fn run_demo(
    height_cm: f64,
    fit: SuitFit,
) -> Result<(TailorMeasurements, TrainingFeatureRecord)> {
    let w = 200u32;
    let h = 400u32;
    let mut front_data = vec![0.0_f32; (w * h) as usize];
    let mut side_data = vec![0.0_f32; (w * h) as usize];

    for y in 20..380u32 {
        let half_w = match y {
            20..=60 => 14,
            61..=80 => 10,
            81..=145 => 32,
            146..=195 => 26,
            196..=230 => 33,
            _ => 12,
        };
        let half_d = match y {
            20..=60 => 16,
            61..=80 => 10,
            81..=145 => 22,
            146..=195 => 19,
            196..=230 => 22,
            _ => 11,
        };

        for x in (100 - half_w)..=(100 + half_w) {
            front_data[(y * w + x) as usize] = 1.0;
        }
        for x in (100 - half_d)..=(100 + half_d) {
            side_data[(y * w + x) as usize] = 1.0;
        }
    }

    let front_mask = BodyMask {
        width: w,
        height: h,
        data: front_data,
    };
    let side_mask = BodyMask {
        width: w,
        height: h,
        data: side_data,
    };

    let pt = |x: f32, y: f32| Point2D {
        x,
        y,
        confidence: 0.99,
    };
    let make_pose = |cx: f32, shoulder_half: f32, hip_half: f32| PoseKeypoints {
        nose: pt(cx, 40.0),
        left_eye: pt(cx - 4.0, 36.0),
        right_eye: pt(cx + 4.0, 36.0),
        left_ear: pt(cx - 10.0, 40.0),
        right_ear: pt(cx + 10.0, 40.0),
        left_shoulder: pt(cx - shoulder_half, 85.0),
        right_shoulder: pt(cx + shoulder_half, 85.0),
        left_elbow: pt(cx - shoulder_half - 10.0, 140.0),
        right_elbow: pt(cx + shoulder_half + 10.0, 140.0),
        left_wrist: pt(cx - shoulder_half - 14.0, 195.0),
        right_wrist: pt(cx + shoulder_half + 14.0, 195.0),
        left_hip: pt(cx - hip_half, 210.0),
        right_hip: pt(cx + hip_half, 210.0),
        left_knee: pt(cx - hip_half, 290.0),
        right_knee: pt(cx + hip_half, 290.0),
        left_ankle: pt(cx - hip_half, 370.0),
        right_ankle: pt(cx + hip_half, 370.0),
    };

    let front_pose = make_pose(100.0, 38.0, 20.0);
    let side_pose = make_pose(100.0, 4.0, 4.0);

    compute_measurements(
        height_cm,
        fit,
        &front_mask,
        &side_mask,
        &front_pose,
        &side_pose,
    )
}
