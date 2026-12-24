//! Human foreground segmentation wrapper (e.g., RMBG-1.4, U²-Net, or MODNet in ONNX format).

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array4;
use ort::{session::Session, value::Tensor};

use crate::geometry::BodyMask;

/// Wraps an ONNX foreground segmentation model.
pub struct SegmentationModel {
    session: Session,
    input_width: u32,
    input_height: u32,
}

impl SegmentationModel {
    /// Loads an ONNX segmentation model from disk.
    ///
    /// Default input size for U²-Net is `320x320`, MODNet is `512x512`, and RMBG-1.4 is `1024x1024`.
    pub fn load(model_path: impl AsRef<Path>, input_width: u32, input_height: u32) -> Result<Self> {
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
                    "failed to load segmentation ONNX model from {}",
                    model_path.as_ref().display()
                )
            })?;

        Ok(Self {
            session,
            input_width,
            input_height,
        })
    }

    /// Runs foreground segmentation and returns a `BodyMask` resized to the original image size.
    pub fn predict(&mut self, image: &DynamicImage) -> Result<BodyMask> {
        let (orig_w, orig_h) = image.dimensions();
        let resized = image.resize_exact(self.input_width, self.input_height, FilterType::Triangle);
        let rgb = resized.to_rgb8();

        // Standard ImageNet / RMBG normalization to [0, 1] or [-0.5, 0.5]
        let mut input = Array4::<f32>::zeros((
            1,
            3,
            self.input_height as usize,
            self.input_width as usize,
        ));
        for y in 0..self.input_height {
            for x in 0..self.input_width {
                let px = rgb.get_pixel(x, y);
                input[[0, 0, y as usize, x as usize]] = (px[0] as f32 / 255.0) - 0.5;
                input[[0, 1, y as usize, x as usize]] = (px[1] as f32 / 255.0) - 0.5;
                input[[0, 2, y as usize, x as usize]] = (px[2] as f32 / 255.0) - 0.5;
            }
        }

        let input_tensor = Tensor::from_array(input)?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;

        // Extract the first output tensor (shape: [1, 1, H, W] or [1, H, W]).
        let (_shape, raw_slice) = outputs[0].try_extract_tensor::<f32>()?;
        let prob_map = normalize_mask_probabilities(raw_slice);

        // Resize the predicted mask back to the original image dimensions via bilinear interpolation.
        let resized_mask = resize_mask_bilinear(
            &prob_map,
            self.input_width,
            self.input_height,
            orig_w,
            orig_h,
        );

        Ok(BodyMask {
            width: orig_w,
            height: orig_h,
            data: resized_mask,
        })
    }
}

/// Ensures mask values are in `[0.0, 1.0]` (handles models that output raw logits or unnormalized maps).
fn normalize_mask_probabilities(raw: &[f32]) -> Vec<f32> {
    let min_v = raw.iter().copied().fold(f32::INFINITY, f32::min);
    let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let span = max_v - min_v;

    if span <= f32::EPSILON {
        return vec![0.0; raw.len()];
    }

    if min_v >= 0.0 && max_v <= 1.0 {
        raw.to_vec()
    } else {
        raw.iter().map(|&v| (v - min_v) / span).collect()
    }
}

fn resize_mask_bilinear(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    let mut dst = vec![0.0; (dst_w * dst_h) as usize];
    let x_scale = src_w as f32 / dst_w as f32;
    let y_scale = src_h as f32 / dst_h as f32;

    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * y_scale - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - y0 as f32;

        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * x_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx - x0 as f32;

            let v00 = src[(y0 * src_w + x0) as usize];
            let v10 = src[(y0 * src_w + x1) as usize];
            let v01 = src[(y1 * src_w + x0) as usize];
            let v11 = src[(y1 * src_w + x1) as usize];

            let top = v00 * (1.0 - wx) + v10 * wx;
            let bottom = v01 * (1.0 - wx) + v11 * wx;
            dst[(dy * dst_w + dx) as usize] = top * (1.0 - wy) + bottom * wy;
        }
    }

    dst
}
