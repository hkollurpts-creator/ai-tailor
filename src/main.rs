//! CLI & Web UI entrypoint for AI Tailor.
//!
//! Examples:
//!   cargo run -- --serve
//!   cargo run -- --front front.jpg --side side.jpg --height "175 cm" --fit slim
//!   cargo run -- --demo --height "5'9\"" --fit tailored --save-features features.json
//!   cargo run -- --validate ground_truth.csv

mod geometry;
mod models;
mod suit;
mod tailor;
mod units;
mod validate;
mod web;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

use crate::suit::SuitFit;
use crate::tailor::{run_demo, AiTailor};
use crate::units::parse_height_to_cm;
use crate::validate::validate_csv;

#[derive(Debug, Parser)]
#[command(
    name = "ai-tailor",
    about = "Estimate suit tailoring measurements (cm & inches) from front/side photos, height, and fit."
)]
struct Cli {
    /// Start the local web upload UI (http://127.0.0.1:3000).
    #[arg(long)]
    serve: bool,

    /// Port for the web UI when --serve is enabled.
    #[arg(long, default_value_t = 3000)]
    port: u16,

    /// Path to the front-view photo (standing straight in an A-pose).
    #[arg(long, required_unless_present_any = ["demo", "validate", "serve"])]
    front: Option<PathBuf>,

    /// Path to the side-view photo (90-degree profile).
    #[arg(long, required_unless_present_any = ["demo", "validate", "serve"])]
    side: Option<PathBuf>,

    /// Person's real height as text (e.g. "175 cm", "1.75 m", "5'9\"", "69 in").
    #[arg(long, required_unless_present_any = ["validate", "serve"])]
    height: Option<String>,

    /// Suit fit preference (controls garment ease added to body measurements).
    #[arg(long, value_enum, default_value_t = SuitFit::Tailored)]
    fit: SuitFit,

    /// Path to save raw extracted features as JSON (for continuous calibration training).
    #[arg(long)]
    save_features: Option<PathBuf>,

    /// Validate predictions against a ground-truth CSV (`label,predicted_cm,actual_cm`).
    #[arg(long)]
    validate: Option<PathBuf>,

    /// Path to the segmentation ONNX model (e.g. RMBG-1.4, U2-Net, or MODNet).
    #[arg(long, default_value = "models/rmbg-1.4.onnx")]
    seg_model: PathBuf,

    /// Segmentation model input resolution (width=height, e.g. 1024 for RMBG-1.4, 320 for U2-Net).
    #[arg(long, default_value_t = 1024)]
    seg_size: u32,

    /// Path to the YOLOv8-Pose ONNX model (e.g. yolov8n-pose.onnx).
    #[arg(long, default_value = "models/yolov8n-pose.onnx")]
    pose_model: PathBuf,

    /// Output measurements as JSON instead of a formatted table.
    #[arg(long)]
    json: bool,

    /// Run with a synthetic demo silhouette (no ONNX model files or photos required).
    #[arg(long)]
    demo: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.serve {
        return web::serve(cli.port, cli.seg_model, cli.pose_model, cli.seg_size).await;
    }

    if let Some(csv_path) = &cli.validate {
        let report = validate_csv(csv_path)?;
        report.print();
        return Ok(());
    }

    let height_str = cli.height.as_deref().expect("clap enforces --height");
    let height_cm = parse_height_to_cm(height_str)
        .with_context(|| format!("invalid --height value '{height_str}'"))?;

    let (measurements, features) = if cli.demo {
        run_demo(height_cm, cli.fit)?
    } else {
        let front_path = cli.front.as_ref().expect("clap enforces --front");
        let side_path = cli.side.as_ref().expect("clap enforces --side");

        let front_img = image::open(front_path)
            .with_context(|| format!("failed to open front image {}", front_path.display()))?;
        let side_img = image::open(side_path)
            .with_context(|| format!("failed to open side image {}", side_path.display()))?;

        let mut tailor = AiTailor::load(
            &cli.seg_model,
            &cli.pose_model,
            (cli.seg_size, cli.seg_size),
        )?;
        tailor.measure_from_images(&front_img, &side_img, height_cm, cli.fit)?
    };

    if let Some(features_path) = &cli.save_features {
        let json = serde_json::to_string_pretty(&features)?;
        std::fs::write(features_path, json).with_context(|| {
            format!(
                "failed to write training features to {}",
                features_path.display()
            )
        })?;
    }

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&measurements)?);
    } else {
        measurements.print_table();
    }

    Ok(())
}
