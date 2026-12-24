//! CLI entrypoint for AI Tailor.
//!
//! Example:
//!   cargo run -- --front front.jpg --side side.jpg --height "175 cm"
//!   cargo run -- --demo --height "5'9\""

mod geometry;
mod models;
mod tailor;
mod units;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;

use crate::tailor::{run_demo, AiTailor};
use crate::units::parse_height_to_cm;

#[derive(Debug, Parser)]
#[command(
    name = "ai-tailor",
    about = "Estimate tailoring body measurements (cm & inches) from front/side photos and height."
)]
struct Cli {
    /// Path to the front-view photo (standing straight in an A-pose).
    #[arg(long, required_unless_present = "demo")]
    front: Option<PathBuf>,

    /// Path to the side-view photo (90-degree profile).
    #[arg(long, required_unless_present = "demo")]
    side: Option<PathBuf>,

    /// Person's real height as text (e.g. "175 cm", "1.75 m", "5'9\"", "69 in").
    #[arg(long)]
    height: String,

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

fn main() -> Result<()> {
    let cli = Cli::parse();
    let height_cm = parse_height_to_cm(&cli.height)
        .with_context(|| format!("invalid --height value '{}'", cli.height))?;

    let measurements = if cli.demo {
        run_demo(height_cm)?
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
        tailor.measure_from_images(&front_img, &side_img, height_cm)?
    };

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&measurements)?);
    } else {
        measurements.print_table();
    }

    Ok(())
}
