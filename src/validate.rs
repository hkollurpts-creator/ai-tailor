//! Validation helpers: compare AI Tailor predictions against real tailor tape measurements.

use std::path::Path;

use anyhow::{anyhow, Context, Result};

/// Summary error metrics across a set of body/suit measurements.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    pub sample_count: usize,
    pub mean_abs_error_cm: f64,
    pub mean_abs_error_in: f64,
    pub max_abs_error_cm: f64,
    pub within_2cm_pct: f64,
}

impl ValidationReport {
    pub fn print(&self) {
        println!("\n=== Validation Report ===");
        println!("Samples evaluated : {}", self.sample_count);
        println!(
            "Mean Abs Error    : {:.2} cm ({:.2} in)",
            self.mean_abs_error_cm, self.mean_abs_error_in
        );
        println!("Max Abs Error     : {:.2} cm", self.max_abs_error_cm);
        println!("Within ±2.0 cm    : {:.1}%\n", self.within_2cm_pct);
    }
}

/// Evaluates a simple CSV file with columns: `label,predicted_cm,actual_cm`.
///
/// Use this to benchmark AI Tailor predictions against real tape-measure ground truth.
pub fn validate_csv(csv_path: impl AsRef<Path>) -> Result<ValidationReport> {
    let content = std::fs::read_to_string(csv_path.as_ref())
        .with_context(|| format!("failed to read validation CSV {}", csv_path.as_ref().display()))?;

    let mut errors_cm = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        // Skip header row if present.
        if idx == 0 && trimmed.to_lowercase().contains("predicted") {
            continue;
        }

        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() < 3 {
            return Err(anyhow!(
                "line {} in {} must have at least 3 comma-separated columns: label,predicted_cm,actual_cm",
                idx + 1,
                csv_path.as_ref().display()
            ));
        }

        let pred: f64 = parts[1]
            .trim()
            .parse()
            .with_context(|| format!("invalid predicted_cm on line {}", idx + 1))?;
        let actual: f64 = parts[2]
            .trim()
            .parse()
            .with_context(|| format!("invalid actual_cm on line {}", idx + 1))?;

        errors_cm.push((pred - actual).abs());
    }

    if errors_cm.is_empty() {
        return Err(anyhow!("no data rows found in {}", csv_path.as_ref().display()));
    }

    let n = errors_cm.len();
    let mae_cm = errors_cm.iter().sum::<f64>() / n as f64;
    let max_cm = errors_cm.iter().copied().fold(0.0_f64, f64::max);
    let within_2cm = errors_cm.iter().filter(|&&e| e <= 2.0).count() as f64 / n as f64 * 100.0;

    Ok(ValidationReport {
        sample_count: n,
        mean_abs_error_cm: mae_cm,
        mean_abs_error_in: mae_cm / 2.54,
        max_abs_error_cm: max_cm,
        within_2cm_pct: within_2cm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_mae_and_within_2cm() {
        let tmp = std::env::temp_dir().join("ai_tailor_val_test.csv");
        std::fs::write(
            &tmp,
            "label,predicted_cm,actual_cm\nchest,101.0,100.0\nwaist,84.0,85.0\nhip,103.0,100.0\n",
        )
        .unwrap();

        let report = validate_csv(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(report.sample_count, 3);
        assert!((report.mean_abs_error_cm - (5.0 / 3.0)).abs() < 1e-6);
        assert!((report.max_abs_error_cm - 3.0).abs() < 1e-6);
        assert!((report.within_2cm_pct - (200.0 / 3.0)).abs() < 1e-4);
    }
}
