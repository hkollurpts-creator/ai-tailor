//! Suit fit profiles, tailoring ease allowances, and training feature logging.

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Suit fit preference chosen by the customer/tailor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SuitFit {
    /// Close-fitting modern silhouette (minimal ease).
    Slim,
    /// Balanced tailored fit (standard modern suit ease).
    Tailored,
    /// Traditional comfortable cut.
    Classic,
    /// Generous room through chest, waist, and seat.
    Relaxed,
}

impl SuitFit {
    /// Returns garment ease (in cm) added on top of raw body circumferences for a suit.
    ///
    /// Order: `(chest_ease_cm, waist_ease_cm, hip_ease_cm, thigh_ease_cm)`.
    pub fn ease_cm(self) -> (f64, f64, f64, f64) {
        match self {
            SuitFit::Slim => (6.0, 4.0, 4.5, 3.5),
            SuitFit::Tailored => (9.0, 6.5, 7.0, 5.0),
            SuitFit::Classic => (12.0, 9.0, 9.5, 6.5),
            SuitFit::Relaxed => (15.0, 12.0, 12.0, 8.0),
        }
    }
}

impl std::fmt::Display for SuitFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            SuitFit::Slim => "slim",
            SuitFit::Tailored => "tailored",
            SuitFit::Classic => "classic",
            SuitFit::Relaxed => "relaxed",
        };
        write!(f, "{label}")
    }
}

/// Raw extracted features saved as JSON for continuous learning / Stage-2 calibration.
///
/// When a human tailor adjusts any measurement, append the final ground-truth values
/// alongside these raw features to build your training dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingFeatureRecord {
    pub height_cm: f64,
    pub fit: SuitFit,
    pub front_cm_per_px: f64,
    pub side_cm_per_px: f64,
    pub raw_body_cm: RawBodyFeatures,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawBodyFeatures {
    pub neck: f64,
    pub shoulder_width: f64,
    pub chest: f64,
    pub waist: f64,
    pub hip: f64,
    pub sleeve_length: f64,
    pub inseam: f64,
    pub outseam: f64,
    pub thigh: f64,
}
