//! Unit parsing and dual-unit (cm / inches) measurement representation.

use serde::Serialize;
use thiserror::Error;

const CM_PER_INCH: f64 = 2.54;
const CM_PER_FOOT: f64 = 30.48;

#[derive(Debug, Error)]
pub enum HeightParseError {
    #[error("height input is empty")]
    Empty,
    #[error("could not parse height from '{0}'. Examples: '175 cm', '1.75 m', '5\\'9\"', '69 in'")]
    InvalidFormat(String),
    #[error("height {0:.1} cm is outside realistic human range (50 cm - 260 cm)")]
    OutOfRange(f64),
}

/// A physical body measurement stored in centimeters and formatted in both cm and inches.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Measurement {
    pub cm: f64,
    pub inches: f64,
}

impl Measurement {
    /// Creates a `Measurement` from a value in centimeters, rounding to 1 decimal place for display.
    pub fn from_cm(cm: f64) -> Self {
        let rounded_cm = (cm * 10.0).round() / 10.0;
        let rounded_in = ((cm / CM_PER_INCH) * 10.0).round() / 10.0;
        Self {
            cm: rounded_cm,
            inches: rounded_in,
        }
    }
}

impl std::fmt::Display for Measurement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.1} cm ({:.1} in)", self.cm, self.inches)
    }
}

/// Parses human height from flexible text input into centimeters.
///
/// Supported formats:
/// - Centimeters: `"175"`, `"175 cm"`, `"175cm"`
/// - Meters: `"1.75 m"`, `"1.75m"`
/// - Feet & inches: `"5'9\""`, `"5'9"`, `"5 ft 9 in"`, `"5 9"`
/// - Inches: `"69 in"`, `"69\""`
pub fn parse_height_to_cm(input: &str) -> Result<f64, HeightParseError> {
    let raw = input.trim().to_lowercase();
    if raw.is_empty() {
        return Err(HeightParseError::Empty);
    }

    let cm = if raw.ends_with("cm") {
        let num = raw.trim_end_matches("cm").trim();
        parse_number(num, input)?
    } else if raw.ends_with('m') && !raw.ends_with("cm") {
        let num = raw.trim_end_matches('m').trim();
        parse_number(num, input)? * 100.0
    } else if raw.contains('\'') || raw.contains("ft") {
        parse_feet_and_inches(&raw, input)?
    } else if raw.ends_with("in") || raw.ends_with('"') {
        let num = raw.trim_end_matches("in").trim_end_matches('"').trim();
        parse_number(num, input)? * CM_PER_INCH
    } else {
        // Bare number: values < 3.0 are treated as meters, otherwise centimeters.
        let val = parse_number(&raw, input)?;
        if val < 3.0 {
            val * 100.0
        } else {
            val
        }
    };

    if !(50.0..=260.0).contains(&cm) {
        return Err(HeightParseError::OutOfRange(cm));
    }

    Ok(cm)
}

fn parse_number(s: &str, original: &str) -> Result<f64, HeightParseError> {
    s.parse::<f64>()
        .map_err(|_| HeightParseError::InvalidFormat(original.to_string()))
}

fn parse_feet_and_inches(raw: &str, original: &str) -> Result<f64, HeightParseError> {
    let normalized = raw.replace("ft", "'").replace("in", "").replace('"', "");
    let parts: Vec<&str> = normalized.split('\'').collect();
    if parts.len() != 2 {
        return Err(HeightParseError::InvalidFormat(original.to_string()));
    }

    let feet = parse_number(parts[0].trim(), original)?;
    let inches_str = parts[1].trim();
    let inches = if inches_str.is_empty() {
        0.0
    } else {
        parse_number(inches_str, original)?
    };

    Ok(feet * CM_PER_FOOT + inches * CM_PER_INCH)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_various_height_formats() {
        assert!((parse_height_to_cm("175 cm").unwrap() - 175.0).abs() < 0.01);
        assert!((parse_height_to_cm("1.75 m").unwrap() - 175.0).abs() < 0.01);
        assert!((parse_height_to_cm("5'9\"").unwrap() - 175.26).abs() < 0.1);
        assert!((parse_height_to_cm("69 in").unwrap() - 175.26).abs() < 0.1);
        assert!((parse_height_to_cm("180").unwrap() - 180.0).abs() < 0.01);
    }

    #[test]
    fn converts_cm_to_inches() {
        let m = Measurement::from_cm(100.0);
        assert_eq!(m.cm, 100.0);
        assert_eq!(m.inches, 39.4);
    }
}
