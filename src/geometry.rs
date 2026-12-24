//! Anthropometric geometry: pixel-to-cm calibration, silhouette slicing, and ellipse circumferences.

/// A 2D anatomical landmark in original image pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
    pub confidence: f32,
}

impl Point2D {
    pub fn distance_to(&self, other: &Point2D) -> f64 {
        let dx = (self.x - other.x) as f64;
        let dy = (self.y - other.y) as f64;
        (dx * dx + dy * dy).sqrt()
    }

    pub fn midpoint(&self, other: &Point2D) -> Point2D {
        Point2D {
            x: (self.x + other.x) * 0.5,
            y: (self.y + other.y) * 0.5,
            confidence: self.confidence.min(other.confidence),
        }
    }
}

/// Foreground probability mask aligned with the original image dimensions.
#[derive(Debug, Clone)]
pub struct BodyMask {
    pub width: u32,
    pub height: u32,
    /// Row-major probabilities in `[0.0, 1.0]`.
    pub data: Vec<f32>,
}

impl BodyMask {
    pub fn get(&self, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        self.data[(y * self.width + x) as usize]
    }

    /// Finds the vertical top and bottom pixel rows of the person's silhouette.
    pub fn vertical_bounds(&self, threshold: f32) -> Option<(u32, u32)> {
        let mut top: Option<u32> = None;
        let mut bottom: Option<u32> = None;

        for y in 0..self.height {
            let row_has_fg = (0..self.width).any(|x| self.get(x, y) >= threshold);
            if row_has_fg {
                if top.is_none() {
                    top = Some(y);
                }
                bottom = Some(y);
            }
        }

        match (top, bottom) {
            (Some(t), Some(b)) if b > t => Some((t, b)),
            _ => None,
        }
    }

    /// Measures the width (in pixels) of the contiguous foreground segment containing `center_x`
    /// at row `y`, averaged over `y - band ..= y + band` to reduce mask jitter.
    ///
    /// Using the contiguous run around `center_x` prevents outstretched arms in an A-pose
    /// from inflating torso measurements (chest, waist, hip).
    pub fn central_span_px(&self, y_center: f32, center_x: f32, band: i32, threshold: f32) -> f64 {
        let y_mid = y_center.round() as i32;
        let cx = (center_x.round() as i32).clamp(0, self.width as i32 - 1) as u32;

        let mut spans = Vec::new();
        for dy in -band..=band {
            let y = y_mid + dy;
            if y < 0 || y >= self.height as i32 {
                continue;
            }
            let y = y as u32;

            // If center pixel is slightly off-mask, search a small neighborhood for the torso core.
            let seed_x = if self.get(cx, y) >= threshold {
                Some(cx)
            } else {
                (1..=12).find_map(|offset| {
                    let right = cx + offset;
                    if right < self.width && self.get(right, y) >= threshold {
                        return Some(right);
                    }
                    if cx >= offset && self.get(cx - offset, y) >= threshold {
                        return Some(cx - offset);
                    }
                    None
                })
            };

            if let Some(sx) = seed_x {
                let mut left = sx;
                while left > 0 && self.get(left - 1, y) >= threshold {
                    left -= 1;
                }
                let mut right = sx;
                while right + 1 < self.width && self.get(right + 1, y) >= threshold {
                    right += 1;
                }
                spans.push((right - left + 1) as f64);
            }
        }

        if spans.is_empty() {
            0.0
        } else {
            spans.iter().sum::<f64>() / spans.len() as f64
        }
    }
}

/// Computes `cm_per_pixel` from the user's known height and the silhouette's pixel height.
pub fn calibrate_cm_per_pixel(real_height_cm: f64, mask: &BodyMask, threshold: f32) -> Option<f64> {
    let (top_y, bottom_y) = mask.vertical_bounds(threshold)?;
    let pixel_height = (bottom_y - top_y) as f64;
    if pixel_height < 10.0 {
        return None;
    }
    Some(real_height_cm / pixel_height)
}

/// Estimates an anatomical circumference (in cm) from front width and side depth
/// using Ramanujan's second approximation for the perimeter of an ellipse:
///
/// `C ≈ π * (3(a + b) - sqrt((3a + b)(a + 3b)))`
/// where `a = width_cm / 2` and `b = depth_cm / 2`.
pub fn ramanujan_ellipse_circumference_cm(width_cm: f64, depth_cm: f64) -> f64 {
    let a = (width_cm * 0.5).max(0.0);
    let b = (depth_cm * 0.5).max(0.0);
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let term = ((3.0 * a + b) * (a + 3.0 * b)).sqrt();
    std::f64::consts::PI * (3.0 * (a + b) - term)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circle_circumference_matches_pi_d() {
        // When width == depth == 10.0 cm, circumference should be 10 * pi ≈ 31.4159 cm
        let c = ramanujan_ellipse_circumference_cm(10.0, 10.0);
        assert!((c - 10.0 * std::f64::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn central_span_ignores_separated_arms() {
        // 20x5 mask: torso at x=7..=12 (width 6), separated left arm at x=2..=3, right arm at x=16..=17
        let mut data = vec![0.0; 20 * 5];
        for y in 0..5 {
            for x in [2, 3, 7, 8, 9, 10, 11, 12, 16, 17] {
                data[y * 20 + x] = 1.0;
            }
        }
        let mask = BodyMask {
            width: 20,
            height: 5,
            data,
        };
        let span = mask.central_span_px(2.0, 9.5, 1, 0.5);
        assert!((span - 6.0).abs() < 0.01);
    }
}
