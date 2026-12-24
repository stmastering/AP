use super::{FaceLandmarks, NormalizedPoint};
use thiserror::Error;

pub const BISENET_SKIN_CLASSES: [u8; 3] = [1, 10, 14];
pub const BISENET_EAR_CLASSES: [u8; 2] = [7, 8];
const PROTECTED_FEATURE_CLASSES: [u8; 9] = [2, 3, 4, 5, 6, 9, 11, 12, 13];
const FEATURE_LANDMARK_GROUPS: [&[usize]; 5] = [
    &[33, 160, 158, 133, 153, 144, 145, 163, 7, 246, 161, 159, 157, 173],
    &[362, 385, 387, 263, 373, 380, 374, 390, 249, 466, 388, 386, 384, 398],
    &[70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    &[336, 296, 334, 293, 300, 285, 295, 282, 283, 276],
    &[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78],
];

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MaskError {
    #[error("mask dimensions must be non-zero")]
    EmptyDimensions,
    #[error("label buffer length does not match dimensions")]
    InvalidBufferLength,
    #[error("mask dimensions overflow addressable memory")]
    DimensionOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelMap {
    pub width: u32,
    pub height: u32,
    pub labels: Vec<u8>,
}

impl LabelMap {
    pub fn new(width: u32, height: u32, labels: Vec<u8>) -> Result<Self, MaskError> {
        if width == 0 || height == 0 {
            return Err(MaskError::EmptyDimensions);
        }
        let n = (width as usize)
            .checked_mul(height as usize)
            .ok_or(MaskError::DimensionOverflow)?;
        if labels.len() != n {
            return Err(MaskError::InvalidBufferLength);
        }
        Ok(Self { width, height, labels })
    }
}

/// Resize semantic class IDs with nearest-neighbor sampling; labels are never interpolated.
pub fn resize_label_map_nearest(
    src: &LabelMap,
    width: u32,
    height: u32,
) -> Result<LabelMap, MaskError> {
    if width == 0 || height == 0 {
        return Err(MaskError::EmptyDimensions);
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(MaskError::DimensionOverflow)?;
    let mut labels = vec![0u8; count];
    for y in 0..height as usize {
        let sy = (y * src.height as usize / height as usize).min(src.height as usize - 1);
        for x in 0..width as usize {
            let sx = (x * src.width as usize / width as usize).min(src.width as usize - 1);
            labels[y * width as usize + x] = src.labels[sy * src.width as usize + sx];
        }
    }
    LabelMap::new(width, height, labels)
}

/// Build a soft skin mask directly from parser skin classes; no face-feature exclusions are applied.
pub fn build_skin_mask(labels: &LabelMap, feather_sigma: f32) -> Result<Vec<u8>, MaskError> {
    let alpha = skin_alpha(labels);
    let output = gaussian_blur(&alpha, labels.width, labels.height, feather_sigma)?;
    Ok(output
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
        .collect())
}

/// Match AP's Python FaceMasker: exclude semantic eye/brow/lip classes, protect five
/// MediaPipe feature contours, dilate the guard, feather the skin mask, then clear it.
pub fn build_skin_mask_with_protection(
    labels: &LabelMap,
    landmarks: &FaceLandmarks,
    image_width: u32,
    image_height: u32,
    crop_x0: i32,
    crop_y0: i32,
    feather_sigma: f32,
) -> Result<Vec<u8>, MaskError> {
    if image_width == 0 || image_height == 0 {
        return Err(MaskError::EmptyDimensions);
    }
    let width = labels.width as usize;
    let height = labels.height as usize;
    let mut protected: Vec<bool> = labels
        .labels
        .iter()
        .map(|class| PROTECTED_FEATURE_CLASSES.contains(class))
        .collect();

    for indices in FEATURE_LANDMARK_GROUPS {
        let mut polygon = Vec::with_capacity(indices.len());
        for &index in indices {
            let Some(point) = landmarks.points.get(index) else {
                continue;
            };
            if !point.x.is_finite() || !point.y.is_finite() {
                continue;
            }
            polygon.push((
                (point.x * image_width as f32 - crop_x0 as f32).round_ties_even() as i32,
                (point.y * image_height as f32 - crop_y0 as f32).round_ties_even() as i32,
            ));
        }
        let hull = convex_hull(polygon);
        fill_convex_polygon(&mut protected, width, height, &hull);
    }

    let guard_size = ((labels.width.min(labels.height) as f32 * 0.012)
        .round_ties_even() as usize)
        .max(3)
        | 1;
    let protected = dilate_elliptical(&protected, width, height, guard_size / 2);
    let mut alpha = skin_alpha(labels);
    alpha = gaussian_blur(&alpha, labels.width, labels.height, feather_sigma)?;
    for (value, is_protected) in alpha.iter_mut().zip(protected) {
        if is_protected {
            *value = 0.0;
        }
    }
    Ok(alpha
        .into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8)
        .collect())
}

fn skin_alpha(labels: &LabelMap) -> Vec<f32> {
    labels
        .labels
        .iter()
        .map(|class| {
            if BISENET_SKIN_CLASSES.contains(class) {
                1.0
            } else if BISENET_EAR_CLASSES.contains(class) {
                0.28
            } else {
                0.0
            }
        })
        .collect()
}

fn convex_hull(mut points: Vec<(i32, i32)>) -> Vec<(i32, i32)> {
    points.sort_unstable();
    points.dedup();
    if points.len() <= 2 {
        return points;
    }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| {
        (a.0 as i64 - o.0 as i64) * (b.1 as i64 - o.1 as i64)
            - (a.1 as i64 - o.1 as i64) * (b.0 as i64 - o.0 as i64)
    };
    let mut lower = Vec::new();
    for &point in &points {
        while lower.len() >= 2
            && cross(lower[lower.len() - 2], lower[lower.len() - 1], point) <= 0
        {
            lower.pop();
        }
        lower.push(point);
    }
    let mut upper = Vec::new();
    for &point in points.iter().rev() {
        while upper.len() >= 2
            && cross(upper[upper.len() - 2], upper[upper.len() - 1], point) <= 0
        {
            upper.pop();
        }
        upper.push(point);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn fill_convex_polygon(mask: &mut [bool], width: usize, height: usize, polygon: &[(i32, i32)]) {
    if polygon.len() < 3 || width == 0 || height == 0 {
        return;
    }
    let min_x = polygon.iter().map(|p| p.0).min().unwrap_or(0).clamp(0, width as i32 - 1);
    let max_x = polygon.iter().map(|p| p.0).max().unwrap_or(-1).clamp(0, width as i32 - 1);
    let min_y = polygon.iter().map(|p| p.1).min().unwrap_or(0).clamp(0, height as i32 - 1);
    let max_y = polygon.iter().map(|p| p.1).max().unwrap_or(-1).clamp(0, height as i32 - 1);
    if min_x > max_x || min_y > max_y {
        return;
    }
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let mut inside = false;
            let mut previous = polygon.len() - 1;
            for current in 0..polygon.len() {
                let (xi, yi) = (polygon[current].0 as f64, polygon[current].1 as f64);
                let (xj, yj) = (polygon[previous].0 as f64, polygon[previous].1 as f64);
                if (yi > py) != (yj > py) {
                    let crossing = (xj - xi) * (py - yi) / (yj - yi) + xi;
                    if px < crossing {
                        inside = !inside;
                    }
                }
                previous = current;
            }
            if inside {
                mask[y as usize * width + x as usize] = true;
            }
        }
    }
}

fn dilate_elliptical(src: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut out = vec![false; src.len()];
    let r = radius as isize;
    let r2 = (radius * radius) as f64;
    for y in 0..height {
        for x in 0..width {
            if !src[y * width + x] {
                continue;
            }
            for dy in -r..=r {
                for dx in -r..=r {
                    if (dx * dx + dy * dy) as f64 > r2 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < width as isize && ny < height as isize {
                        out[ny as usize * width + nx as usize] = true;
                    }
                }
            }
        }
    }
    out
}

fn reflect101(index: i32, length: i32) -> usize {
    if length <= 1 {
        return 0;
    }
    let mut i = index;
    while i < 0 || i >= length {
        if i < 0 {
            i = -i;
        } else {
            i = 2 * length - i - 2;
        }
    }
    i as usize
}

fn gaussian_blur(src: &[f32], width: u32, height: u32, sigma: f32) -> Result<Vec<f32>, MaskError> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Ok(src.to_vec());
    }
    let kernel_size = (sigma * 8.0 + 1.0).round_ties_even() as i32 | 1;
    let radius = (kernel_size - 1) / 2;
    if radius <= 0 {
        return Ok(src.to_vec());
    }
    let mut kernel: Vec<f32> = (-radius..=radius)
        .map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp())
        .collect();
    let sum: f32 = kernel.iter().sum();
    for k in &mut kernel {
        *k /= sum;
    }
    let (w, h) = (width as usize, height as usize);
    let mut horizontal = vec![0.0f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let mut v = 0.0;
            for (k, weight) in kernel.iter().enumerate() {
                let sx = reflect101(x as i32 + k as i32 - radius, width as i32);
                v += src[y * w + sx] * weight;
            }
            horizontal[y * w + x] = v;
        }
    }
    let mut out = vec![0.0f32; src.len()];
    for y in 0..h {
        for x in 0..w {
            let mut v = 0.0;
            for (k, weight) in kernel.iter().enumerate() {
                let sy = reflect101(y as i32 + k as i32 - radius, height as i32);
                v += horizontal[sy * w + x] * weight;
            }
            out[y * w + x] = v;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FaceLandmarks, NormalizedPoint};

    #[test]
    fn semantic_skin_classes_are_used_without_protective_exclusions() {
        let labels = LabelMap::new(5, 1, vec![1, 7, 10, 2, 14]).unwrap();
        assert_eq!(build_skin_mask(&labels, 0.0).unwrap(), vec![255, 71, 255, 0, 255]);
    }

    #[test]
    fn feature_landmark_hulls_and_guard_are_excluded_after_feathering() {
        let labels = LabelMap::new(100, 100, vec![1; 10_000]).unwrap();
        let mut points = vec![NormalizedPoint { x: 0.5, y: 0.5, z: None }; 478];
        for (index, (x, y)) in [ (33, (0.40, 0.40)), (160, (0.60, 0.40)),
            (158, (0.60, 0.60)), (133, (0.40, 0.60)) ] {
            points[index] = NormalizedPoint { x, y, z: None };
        }
        let landmarks = FaceLandmarks { points, bounds_override: None };
        let mask = build_skin_mask_with_protection(&labels, &landmarks, 100, 100, 0, 0, 2.2).unwrap();
        assert_eq!(mask[50 * 100 + 50], 0);
        assert!(mask[20 * 100 + 20] > 0);
    }

    #[test]
    fn semantic_eye_brow_lip_classes_are_excluded_without_landmark_polygons() {
        let mut classes = vec![1; 81];
        classes[4 * 9 + 4] = 2;
        classes[4 * 9 + 7] = 13;
        let labels = LabelMap::new(9, 9, classes).unwrap();
        let landmarks = FaceLandmarks { points: Vec::new(), bounds_override: None };
        let mask = build_skin_mask_with_protection(&labels, &landmarks, 9, 9, 0, 0, 0.0).unwrap();
        assert_eq!(mask[4 * 9 + 4], 0);
        assert_eq!(mask[4 * 9 + 7], 0);
        assert_eq!(mask[1 * 9 + 1], 255);
    }

    #[test]
    fn feathering_softens_semantic_boundaries() {
        let labels = LabelMap::new(5, 1, vec![0, 0, 1, 1, 1]).unwrap();
        let mask = build_skin_mask(&labels, 0.8).unwrap();
        assert!(mask[1] > 0 && mask[1] < 255);
        assert!(mask[2] > mask[1]);
    }

    #[test]
    fn gaussian_blur_matches_opencv_sigma_2_2_kernel_and_reflect101() {
        let source = [0.0f32, 0.1, 0.4, 0.2, 0.8, 0.3, 0.9, 0.5, 1.0];
        let expected = [
            0.48028952f32, 0.480_512_9, 0.48073903, 0.48102593, 0.48124883,
            0.48147455, 0.481_764_3, 0.48198664, 0.482_211_8,
        ];
        let actual = gaussian_blur(&source, 3, 3, 2.2).unwrap();
        let max_difference = actual
            .iter()
            .zip(expected)
            .map(|(&a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_difference <= 1e-6,
            "GaussianBlur differs from OpenCV by {max_difference}"
        );
    }
}
