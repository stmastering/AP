//! Linear-light color-space transforms for the scene-referred image pipeline.

use crate::{ImagingError, LinearPixelBuffer};
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ColorTransformError {
    #[error("Bradford adaptation received a non-finite value")]
    NonFinite,
    #[error("Bradford adaptation received a singular white point")]
    SingularWhitePoint,
}

/// Convert linear-light sRGB (D65) to linear-light Rec.2020 (D65).
/// Values outside [0, 1] are retained; alpha is copied without modification.
pub fn linear_srgb_to_rec2020(source: &LinearPixelBuffer) -> Result<LinearPixelBuffer, ImagingError> {
    transform_rgb(source, [
        [0.6274039, 0.3292830, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ])
}

/// Convert linear-light Rec.2020 (D65) to linear-light sRGB (D65).
/// This is a working-space conversion, not a gamut-mapping or display transform.
pub fn linear_rec2020_to_srgb(source: &LinearPixelBuffer) -> Result<LinearPixelBuffer, ImagingError> {
    transform_rgb(source, [
        [1.6604910, -0.5876411, -0.0728499],
        [-0.1245505, 1.1328999, -0.0083494],
        [-0.0181508, -0.1005789, 1.1187297],
    ])
}

fn transform_rgb(
    source: &LinearPixelBuffer,
    matrix: [[f32; 3]; 3],
) -> Result<LinearPixelBuffer, ImagingError> {
    if !(3..=4).contains(&source.channels) {
        return Err(ImagingError::UnsupportedPixelLayout);
    }
    let channels = source.channels as usize;
    let mut data = Vec::with_capacity(source.data.len());
    for pixel in source.data.chunks_exact(channels) {
        let rgb = [pixel[0], pixel[1], pixel[2]];
        for row in matrix {
            data.push(row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]);
        }
        if channels == 4 {
            data.push(pixel[3]);
        }
    }
    LinearPixelBuffer::new(source.width, source.height, source.channels, data)
}

/// Adapt XYZ tristimulus values between two white points using the Bradford model.
/// White points and XYZ values use the same normalized XYZ scale.
pub fn adapt_xyz_bradford(
    xyz: [f32; 3],
    source_white: [f32; 3],
    target_white: [f32; 3],
) -> Result<[f32; 3], ColorTransformError> {
    if xyz.into_iter().chain(source_white).chain(target_white).any(|v| !v.is_finite()) {
        return Err(ColorTransformError::NonFinite);
    }

    const B: [[f32; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const B_INV: [[f32; 3]; 3] = [
        [0.9869929, -0.1470543, 0.1599627],
        [0.4323053, 0.5183603, 0.0492912],
        [-0.0085287, 0.0400428, 0.9684867],
    ];
    let src = mul3(B, source_white);
    let dst = mul3(B, target_white);
    if src.iter().any(|v| v.abs() < 1.0e-7) {
        return Err(ColorTransformError::SingularWhitePoint);
    }
    let cone = mul3(B, xyz);
    let scaled = [
        cone[0] * dst[0] / src[0],
        cone[1] * dst[1] / src[1],
        cone[2] * dst[2] / src[2],
    ];
    Ok(mul3(B_INV, scaled))
}

fn mul3(matrix: [[f32; 3]; 3], value: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * value[0] + matrix[0][1] * value[1] + matrix[0][2] * value[2],
        matrix[1][0] * value[0] + matrix[1][1] * value[1] + matrix[1][2] * value[2],
        matrix[2][0] * value[0] + matrix[2][1] * value[1] + matrix[2][2] * value[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_rec2020_round_trip_preserves_hdr_and_negative_values() {
        // A deliberately out-of-gamut linear sRGB sample must retain its
        // negative component through the working-space round trip.
        let source = LinearPixelBuffer::new(2, 1, 3, vec![1.8, 0.2, -0.5, 0.1, 0.5, 1.2]).unwrap();
        let rec2020 = linear_srgb_to_rec2020(&source).unwrap();
        assert!(rec2020.data.iter().any(|v| *v > 1.0));
        assert!(rec2020.data.iter().any(|v| *v < 0.0));
        let round_trip = linear_rec2020_to_srgb(&rec2020).unwrap();
        for (actual, expected) in round_trip.data.iter().zip(source.data.iter()) {
            assert!((actual - expected).abs() < 2.0e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn rgb_transform_preserves_alpha() {
        let source = LinearPixelBuffer::new(1, 1, 4, vec![0.4, 0.2, 0.1, 0.37]).unwrap();
        let transformed = linear_srgb_to_rec2020(&source).unwrap();
        assert_eq!(transformed.data[3], 0.37);
    }

    #[test]
    fn bradford_adaptation_maps_source_white_to_target_white() {
        let source = [0.95047, 1.0, 1.08883]; // D65
        let target = [0.96422, 1.0, 0.82521]; // D50
        let adapted = adapt_xyz_bradford(source, source, target).unwrap();
        for (actual, expected) in adapted.into_iter().zip(target) {
            assert!((actual - expected).abs() < 2.0e-4);
        }
    }

    #[test]
    fn bradford_rejects_non_finite_values() {
        assert_eq!(
            adapt_xyz_bradford([f32::NAN, 1.0, 1.0], [0.95, 1.0, 1.09], [0.96, 1.0, 0.82]),
            Err(ColorTransformError::NonFinite)
        );
    }
}
