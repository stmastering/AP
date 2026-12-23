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
        [0.6274039, 0.329_283, 0.0433131],
        [0.0690973, 0.9195404, 0.0113623],
        [0.0163914, 0.0880133, 0.8955953],
    ])
}

/// Convert linear-light Rec.2020 (D65) to linear-light sRGB (D65).
/// This is a working-space conversion, not a gamut-mapping or display transform.
pub fn linear_rec2020_to_srgb(source: &LinearPixelBuffer) -> Result<LinearPixelBuffer, ImagingError> {
    transform_rgb(source, [
        [1.660_491, -0.5876411, -0.0728499],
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

/// Convert a linear-light Rec.2020 RGB triplet to OKLab (D65).
/// The transform is sign-preserving for out-of-gamut and HDR intermediates.
#[allow(clippy::excessive_precision)]
pub fn linear_rec2020_rgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let srgb = mul3([
        [1.660_491, -0.587_641_1, -0.072_849_9],
        [-0.124_550_5, 1.132_899_9, -0.008_349_4],
        [-0.018_150_8, -0.100_578_9, 1.118_729_7],
    ], rgb);
    let l = 0.412_221_470_8 * srgb[0] + 0.536_332_536_3 * srgb[1] + 0.051_445_992_9 * srgb[2];
    let m = 0.211_903_498_2 * srgb[0] + 0.680_699_545_1 * srgb[1] + 0.107_396_956_6 * srgb[2];
    let s = 0.088_302_461_9 * srgb[0] + 0.281_718_837_6 * srgb[1] + 0.629_978_700_5 * srgb[2];
    let l = l.cbrt();
    let m = m.cbrt();
    let s = s.cbrt();
    [
        0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s,
        1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s,
        0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s,
    ]
}

/// Convert an OKLab (D65) triplet to linear-light Rec.2020 RGB.
/// No gamut clipping or tone mapping is performed.
/// The canonical published coefficients are retained verbatim; f32 stores their nearest values.
#[allow(clippy::excessive_precision)]
pub fn oklab_to_linear_rec2020_rgb(lab: [f32; 3]) -> [f32; 3] {
    let l = (lab[0] + 0.396_337_777_4 * lab[1] + 0.215_803_757_3 * lab[2]).powi(3);
    let m = (lab[0] - 0.105_561_345_8 * lab[1] - 0.063_854_172_8 * lab[2]).powi(3);
    let s = (lab[0] - 0.089_484_177_5 * lab[1] - 1.291_485_548_0 * lab[2]).powi(3);
    let srgb = [
        4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s,
        -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s,
        -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s,
    ];
    mul3([
        [0.627_403_9, 0.329_283, 0.043_313_1],
        [0.069_097_3, 0.919_540_4, 0.011_362_3],
        [0.016_391_4, 0.088_013_3, 0.895_595_3],
    ], srgb)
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


#[cfg(test)]
mod oklab_tests {
    use super::{linear_rec2020_rgb_to_oklab, oklab_to_linear_rec2020_rgb};

    #[test]
    fn oklab_round_trip_preserves_hdr_and_out_of_gamut_values() {
        for source in [
            [0.18, 0.18, 0.18],
            [1.8, 0.2, 0.05],
            [0.1, 0.5, 1.2],
            [-0.2, 0.4, 0.7],
        ] {
            let lab = linear_rec2020_rgb_to_oklab(source);
            let actual = oklab_to_linear_rec2020_rgb(lab);
            for (actual, expected) in actual.into_iter().zip(source) {
                assert!((actual - expected).abs() < 3.0e-5, "{actual} != {expected}");
            }
        }
    }

    #[test]
    fn neutral_rec2020_values_have_near_zero_oklab_chroma() {
        let lab = linear_rec2020_rgb_to_oklab([0.25, 0.25, 0.25]);
        assert!(lab[1].abs() < 2.0e-4);
        assert!(lab[2].abs() < 2.0e-4);
    }
}
