//! Shape-preserving tone-curve interpolation and RGB application.
use crate::recipe::ToneCurves;

/// Build a 256-entry LUT using a monotone cubic Hermite interpolant.
/// Points are clamped, sorted and kept at least 1% apart to avoid unstable tangents.
pub fn curve_lut(points: &[[f32; 2]]) -> [u8; 256] {
    let mut pts: Vec<[f32; 2]> = points.iter()
        .map(|p| [p[0].clamp(0.0, 1.0), p[1].clamp(0.0, 1.0)])
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if pts.first().is_none_or(|p| p[0] > 0.0) { pts.insert(0, [0.0, 0.0]); }
    else { pts[0][0] = 0.0; }
    if pts.last().is_none_or(|p| p[0] < 1.0) { pts.push([1.0, 1.0]); }
    else { let last = pts.len() - 1; pts[last][0] = 1.0; }
    let mut compact: Vec<[f32; 2]> = Vec::with_capacity(pts.len());
    for point in pts {
        if compact.last().is_none_or(|last| point[0] - last[0] >= 0.01) {
            compact.push(point);
        }
    }
    if compact.len() < 2 { compact = vec![[0.0, 0.0], [1.0, 1.0]]; }
    let n = compact.len();
    let x: Vec<f32> = compact.iter().map(|p| p[0]).collect();
    let y: Vec<f32> = compact.iter().map(|p| p[1]).collect();
    let h: Vec<f32> = x.windows(2).map(|w| (w[1] - w[0]).max(1.0e-5)).collect();
    let d: Vec<f32> = y.windows(2).zip(&h).map(|(w, dx)| (w[1] - w[0]) / dx).collect();
    let mut m = vec![0.0_f32; n];
    if n == 2 { m[0] = d[0]; m[1] = d[0]; }
    else {
        for i in 1..n-1 {
            if d[i-1] * d[i] <= 0.0 { m[i] = 0.0; }
            else {
                let w1 = 2.0 * h[i] + h[i-1];
                let w2 = h[i] + 2.0 * h[i-1];
                m[i] = (w1 + w2) / (w1 / d[i-1] + w2 / d[i]);
            }
        }
        m[0] = ((2.0*h[0]+h[1])*d[0] - h[0]*d[1]) / (h[0]+h[1]);
        m[n-1] = ((2.0*h[n-2]+h[n-3])*d[n-2] - h[n-2]*d[n-3]) / (h[n-2]+h[n-3]);
        for (slope, delta) in [(0, d[0]), (n-1, d[n-2])] {
            if m[slope] * delta <= 0.0 { m[slope] = 0.0; }
            else if m[slope].abs() > 3.0 * delta.abs() { m[slope] = 3.0 * delta; }
        }
    }
    let mut lut = [0_u8; 256];
    let mut segment = 0;
    for (index, output) in lut.iter_mut().enumerate() {
        let value = index as f32 / 255.0;
        while segment + 1 < n - 1 && value > x[segment + 1] { segment += 1; }
        let t = ((value - x[segment]) / h[segment]).clamp(0.0, 1.0);
        let t2 = t*t;
        let t3 = t2*t;
        let result = (2.0*t3-3.0*t2+1.0)*y[segment]
            + (t3-2.0*t2+t)*h[segment]*m[segment]
            + (-2.0*t3+3.0*t2)*y[segment+1]
            + (t3-t2)*h[segment]*m[segment+1];
        *output = (result.clamp(0.0, 1.0)*255.0).round() as u8;
    }
    lut
}

/// Apply independent RGB channel curves followed by the master curve.
pub fn apply_rgb_curves(rgb: &mut [u8], curves: &ToneCurves) {
    if !rgb.len().is_multiple_of(3) { return; }
    let red = curve_lut(&curves.red);
    let green = curve_lut(&curves.green);
    let blue = curve_lut(&curves.blue);
    let master = curve_lut(&curves.master);
    let (pixels, remainder) = rgb.as_chunks_mut::<3>();
    if !remainder.is_empty() { return; }
    for pixel in pixels {
        pixel[0] = master[red[pixel[0] as usize] as usize];
        pixel[1] = master[green[pixel[1] as usize] as usize];
        pixel[2] = master[blue[pixel[2] as usize] as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_curve_is_identity() {
        let lut = curve_lut(&[[0.0, 0.0], [1.0, 1.0]]);
        for (index, value) in lut.iter().enumerate() { assert_eq!(*value as usize, index); }
    }
    #[test]
    fn curve_is_smooth_and_bounded() {
        let lut = curve_lut(&[[0.0, 0.0], [0.25, 0.18], [0.7, 0.82], [1.0, 1.0]]);
        assert!(lut.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(lut[0], 0);
        assert_eq!(lut[255], 255);
    }
    #[test]
    fn channel_curves_are_independent() {
        let mut pixels = vec![100, 100, 100];
        let curves = ToneCurves { red: vec![[0.0, 0.0], [1.0, 0.5]], ..ToneCurves::default() };
        apply_rgb_curves(&mut pixels, &curves);
        assert!(pixels[0] < 100);
        assert_eq!(&pixels[1..], &[100, 100]);
    }
}
