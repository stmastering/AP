//! Iridas/Resolve .cube 3D LUT parsing and trilinear application.
use crate::PixelBuffer;
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum LutError {
    #[error("invalid .cube directive or numeric value on line {line}")]
    InvalidLine { line: usize },
    #[error("1D LUT files are not supported; expected LUT_3D_SIZE")]
    OneDimensionalLut,
    #[error("3D LUT size must be between 2 and 64")]
    InvalidSize,
    #[error("3D LUT contains {actual} entries, expected {expected}")]
    EntryCount { actual: usize, expected: usize },
    #[error("LUT domain maximum must be greater than minimum on every channel")]
    InvalidDomain,
    #[error("LUT application requires an RGB or RGBA pixel buffer")]
    UnsupportedPixels,
    #[error("LUT strength must be finite")]
    InvalidStrength,
}

/// A 3D RGB lookup table. Entries use .cube ordering: red varies fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut3D {
    size: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    entries: Vec<[f32; 3]>,
}

impl Lut3D {
    pub fn parse_cube(source: &str) -> Result<Self, LutError> {
        let mut size = None;
        let mut domain_min = [0.0; 3];
        let mut domain_max = [1.0; 3];
        let mut entries = Vec::new();

        for (index, raw_line) in source.lines().enumerate() {
            let line_no = index + 1;
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with("TITLE") { continue; }
            let mut parts = line.split_whitespace();
            let first = parts.next().unwrap_or("");
            match first {
                "LUT_1D_SIZE" => return Err(LutError::OneDimensionalLut),
                "LUT_3D_SIZE" => {
                    let parsed = parts.next().and_then(|v| v.parse::<usize>().ok())
                        .ok_or(LutError::InvalidLine { line: line_no })?;
                    if !(2..=64).contains(&parsed) { return Err(LutError::InvalidSize); }
                    size = Some(parsed);
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" => {
                    let values: Vec<f32> = parts.map(|v| v.parse::<f32>()
                        .map_err(|_| LutError::InvalidLine { line: line_no })).collect::<Result<_, _>>()?;
                    if values.len() != 3 || values.iter().any(|v| !v.is_finite()) {
                        return Err(LutError::InvalidLine { line: line_no });
                    }
                    let target = if first == "DOMAIN_MIN" { &mut domain_min } else { &mut domain_max };
                    target.copy_from_slice(&values);
                }
                _ => {
                    let mut values = vec![first];
                    values.extend(parts);
                    if values.len() != 3 { return Err(LutError::InvalidLine { line: line_no }); }
                    let mut rgb = [0.0; 3];
                    for channel in 0..3 {
                        rgb[channel] = values[channel].parse::<f32>()
                            .map_err(|_| LutError::InvalidLine { line: line_no })?;
                        if !rgb[channel].is_finite() { return Err(LutError::InvalidLine { line: line_no }); }
                    }
                    entries.push(rgb);
                }
            }
        }

        let size = size.ok_or(LutError::InvalidSize)?;
        let expected = size * size * size;
        if entries.len() != expected {
            return Err(LutError::EntryCount { actual: entries.len(), expected });
        }
        if (0..3).any(|c| domain_max[c] <= domain_min[c]) {
            return Err(LutError::InvalidDomain);
        }
        Ok(Self { size, domain_min, domain_max, entries })
    }

    fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut lo = [0usize; 3];
        let mut hi = [0usize; 3];
        let mut t = [0.0f32; 3];
        for c in 0..3 {
            let normalized = ((rgb[c] - self.domain_min[c]) / (self.domain_max[c] - self.domain_min[c]))
                .clamp(0.0, 1.0) * (self.size - 1) as f32;
            lo[c] = normalized.floor() as usize;
            hi[c] = (lo[c] + 1).min(self.size - 1);
            t[c] = normalized - lo[c] as f32;
        }
        let at = |r: usize, g: usize, b: usize| self.entries[(b * self.size + g) * self.size + r];
        let mut result = [0.0; 3];
        for (channel, value) in result.iter_mut().enumerate() {
            let c000 = at(lo[0], lo[1], lo[2])[channel];
            let c100 = at(hi[0], lo[1], lo[2])[channel];
            let c010 = at(lo[0], hi[1], lo[2])[channel];
            let c110 = at(hi[0], hi[1], lo[2])[channel];
            let c001 = at(lo[0], lo[1], hi[2])[channel];
            let c101 = at(hi[0], lo[1], hi[2])[channel];
            let c011 = at(lo[0], hi[1], hi[2])[channel];
            let c111 = at(hi[0], hi[1], hi[2])[channel];
            let x00 = c000 + (c100 - c000) * t[0];
            let x10 = c010 + (c110 - c010) * t[0];
            let x01 = c001 + (c101 - c001) * t[0];
            let x11 = c011 + (c111 - c011) * t[0];
            let y0 = x00 + (x10 - x00) * t[1];
            let y1 = x01 + (x11 - x01) * t[1];
            *value = y0 + (y1 - y0) * t[2];
        }
        result
    }

    /// Applies the LUT in-place with a clamped blend strength. Alpha is preserved.
    pub fn apply(&self, pixels: &mut PixelBuffer, strength: f32) -> Result<(), LutError> {
        if !strength.is_finite() { return Err(LutError::InvalidStrength); }
        if pixels.channels != 3 && pixels.channels != 4 { return Err(LutError::UnsupportedPixels); }
        let strength = strength.clamp(0.0, 1.0);
        let channels = pixels.channels as usize;
        for pixel in pixels.data.chunks_exact_mut(channels) {
            let input = [pixel[0] as f32 / 255.0, pixel[1] as f32 / 255.0, pixel[2] as f32 / 255.0];
            let output = self.sample(input);
            for c in 0..3 {
                let blended = input[c] + (output[c] - input[c]) * strength;
                pixel[c] = (blended.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_cube() -> String {
        let mut text = String::from("TITLE \"Identity\"\nLUT_3D_SIZE 2\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    text.push_str(&format!("{} {} {}\n", r, g, b));
                }
            }
        }
        text
    }

    #[test]
    fn identity_lut_preserves_pixels_and_alpha() {
        let lut = Lut3D::parse_cube(&identity_cube()).unwrap();
        let mut pixels = PixelBuffer::new(2, 1, 4, vec![32, 96, 180, 77, 255, 0, 128, 12]).unwrap();
        lut.apply(&mut pixels, 1.0).unwrap();
        assert_eq!(pixels.data, vec![32, 96, 180, 77, 255, 0, 128, 12]);
    }

    #[test]
    fn zero_strength_is_noop() {
        let lut = Lut3D::parse_cube(&identity_cube()).unwrap();
        let mut pixels = PixelBuffer::new(1, 1, 3, vec![25, 100, 220]).unwrap();
        lut.apply(&mut pixels, 0.0).unwrap();
        assert_eq!(pixels.data, vec![25, 100, 220]);
    }

    #[test]
    fn rejects_wrong_entry_count() {
        assert!(matches!(Lut3D::parse_cube("LUT_3D_SIZE 2\n0 0 0\n"),
            Err(LutError::EntryCount { .. })));
    }
}
