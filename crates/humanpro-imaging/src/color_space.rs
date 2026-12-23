//! Working-space chromaticity and Bradford primitives ported from RapidRAW.
use glam::{DMat3, DVec2, DVec3};

pub const BRADFORD: DMat3 = DMat3::from_cols_array(&[
    0.8951, -0.7502, 0.0389,
    0.2664, 1.7135, -0.0685,
    -0.1614, 0.0367, 1.0296,
]);

pub const WHITE_D65: DVec2 = DVec2::new(0.3127, 0.3290);

pub const REC2020: RgbSpace = RgbSpace {
    primaries: [
        DVec2::new(0.708, 0.292),
        DVec2::new(0.170, 0.797),
        DVec2::new(0.131, 0.046),
    ],
    white: WHITE_D65,
};

pub const WORKING: RgbSpace = REC2020;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RgbSpace {
    pub primaries: [DVec2; 3],
    pub white: DVec2,
}

pub fn chromaticity_to_xyz(xy: DVec2) -> DVec3 {
    DVec3::new(xy.x / xy.y, 1.0, (1.0 - xy.x - xy.y) / xy.y)
}

impl RgbSpace {
    pub fn to_xyz(self) -> DMat3 {
        let [r, g, b] = self.primaries.map(chromaticity_to_xyz);
        let primaries = DMat3::from_cols(r, g, b);
        let scale = primaries.inverse() * chromaticity_to_xyz(self.white);
        primaries * DMat3::from_diagonal(scale)
    }

    pub fn to(self, target: RgbSpace) -> DMat3 {
        let adaptation = BRADFORD.inverse()
            * DMat3::from_diagonal(
                (BRADFORD * chromaticity_to_xyz(target.white))
                    / (BRADFORD * chromaticity_to_xyz(self.white)),
            )
            * BRADFORD;
        target.to_xyz().inverse() * adaptation * self.to_xyz()
    }
}
