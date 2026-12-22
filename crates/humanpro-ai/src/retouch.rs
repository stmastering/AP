use super::{AiError,FaceBox};
use thiserror::Error;
pub const SMOOTH_INPUT_SIZE:u32=512;
pub const BLEMISH_INPUT_SIZE:u32=768;
#[derive(Debug,Error)]
pub enum RetouchError{
 #[error("input image must be packed 8-bit BGR with three channels")] InvalidImage,
 #[error("face mask dimensions do not match image")] InvalidMask,
 #[error("retouch strength must be finite")] InvalidStrength,
 #[error("retouch model output contains NaN or infinity")] NonFiniteOutput,
 #[error("retouch inference failed: {0}")] Inference(String),
}
/// Tensor contract of the bundled ABPN models. Validate shape and dtype in each runtime adapter.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct AbpnModelContract{
 pub smooth_input:[usize;4],pub smooth_output:[usize;4],
 pub blemish_input:[usize;4],pub blemish_output:[usize;4],
}
impl Default for AbpnModelContract{
 fn default()->Self{Self{smooth_input:[1,512,512,3],smooth_output:[1,512,512,3],
 blemish_input:[1,768,768,3],blemish_output:[1,768,768,1]}}
}
pub struct RetouchRequest<'a> {
    pub bgr: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub face_mask: &'a [u8],
    pub face_boxes: &'a [FaceBox],
    pub strength: f32,
}

pub trait RetouchEngine: Send + Sync {
    /// Packed BGR8 image, soft 8-bit alpha mask and source-pixel face boxes.
    fn retouch(&self, request: RetouchRequest<'_>) -> Result<Vec<u8>, AiError>;
}
impl From<RetouchError> for AiError{fn from(v:RetouchError)->Self{AiError::Inference(v.to_string())}}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn abpn_tensor_shapes_match_legacy_models(){
  let c=AbpnModelContract::default();assert_eq!(c.smooth_input,[1,512,512,3]);
  assert_eq!(c.smooth_output,[1,512,512,3]);assert_eq!(c.blemish_input,[1,768,768,3]);
  assert_eq!(c.blemish_output,[1,768,768,1]);
 }
}
