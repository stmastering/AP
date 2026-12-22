use thiserror::Error;
pub const BISENET_SKIN_CLASSES:[u8;3]=[1,10,14];
pub const BISENET_EAR_CLASSES:[u8;2]=[7,8];
#[derive(Debug,Error,PartialEq,Eq)]
pub enum MaskError{
 #[error("mask dimensions must be non-zero")] EmptyDimensions,
 #[error("label buffer length does not match dimensions")] InvalidBufferLength,
 #[error("mask dimensions overflow addressable memory")] DimensionOverflow,
}
#[derive(Debug,Clone,PartialEq,Eq)]
pub struct LabelMap{pub width:u32,pub height:u32,pub labels:Vec<u8>}
impl LabelMap{
 pub fn new(width:u32,height:u32,labels:Vec<u8>)->Result<Self,MaskError>{
  if width==0||height==0{return Err(MaskError::EmptyDimensions);}
  let n=(width as usize).checked_mul(height as usize).ok_or(MaskError::DimensionOverflow)?;
  if labels.len()!=n{return Err(MaskError::InvalidBufferLength);}
  Ok(Self{width,height,labels})
 }
}
/// Resize semantic class IDs with nearest-neighbor sampling; labels are never interpolated.
pub fn resize_label_map_nearest(src:&LabelMap,width:u32,height:u32)->Result<LabelMap,MaskError>{
 if width==0||height==0{return Err(MaskError::EmptyDimensions);}
 let count=(width as usize).checked_mul(height as usize).ok_or(MaskError::DimensionOverflow)?;
 let mut labels=vec![0u8;count];
 for y in 0..height as usize {
  let sy=(y*src.height as usize/height as usize).min(src.height as usize-1);
  for x in 0..width as usize {
   let sx=(x*src.width as usize/width as usize).min(src.width as usize-1);
   labels[y*width as usize+x]=src.labels[sy*src.width as usize+sx];
  }
 }
 LabelMap::new(width,height,labels)
}
/// Build a soft skin mask directly from parser skin classes; no separate feature-protection masks are applied.
pub fn build_skin_mask(labels:&LabelMap,feather_sigma:f32)->Result<Vec<u8>,MaskError>{
 let mut alpha=vec![0.0f32;labels.labels.len()];
 for(i,&class)in labels.labels.iter().enumerate(){
  alpha[i]=if BISENET_SKIN_CLASSES.contains(&class){1.0}else if BISENET_EAR_CLASSES.contains(&class){0.28}else{0.0};
 }
 let output=gaussian_blur(&alpha,labels.width,labels.height,feather_sigma)?;
 Ok(output.into_iter().map(|v|(v.clamp(0.0,1.0)*255.0).round_ties_even() as u8).collect())
}
fn reflect101(index:i32,length:i32)->usize{
 if length<=1{return 0;}
 let mut i=index;
 while i<0||i>=length{if i<0{i=-i;}else{i=2*length-i-2;}}
 i as usize
}
fn gaussian_blur(src:&[f32],width:u32,height:u32,sigma:f32)->Result<Vec<f32>,MaskError>{
 if !sigma.is_finite()||sigma<=0.0{return Ok(src.to_vec());}
 let kernel_size=(sigma*8.0+1.0).round_ties_even() as i32|1;
 let radius=(kernel_size-1)/2;
 if radius<=0{return Ok(src.to_vec());}
 let mut kernel:Vec<f32>=(-radius..=radius).map(|i|(-0.5*(i as f32/sigma).powi(2)).exp()).collect();
 let sum:f32=kernel.iter().sum();for k in &mut kernel{*k/=sum;}
 let(w,h)=(width as usize,height as usize);let mut horizontal=vec![0.0f32;src.len()];
 for y in 0..h{for x in 0..w{let mut v=0.0;for(k,weight)in kernel.iter().enumerate(){
  let sx=reflect101(x as i32+k as i32-radius,width as i32);v+=src[y*w+sx]*weight;
 }horizontal[y*w+x]=v;}}
 let mut out=vec![0.0f32;src.len()];
 for y in 0..h{for x in 0..w{let mut v=0.0;for(k,weight)in kernel.iter().enumerate(){
  let sy=reflect101(y as i32+k as i32-radius,height as i32);v+=horizontal[sy*w+x]*weight;
 }out[y*w+x]=v;}}
 Ok(out)
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn semantic_skin_classes_are_used_without_protective_exclusions(){
  let l=LabelMap::new(5,1,vec![1,7,10,2,14]).unwrap();
  assert_eq!(build_skin_mask(&l,0.0).unwrap(),vec![255,71,255,0,255]);
 }
 #[test]fn feathering_softens_semantic_boundaries(){
  let l=LabelMap::new(5,1,vec![0,0,1,1,1]).unwrap();
  let m=build_skin_mask(&l,0.8).unwrap();
  assert!(m[1]>0&&m[1]<255);
  assert!(m[2]>m[1]);
 }
 #[test]
 fn gaussian_blur_matches_opencv_sigma_2_2_kernel_and_reflect101(){
  let source=[0.0f32,0.1,0.4,0.2,0.8,0.3,0.9,0.5,1.0];
  let expected=[0.48028952f32,0.480_512_9,0.48073903,0.48102593,0.48124883,0.48147455,0.481_764_3,0.48198664,0.482_211_8];
  let actual=gaussian_blur(&source,3,3,2.2).unwrap();
  let max_difference=actual.iter().zip(expected).map(|(&a,b)|(a-b).abs()).fold(0.0f32,f32::max);
  assert!(max_difference<=1e-6,"GaussianBlur differs from OpenCV by {max_difference}");
 }
}
