use thiserror::Error;
pub const BISENET_SKIN_CLASSES:[u8;3]=[1,10,14];
pub const BISENET_EAR_CLASSES:[u8;2]=[7,8];
#[derive(Debug,Error,PartialEq,Eq)]
pub enum MaskError{
 #[error("mask dimensions must be non-zero")] EmptyDimensions,
 #[error("label or protection buffer length does not match dimensions")] InvalidBufferLength,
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
/// Build a soft skin mask directly from semantic skin and ear classes, without feature-exclusion masks.
pub fn convex_hull(points:&[(i32,i32)])->Vec<(i32,i32)>{
 let mut points=points.to_vec();points.sort_unstable();points.dedup();
 if points.len()<=2{return points;}
 fn cross(o:(i32,i32),a:(i32,i32),b:(i32,i32))->i64{
  (a.0-o.0)as i64*(b.1-o.1)as i64-(a.1-o.1)as i64*(b.0-o.0)as i64
 }
 let mut lower:Vec<(i32,i32)>=Vec::new();
 for &p in &points{while lower.len()>=2&&cross(lower[lower.len()-2],lower[lower.len()-1],p)<=0{lower.pop();}lower.push(p);}
 let mut upper:Vec<(i32,i32)>=Vec::new();
 for &p in points.iter().rev(){while upper.len()>=2&&cross(upper[upper.len()-2],upper[upper.len()-1],p)<=0{upper.pop();}upper.push(p);}
 lower.pop();upper.pop();lower.extend(upper);lower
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

fn reflect101(index:i32,length:i32)->usize{
 if length<=1{return 0;}
 let mut i=index;
 while i<0||i>=length{
  if i<0{i=-i;}else{i=2*length-i-2;}
 }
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
 
 #[test]
 fn polygon_edges_match_opencv_fill_poly_line_coverage(){
  // Golden masks generated with cv2.fillPoly(..., LINE_8).
  let triangle=[(1,1),(5,2),(3,5)];
  let actual=rasterize_polygon(7,7,&triangle).unwrap();
  let expected=[
   0,0,0,0,0,0,0,
   0,255,255,255,0,0,0,
   0,255,255,255,255,255,0,
   0,0,255,255,255,0,0,
   0,0,255,255,255,0,0,
   0,0,0,255,0,0,0,
   0,0,0,0,0,0,0,
  ];
  assert_eq!(actual,expected);
 }
 #[test]
 fn polygon_rasterization_matches_opencv_golden_shapes(){
  type PolygonFixture<'a> = (&'a [(i32, i32)], &'a [u8]);
  let fixtures: &[PolygonFixture<'_>] = &[
   (&[(1,1),(4,1),(4,4),(1,4)],&[
    0,0,0,0,0,0,0, 0,255,255,255,255,0,0,
    0,255,255,255,255,0,0, 0,255,255,255,255,0,0,
    0,255,255,255,255,0,0, 0,0,0,0,0,0,0, 0,0,0,0,0,0,0]),
   (&[(0,2),(2,0),(4,2),(2,4)],&[
    0,0,255,0,0,0,0, 0,255,255,255,0,0,0,
    255,255,255,255,255,0,0, 0,255,255,255,0,0,0,
    0,0,255,0,0,0,0, 0,0,0,0,0,0,0, 0,0,0,0,0,0,0]),
   (&[(1,1),(5,1),(3,3),(5,5),(1,5)],&[
    0,0,0,0,0,0,0, 0,255,255,255,255,255,0,
    0,255,255,255,255,0,0, 0,255,255,255,0,0,0,
    0,255,255,255,255,0,0, 0,255,255,255,255,255,0, 0,0,0,0,0,0,0]),
  ];
  for (points,expected) in fixtures{
   assert_eq!(rasterize_polygon(7,7,points).unwrap(),*expected);
  }
 }
 #[test]fn ellipse_dilation_matches_morph_ellipse_support(){
  let mut source=vec![0u8;25];source[12]=255;
  let dilated=dilate_binary(&source,5,5,2).unwrap();
  let expected=[
   0,0,255,0,0,
   255,255,255,255,255,
   255,255,255,255,255,
   255,255,255,255,255,
   0,0,255,0,0,
  ];
  assert_eq!(dilated,expected);
 }
 #[test]fn convex_hull_removes_concave_points(){
  let hull=convex_hull(&[(0,0),(2,0),(1,1),(2,2),(0,2)]);
  assert_eq!(hull.len(),4);
 }
 #[test]
 fn gaussian_blur_matches_opencv_sigma_2_2_kernel_and_reflect101(){
  let source=[0.0f32,0.1,0.4,0.2,0.8,0.3,0.9,0.5,1.0];
  let expected=[0.48028952f32,0.480_512_9,0.48073903,0.48102593,0.48124883,0.48147455,0.481_764_3,0.48198664,0.482_211_8];
  let actual=gaussian_blur(&source,3,3,2.2).unwrap();
  let max_difference=actual.iter().zip(expected).map(|(&a,b)|(a-b).abs()).fold(0.0f32,f32::max);
  assert!(max_difference<=1e-6,"GaussianBlur differs from OpenCV by {max_difference}");
 }
 #[test]fn maps_bisenet_classes_and_protects_features(){
  let l=LabelMap::new(5,1,vec![1,7,10,2,14]).unwrap();
  assert_eq!(build_skin_mask(&l,None,0,0.0).unwrap(),vec![255,71,255,0,255]);
 }
 #[test]fn protected_guard_is_applied_after_feather(){
  let l=LabelMap::new(5,1,vec![1,1,2,1,1]).unwrap();let m=build_skin_mask(&l,None,1,1.0).unwrap();
  assert_eq!(m[2],0);assert_eq!(m[1],0);assert_eq!(m[3],0);
 }
 #[test]fn rejects_wrong_extra_mask_size(){
  let l=LabelMap::new(2,2,vec![1;4]).unwrap();
  assert_eq!(build_skin_mask(&l,Some(&[0]),0,0.0),Err(MaskError::InvalidBufferLength));
 }
}
