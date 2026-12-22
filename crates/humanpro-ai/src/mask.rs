use thiserror::Error;
pub const BISENET_SKIN_CLASSES:[u8;3]=[1,10,14];
pub const BISENET_EAR_CLASSES:[u8;2]=[7,8];
pub const BISENET_PROTECTED_CLASSES:[u8;9]=[2,3,4,5,6,9,11,12,13];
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
/// Skin/nose/neck classes are full strength, ears are 28%, and eye/brow/lip/mouth classes are protected.
/// Convex hull used by the legacy cv2.fillPoly protection contours.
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

/// Rasterize a landmark contour into a binary protection mask using even-odd filling.
pub fn rasterize_polygon(width:u32,height:u32,points:&[(i32,i32)])->Result<Vec<u8>,MaskError>{
 if width==0||height==0{return Err(MaskError::EmptyDimensions);}
 let n=(width as usize).checked_mul(height as usize).ok_or(MaskError::DimensionOverflow)?;
 let mut mask=vec![0u8;n];
 if points.len()<3{return Ok(mask);}
 let raw_min_x=points.iter().map(|p|p.0).min().unwrap();let raw_max_x=points.iter().map(|p|p.0).max().unwrap();
 let raw_min_y=points.iter().map(|p|p.1).min().unwrap();let raw_max_y=points.iter().map(|p|p.1).max().unwrap();
 if raw_max_x<0||raw_max_y<0||raw_min_x>=width as i32||raw_min_y>=height as i32{return Ok(mask);}
 let min_y=raw_min_y.clamp(0,height as i32-1);
 let max_y=raw_max_y.clamp(0,height as i32-1);
 // Scanline spans and explicit LINE_8 edges reproduce OpenCV fillPoly.
 // Avoid a redundant point-in-polygon pass that can only add extra pixels.
 // Fill inclusive scanline spans as OpenCV does. Use half-open edge
 // intervals to avoid counting shared vertices twice; horizontal edges are
 // covered by the explicit LINE_8 pass below.
 for y in min_y..=max_y {
  let mut intersections=Vec::<f64>::new();
  for edge in 0..points.len() {
   let (x0,y0)=points[edge];
   let (x1,y1)=points[(edge+1)%points.len()];
   if y0==y1 {continue;}
   let low=y0.min(y1);
   let high=y0.max(y1);
   if y>=low && y<high {
    let x=x0 as f64+(y as f64-y0 as f64)*(x1 as f64-x0 as f64)/(y1 as f64-y0 as f64);
    intersections.push(x);
   }
  }
  intersections.sort_by(f64::total_cmp);
  let (pairs, remainder) = intersections.as_chunks::<2>();
  debug_assert!(remainder.is_empty(), "closed polygon must have an even number of scanline crossings");
  for pair in pairs {
   // OpenCV's integer scanline spans truncate both sorted intersections
   // toward the lower pixel coordinate; contour edges are drawn separately.
   let left=pair[0].floor() as i64;
   let right=pair[1].floor() as i64;
   for x in left.max(0)..=right.min(width as i64-1) {
    mask[y as usize*width as usize+x as usize]=255;
   }
  }
 }
 // OpenCV fillPoly also draws every polygon edge with LINE_8. This retains
 // exact integer contour coverage at vertices and horizontal/steep edges.
 for edge in 0..points.len() {
  let a=points[edge];
  let b=points[(edge+1)%points.len()];
  draw_line_8(&mut mask,width,height,a,b);
 }
 Ok(mask)
}

/// Draw an inclusive 8-connected integer segment, matching OpenCV LINE_8
/// edge coverage for the integer landmark contours used by fillPoly.
fn draw_line_8(mask:&mut [u8],width:u32,height:u32,start:(i32,i32),end:(i32,i32)){
 let (mut x,mut y)=(start.0 as i64,start.1 as i64);
 let (x1,y1)=(end.0 as i64,end.1 as i64);
 let dx=(x1-x).abs();
 let dy=(y1-y).abs();
 let sx=if x<x1{1}else{-1};
 let sy=if y<y1{1}else{-1};
 let mut error=dx-dy;
 loop {
  if x>=0&&y>=0&&x<width as i64&&y<height as i64 {
   mask[y as usize*width as usize+x as usize]=255;
  }
  if x==x1&&y==y1 {break;}
  let twice=2*error;
  if twice > -dy {error-=dy;x+=sx;}
  if twice < dx {error+=dx;y+=sy;}
 }
}

pub fn build_skin_mask(labels:&LabelMap,extra_protected:Option<&[u8]>,guard_radius:u32,feather_sigma:f32)->Result<Vec<u8>,MaskError>{
 let n=labels.labels.len();
 if extra_protected.is_some_and(|m|m.len()!=n){return Err(MaskError::InvalidBufferLength);}
 let mut alpha=vec![0.0f32;n];let mut protected=vec![0u8;n];
 for(i,&class)in labels.labels.iter().enumerate(){
  alpha[i]=if BISENET_SKIN_CLASSES.contains(&class){1.0}else if BISENET_EAR_CLASSES.contains(&class){0.28}else{0.0};
  protected[i]=u8::from(BISENET_PROTECTED_CLASSES.contains(&class)||extra_protected.is_some_and(|m|m[i]>0));
 }
 if guard_radius>0{protected=dilate_binary(&protected,labels.width,labels.height,guard_radius)?;}
 let mut output=gaussian_blur(&alpha,labels.width,labels.height,feather_sigma)?;
 for(v,&guard)in output.iter_mut().zip(&protected){if guard>0{*v=0.0;}}
 Ok(output.into_iter().map(|v|(v.clamp(0.0,1.0)*255.0).round_ties_even() as u8).collect())
}
fn dilate_binary(src:&[u8],width:u32,height:u32,radius:u32)->Result<Vec<u8>,MaskError>{
 let mut dst=vec![0u8;src.len()];let r=radius as i32;
 for y in 0..height as i32{for x in 0..width as i32{
  let mut found=false;
  'neighbors:for dy in -r..=r{
   let ratio=(r*r-dy*dy).max(0)as f32/(r*r)as f32;
   let dx_max=(r as f32*ratio.sqrt()).round_ties_even() as i32;
   for dx in -dx_max..=dx_max{
    let nx=x+dx;let ny=y+dy;
    if nx>=0&&ny>=0&&nx<width as i32&&ny<height as i32&&src[ny as usize*width as usize+nx as usize]>0{
     found=true;break 'neighbors;
    }
   }
  }
  if found{dst[y as usize*width as usize+x as usize]=255;}
 }}
 Ok(dst)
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
