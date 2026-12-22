use super::AiError;
pub const MAX_FACE_COUNT: usize = 50;
pub const FACE_DEDUP_IOU: f32 = 0.35;
pub const FACE_TILE_SIZE: u32 = 768;
pub const FACE_TILE_OVERLAP: f32 = 0.25;
pub const SMALL_FACE_UPSCALE: f32 = 2.0;
pub const MAX_DETECTION_FRAME_DIMENSION: u32 = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionPass { FullFrame, SmallFaceRecovery, Tile { x:u32, y:u32, width:u32, height:u32 } }

pub fn tile_starts(length:u32,tile:u32,overlap:f32)->Vec<u32>{
 if length==0||tile==0{return Vec::new();} if length<=tile{return vec![0];}
 let step=((tile as f32*(1.0-overlap.clamp(0.0,0.95))).round_ties_even() as u32).max(1);
 let mut starts=Vec::new();let mut pos=0u32;
 while pos.saturating_add(tile)<length{starts.push(pos);pos=pos.saturating_add(step);}
 let last=length-tile;if starts.last().copied()!=Some(last){starts.push(last);}starts
}

pub fn detection_plan(width:u32,height:u32)->Vec<DetectionPass>{
 if width==0||height==0{return Vec::new();}
 let mut plan=vec![DetectionPass::FullFrame];
 if width<=FACE_TILE_SIZE&&height<=FACE_TILE_SIZE{plan.push(DetectionPass::SmallFaceRecovery);}
 for y in tile_starts(height,FACE_TILE_SIZE,FACE_TILE_OVERLAP){
  for x in tile_starts(width,FACE_TILE_SIZE,FACE_TILE_OVERLAP){
   let tw=FACE_TILE_SIZE.min(width-x);let th=FACE_TILE_SIZE.min(height-y);
   if tw==width&&th==height{continue;}
   plan.push(DetectionPass::Tile{x,y,width:tw,height:th});
  }
 }
 plan
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizedPoint { pub x: f32, pub y: f32, pub z: Option<f32> }
#[derive(Debug, Clone, PartialEq)]
pub struct FaceLandmarks { pub points: Vec<NormalizedPoint> }
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceBox { pub left: f32, pub top: f32, pub right: f32, pub bottom: f32 }
impl FaceBox {
    pub fn area(self) -> f32 { (self.right-self.left).max(0.0)*(self.bottom-self.top).max(0.0) }
    pub fn iou(self, other: Self) -> f32 {
        let l=self.left.max(other.left); let t=self.top.max(other.top);
        let r=self.right.min(other.right); let b=self.bottom.min(other.bottom);
        let intersection=(r-l).max(0.0)*(b-t).max(0.0);
        let union=self.area()+other.area()-intersection;
        if union>0.0 { intersection/union } else { 0.0 }
    }
    pub fn to_pixels(self, width:u32, height:u32)->Self {
        Self { left:(self.left*width as f32).clamp(0.0,width as f32),
            top:(self.top*height as f32).clamp(0.0,height as f32),
            right:(self.right*width as f32).clamp(0.0,width as f32),
            bottom:(self.bottom*height as f32).clamp(0.0,height as f32) }
    }
    /// Legacy ABPN crop: 1.55x face width, 1.72x height and +12% y shift.
    pub fn abpn_square_crop(self)->(i32,i32,i32,i32) {
        let fw=(self.right-self.left).max(2.0); let fh=(self.bottom-self.top).max(2.0);
        let side=(fw*1.55).max(fh*1.72).max(8.0).round_ties_even() as i32;
        let cx=(self.left+self.right)*0.5; let cy=(self.top+self.bottom)*0.5+fh*0.12;
        let x0=(cx-side as f32*0.5).round_ties_even() as i32;
        let y0=(cy-side as f32*0.5).round_ties_even() as i32;
        (x0,y0,x0+side,y0+side)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaceCropRect { pub x0: i32, pub y0: i32, pub x1: i32, pub y1: i32 }

/// Exact face-parser crop policy used by the legacy FaceMasker.
pub fn segmentation_crop(bounds: FaceBox) -> FaceCropRect {
    let fw=(bounds.right-bounds.left).max(2.0);
    let fh=(bounds.bottom-bounds.top).max(2.0);
    let side=(fw*1.42).max(fh*1.58).max(2.0).round_ties_even() as i32;
    let cx=(bounds.left+bounds.right)*0.5;
    let cy=(bounds.top+bounds.bottom)*0.5+fh*0.16;
    let x0=(cx-side as f32*0.5).round_ties_even() as i32;
    let y0=(cy-side as f32*0.5).round_ties_even() as i32;
    FaceCropRect{x0,y0,x1:x0+side,y1:y0+side}
}

const FEATURE_LANDMARKS: [&[usize]; 5] = [
    &[33,160,158,133,153,144,145,163,7,246,161,159,157,173],
    &[362,385,387,263,373,380,374,390,249,466,388,386,384,398],
    &[70,63,105,66,107,55,65,52,53,46],
    &[336,296,334,293,300,285,295,282,283,276],
    &[61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,78],
];

impl FaceLandmarks {
    /// Return eye, brow and lip polygons in local segmentation-crop coordinates.
    pub fn protected_feature_polygons(&self, image_width:u32, image_height:u32, crop:FaceCropRect) -> Vec<Vec<(i32,i32)>> {
        FEATURE_LANDMARKS.iter().filter_map(|indices| {
            indices.iter().map(|&index| self.points.get(index)).collect::<Option<Vec<_>>>().map(|points| {
                points.into_iter().map(|p| (
                    (p.x*image_width as f32-crop.x0 as f32) as i32,
                    (p.y*image_height as f32-crop.y0 as f32) as i32
                )).collect()
            })
        }).collect()
    }

    pub fn bounds(&self)->Option<FaceBox> {
        if self.points.is_empty(){return None;}
        let mut b=FaceBox{left:f32::INFINITY,top:f32::INFINITY,right:f32::NEG_INFINITY,bottom:f32::NEG_INFINITY};
        for p in &self.points {
            if !p.x.is_finite()||!p.y.is_finite(){return None;}
            b.left=b.left.min(p.x); b.top=b.top.min(p.y); b.right=b.right.max(p.x); b.bottom=b.bottom.max(p.y);
        }
        Some(b)
    }
    pub fn is_mediapipe_face(&self)->bool { self.points.len()>466 }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileTransform {
    pub tile_x:u32, pub tile_y:u32, pub tile_width:u32, pub tile_height:u32,
    pub source_scale:f32, pub frame_width:u32, pub frame_height:u32,
}
pub fn map_tile_landmarks(points:&[NormalizedPoint], transform:TileTransform)->Result<FaceLandmarks,AiError>{
    let TileTransform{tile_x,tile_y,tile_width,tile_height,source_scale,frame_width,frame_height}=transform;
    if source_scale<=0.0||!source_scale.is_finite()||frame_width==0||frame_height==0 {
        return Err(AiError::Inference("invalid tile coordinate transform".into()));
    }
    let mapped=points.iter().map(|p|NormalizedPoint{
        x:(tile_x as f32+p.x*tile_width as f32/source_scale)/frame_width as f32,
        y:(tile_y as f32+p.y*tile_height as f32/source_scale)/frame_height as f32,z:p.z
    }).collect();
    Ok(FaceLandmarks{points:mapped})
}
/// Greedy largest-face-first de-duplication, matching the Python FaceMasker.
pub fn deduplicate_faces(faces:Vec<FaceLandmarks>,iou_threshold:f32,limit:usize)->Vec<FaceLandmarks>{
    if limit == 0 { return Vec::new(); }
    let threshold=iou_threshold.clamp(0.0,1.0);
    let mut candidates:Vec<_>=faces.into_iter().filter(|f|f.is_mediapipe_face()).filter_map(|f|f.bounds().map(|b|(f,b))).collect();
    candidates.sort_by(|a,b|b.1.area().total_cmp(&a.1.area()));
    let mut accepted:Vec<(FaceLandmarks,FaceBox)>=Vec::new();
    for (face,bounds) in candidates {
        if accepted.iter().any(|(_,kept)|bounds.iou(*kept)>=threshold){continue;}
        accepted.push((face,bounds)); if accepted.len()>=limit{break;}
    }
    accepted.into_iter().map(|(f,_)|f).collect()
}
#[cfg(test)]
mod tests{
 use super::*;
 fn face(x:f32,y:f32,w:f32,h:f32)->FaceLandmarks{
  let mut points=vec![NormalizedPoint{x,y,z:None};478];
  points[1]=NormalizedPoint{x:x+w,y:y+h,z:None}; FaceLandmarks{points}
 }
 #[test] fn detector_plan_covers_small_recovery_and_tiles(){
  assert_eq!(detection_plan(600,600),vec![DetectionPass::FullFrame,DetectionPass::SmallFaceRecovery]);
  assert!(detection_plan(1400,900).iter().any(|p|matches!(p,DetectionPass::Tile{..})));
 }
 #[test] fn zero_face_limit_returns_no_detections(){assert!(deduplicate_faces(vec![face(0.1,0.1,0.2,0.2)],0.35,0).is_empty());}
 #[test] fn bounds_and_iou_are_normalized(){
  let a=face(0.1,0.1,0.4,0.4);let b=face(0.2,0.2,0.4,0.4);
  assert!(a.bounds().unwrap().iou(b.bounds().unwrap())>0.3);
 }
 #[test] fn duplicate_tile_detections_keep_largest_face(){
  let result=deduplicate_faces(vec![face(0.12,0.12,0.20,0.20),face(0.10,0.10,0.25,0.25),face(0.70,0.70,0.08,0.08)],0.35,50);
  assert_eq!(result.len(),2);assert!((result[0].bounds().unwrap().area()-0.0625).abs()<1e-6);
 }
 #[test] fn abpn_crop_matches_legacy_geometry(){
  let b=FaceBox{left:100.0,top:100.0,right:200.0,bottom:220.0};
  let(x0,y0,x1,y1)=b.abpn_square_crop();assert_eq!(x1-x0,y1-y0);assert_eq!(x1-x0,206);
 }

 #[test]
 fn python_pixel_rounding_and_landmark_truncation_are_preserved(){
  assert_eq!(2.5f32.round_ties_even(),2.0);
  assert_eq!(3.5f32.round_ties_even(),4.0);
  let landmarks=FaceLandmarks{points:vec![NormalizedPoint{x:0.25,y:0.35,z:None};478]};
  let polygons=landmarks.protected_feature_polygons(10,10,FaceCropRect{x0:0,y0:0,x1:10,y1:10});
  assert_eq!(polygons[0][0],(2,3));
 }
}
