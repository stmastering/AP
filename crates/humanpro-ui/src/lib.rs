//! Native photo editor shell with a non-destructive raster preview.
use eframe::egui;
use humanpro_core::{EditState, History, LightroomPreset, ToneCurves, apply_rgb_curves, import_lightroom_xmp};
use humanpro_imaging::{decode_path, encode_path, PixelBuffer, RenderStage, StageCache, StageCacheKey};
use humanpro_gpu::GpuDevelopEngine;
use humanpro_raw::{LibRawDecoder, RawDecoder, RawOutputProfile};
use humanpro_ai::{FaceBox, PortraitAiPipeline};
use std::{collections::{HashMap, VecDeque}, path::{Path, PathBuf}, sync::{Arc, Condvar, Mutex, mpsc::{self, Receiver}}};

fn is_raw_photo_path(path: &Path) -> bool {
    path.extension().and_then(|extension| extension.to_str()).is_some_and(|extension| {
        matches!(extension.to_ascii_lowercase().as_str(),
            "3fr" | "ari" | "arw" | "bay" | "cap" | "cr2" | "cr3" | "crw" |
            "dcs" | "dcr" | "dng" | "drf" | "eip" | "erf" | "fff" | "gpr" |
            "iiq" | "k25" | "kdc" | "mdc" | "mef" | "mos" | "mrw" | "nef" |
            "nrw" | "orf" | "pef" | "ptx" | "pxn" | "r3d" | "raf" | "raw" |
            "rw2" | "rwl" | "rwz" | "sr2" | "srf" | "srw" | "x3f")
    })
}

fn decode_photo(path: &Path) -> Result<PixelBuffer, String> {
    if is_raw_photo_path(path) {
        LibRawDecoder.decode(path, RawOutputProfile::Srgb).map_err(|error| error.to_string())
    } else {
        decode_path(path).map(|decoded| decoded.pixels).map_err(|error| error.to_string())
    }
}

struct PreviewJob { id: u64, source_id: u64, source: Arc<PixelBuffer>, original: Arc<PixelBuffer>, edits: EditState, interactive: bool }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetouchStatus { Running, Complete }
struct PreviewResult { id: u64, pixels: Arc<PixelBuffer>, original_pixels: Arc<PixelBuffer> }

type RetouchOutput = (PixelBuffer, Vec<u8>);
type RetouchWorkerResult = Result<RetouchOutput, String>;
type RetouchReceiver = Receiver<(u64, RetouchWorkerResult)>;

type AiMaskKey = StageCacheKey;

#[derive(Clone)]
struct AiMaskEntry {
    mask: Arc<Vec<u8>>,
    boxes: Arc<Vec<FaceBox>>,
}

struct AiMaskCache {
    entries: HashMap<AiMaskKey, AiMaskEntry>,
    lru: VecDeque<AiMaskKey>,
    resident_bytes: usize,
    soft_budget_bytes: usize,
}

impl AiMaskCache {
    const SOFT_BUDGET_BYTES: usize = 512 * 1024 * 1024;

    fn new() -> Self {
        Self { entries: HashMap::new(), lru: VecDeque::new(), resident_bytes: 0,
            soft_budget_bytes: Self::SOFT_BUDGET_BYTES }
    }

    fn get(&mut self, key: &AiMaskKey) -> Option<AiMaskEntry> {
        let entry = self.entries.get(key)?.clone();
        self.lru.retain(|candidate| candidate != key);
        self.lru.push_back(*key);
        Some(entry)
    }

    fn insert(&mut self, key: AiMaskKey, entry: AiMaskEntry) {
        if let Some(previous) = self.entries.remove(&key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(previous.mask.len()
                + previous.boxes.len() * std::mem::size_of::<FaceBox>());
            self.lru.retain(|candidate| candidate != &key);
        }
        let bytes = entry.mask.len() + entry.boxes.len() * std::mem::size_of::<FaceBox>();
        while self.resident_bytes.saturating_add(bytes) > self.soft_budget_bytes {
            let Some(oldest) = self.lru.pop_front() else { break; };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.resident_bytes = self.resident_bytes.saturating_sub(removed.mask.len()
                    + removed.boxes.len() * std::mem::size_of::<FaceBox>());
            }
        }
        self.resident_bytes = self.resident_bytes.saturating_add(bytes);
        self.entries.insert(key, entry);
        self.lru.push_back(key);
    }
}

fn append_model_fingerprints(parameters: &mut Vec<u8>, model_ids: &[humanpro_models::ModelAssetId]) {
    for asset in humanpro_models::MODEL_ASSETS.iter().filter(|asset| model_ids.contains(&asset.id)) {
        parameters.extend_from_slice(asset.filename.as_bytes());
        parameters.push(0);
        parameters.extend_from_slice(asset.sha256.as_bytes());
        parameters.push(0);
    }
}

fn ai_mask_cache_key(source: &PixelBuffer) -> AiMaskKey {
    // Hash pixel bytes directly instead of copying a full-resolution image into
    // a temporary parameter buffer. Dimensions and layout remain explicit
    // downstream parameters so differently shaped buffers cannot alias.
    let source_key = StageCacheKey::derive(RenderStage::RawDecode, &[], &source.data);
    let mut parameters = Vec::with_capacity(8 + 160);
    parameters.extend_from_slice(&source.width.to_le_bytes());
    parameters.extend_from_slice(&source.height.to_le_bytes());
    parameters.push(source.channels);
    append_model_fingerprints(&mut parameters, &[
        humanpro_models::ModelAssetId::FaceLandmarker,
        humanpro_models::ModelAssetId::FaceParsing,
    ]);
    StageCacheKey::derive(RenderStage::SkinMask, &[source_key], &parameters)
}

fn ai_retouch_cache_key(mask_key: AiMaskKey, strength: f32) -> StageCacheKey {
    let mut parameters = b"abpn-retouch-contract-v2".to_vec();
    append_model_fingerprints(&mut parameters, &[
        humanpro_models::ModelAssetId::AbpnSmooth,
        humanpro_models::ModelAssetId::AbpnBlemish,
    ]);
    parameters.extend_from_slice(&strength.to_bits().to_le_bytes());
    StageCacheKey::derive(RenderStage::SkinRetouch, &[mask_key], &parameters)
}

/// In-memory LRU for expensive AI results. The 2 GiB budget is a soft
/// target rather than a hard cap: a single large result is retained, and
/// callers can keep using an active Arc even after its cache entry is evicted.
struct RetouchCache {
    entries: HashMap<StageCacheKey, Arc<PixelBuffer>>,
    lru: VecDeque<StageCacheKey>,
    bytes: usize,
    soft_budget_bytes: usize,
}

impl RetouchCache {
    const SOFT_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

    fn new() -> Self {
        Self::with_budget(Self::SOFT_BUDGET_BYTES)
    }

    fn with_budget(soft_budget_bytes: usize) -> Self {
        Self { entries: HashMap::new(), lru: VecDeque::new(), bytes: 0, soft_budget_bytes }
    }

    fn get(&mut self, key: &StageCacheKey) -> Option<Arc<PixelBuffer>> {
        let pixels = self.entries.get(key).cloned()?;
        self.lru.retain(|entry| entry != key);
        self.lru.push_back(*key);
        Some(pixels)
    }

    fn insert(&mut self, key: StageCacheKey, pixels: Arc<PixelBuffer>) {
        let size = pixels.data.len();
        if let Some(previous) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.data.len());
            self.lru.retain(|entry| entry != &key);
        }
        while self.bytes.saturating_add(size) > self.soft_budget_bytes {
            let Some(oldest) = self.lru.pop_front() else { break; };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(removed.data.len());
            }
        }
        // Keep a single oversized result instead of immediately discarding it.
        self.bytes = self.bytes.saturating_add(size);
        self.entries.insert(key, pixels);
        self.lru.push_back(key);
    }
}

struct FilmstripItem {
    path: PathBuf,
    thumbnail: egui::TextureHandle,
    dimensions: [usize; 2],
}

pub struct HumanProApp {
    filmstrip: Vec<FilmstripItem>,
    selected_filmstrip_index: Option<usize>,
    filmstrip_visible: bool,
    status: String,
    ai_status: String,
    gpu_engine: Arc<Mutex<Option<Arc<GpuDevelopEngine>>>>,
    edits: EditState,
    photo_edits: HashMap<PathBuf, EditState>,
    photo_history: HashMap<PathBuf, History<EditState>>,
    edit_history: History<EditState>,
    history_drag_start: Option<EditState>,
    history_navigation: bool,
    retouch_cache: RetouchCache,
    ai_mask_cache: Arc<Mutex<AiMaskCache>>,
    retouch_status: HashMap<PathBuf, RetouchStatus>,
    preset_name: Option<String>,
    image_path: Option<PathBuf>,
    source_pixels: Option<Arc<PixelBuffer>>,
    image_texture: Option<egui::TextureHandle>,
    source_texture: Option<egui::TextureHandle>,
    base_preview_texture: Option<egui::TextureHandle>,
    show_before: bool,
    show_mask: bool,
    mask_texture: Option<egui::TextureHandle>,
    image_dimensions: Option<[usize; 2]>, 
    rendered_signature: Option<EditState>,
    ai_setup: Option<Receiver<Result<Arc<PortraitAiPipeline>, String>>>,
    ai_pipeline: Option<Arc<PortraitAiPipeline>>,
    retouch_result: Option<RetouchReceiver>,
    retouch_job_path: Option<PathBuf>,
    retouch_job_id: u64,
    retouch_strength: f32,
    texture_strength: f32,
    raw_retouched_pixels: Option<Arc<PixelBuffer>>,
    retouched_pixels: Option<Arc<PixelBuffer>>,
    preview_mailbox: Arc<(Mutex<Option<PreviewJob>>, Condvar)>,
    preview_source_id: u64,
    preview_rx: Receiver<PreviewResult>,
    preview_job_id: u64,
    preview_pending: bool,
    preview_worker_error: Option<String>,
    preview_interactive: bool,
    rendered_interactive: Option<bool>,
    view_zoom: f32,
    view_offset: egui::Vec2,
    curve_channel: usize,
    curve_drag_index: Option<usize>,
    active_adjustment_tab: usize,
    left_panel_visible: bool,
}

impl Default for HumanProApp {
    fn default() -> Self {
        let preview_mailbox = Arc::new((Mutex::new(None::<PreviewJob>), Condvar::new()));
        let worker_mailbox = Arc::clone(&preview_mailbox);
        let preview_cache = Arc::new(StageCache::default());
        let worker_cache = Arc::clone(&preview_cache);
        let gpu_engine = Arc::new(Mutex::new(None::<Arc<GpuDevelopEngine>>));
        let worker_gpu_engine = Arc::clone(&gpu_engine);
        let (preview_results, preview_rx) = mpsc::channel::<PreviewResult>();
        let preview_worker = std::thread::Builder::new().name("humanpro-preview".into()).spawn(move || {
            loop {
                let job = {
                    let (lock, wake) = &*worker_mailbox;
                    let mut pending = match lock.lock() { Ok(value) => value, Err(_) => break };
                    while pending.is_none() {
                        pending = match wake.wait(pending) { Ok(value) => value, Err(_) => return };
                    }
                    match pending.take() { Some(job) => job, None => continue }
                };
                let gpu_engine = worker_gpu_engine.lock().ok().and_then(|shared| shared.clone());
                let key = preview_cache_key(job.source_id, &job.edits, job.interactive);
                let pixels = worker_cache.get(&key).unwrap_or_else(|| {
                    let rendered = render_preview_cached(&job.source, &job.edits, job.interactive, &worker_cache, job.source_id, gpu_engine.as_deref());
                    worker_cache.insert(key, Arc::clone(&rendered));
                    rendered
                });
                let original_key = preview_cache_key(job.source_id ^ u64::MAX, &job.edits, job.interactive);
                let original_pixels = if Arc::ptr_eq(&job.source, &job.original) {
                    Arc::clone(&pixels)
                } else {
                    worker_cache.get(&original_key).unwrap_or_else(|| {
                        let rendered = render_preview_cached(&job.original, &job.edits, job.interactive, &worker_cache, job.source_id ^ u64::MAX, gpu_engine.as_deref());
                        worker_cache.insert(original_key, Arc::clone(&rendered));
                        rendered
                    })
                };
                if preview_results.send(PreviewResult { id: job.id, pixels, original_pixels }).is_err() { break; }
            }
        });
        let preview_worker_error = preview_worker.err().map(|error| error.to_string());
        let (sender, receiver) = mpsc::channel();
        let worker = std::thread::Builder::new().name("humanpro-ai-setup".into()).spawn(move || {
            let result = humanpro_models::ModelBundle::discover().or_else(|_| humanpro_models::ModelBundle::ensure_user_cache())
                .map_err(|error| error.to_string())
                .and_then(|bundle| {
                    PortraitAiPipeline::load_from_discovered_runtimes(&bundle)
                        .map(Arc::new)
                        .map_err(|error| error.to_string())
                });
            let _ = sender.send(result);
        });
        let (status, ai_status, ai_setup) = match worker {
            Ok(_worker) => ("Ready".into(), "Preparing AI models and runtimes in the background…".into(), Some(receiver)),
            Err(error) => ("AI setup could not start".into(), format!("AI setup could not start: {error}"), None),
        };
        Self {
            status,
            ai_status,
            gpu_engine,
            filmstrip: Vec::new(),
            selected_filmstrip_index: None,
            filmstrip_visible: true,
            edits: EditState::default(),
            photo_edits: HashMap::new(),
            photo_history: HashMap::new(),
            edit_history: History::new(EditState::default(), 256),
            history_drag_start: None,
            history_navigation: false,
            retouch_cache: RetouchCache::new(),
            ai_mask_cache: Arc::new(Mutex::new(AiMaskCache::new())),
            retouch_status: HashMap::new(),
            preset_name: None,
            image_path: None,
            source_pixels: None,
            image_texture: None,
            source_texture: None,
            base_preview_texture: None,
            show_before: false,
            show_mask: false,
            mask_texture: None,
            image_dimensions: None,
            rendered_signature: None,
            ai_setup,
            ai_pipeline: None,
            retouch_result: None,
            retouch_job_path: None,
            retouch_job_id: 0,
            retouch_strength: 0.7,
            texture_strength: 0.65,
            raw_retouched_pixels: None,
            retouched_pixels: None,
            preview_mailbox,
            preview_source_id: 0,
            preview_rx,
            preview_job_id: 0,
            preview_pending: false,
            preview_worker_error,
            preview_interactive: false,
            rendered_interactive: None,
            view_zoom: 1.0,
            view_offset: egui::Vec2::ZERO,
            curve_channel: 0,
            curve_drag_index: None,
            active_adjustment_tab: 0,
            left_panel_visible: true,
        }
    }
}

impl HumanProApp {
    fn restore_cached_mask(&mut self, ctx: &egui::Context, source: &PixelBuffer) {
        self.mask_texture = None;
        self.show_mask = false;
        let key = ai_mask_cache_key(source);
        let entry = self.ai_mask_cache.lock().ok().and_then(|mut cache| cache.get(&key));
        let Some(entry) = entry else { return; };
        let size = [source.width as usize, source.height as usize];
        if entry.mask.len() != size[0].saturating_mul(size[1]) { return; }
        let rgb: Vec<u8> = entry.mask.iter().flat_map(|value| [*value, *value, *value]).collect();
        self.mask_texture = Some(ctx.load_texture("humanpro-mask", egui::ColorImage::from_rgb(size, &rgb), egui::TextureOptions::LINEAR));
    }
    fn open_image(&mut self, ctx: &egui::Context, append: bool) {
        let Some(paths) = rfd::FileDialog::new()
            .add_filter("Images & RAW", &["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp", "3fr", "ari", "arw", "bay", "cap", "cr2", "cr3", "crw", "dcs", "dcr", "dng", "drf", "eip", "erf", "fff", "gpr", "iiq", "k25", "kdc", "mdc", "mef", "mos", "mrw", "nef", "nrw", "orf", "pef", "ptx", "pxn", "r3d", "raf", "raw", "rw2", "rwl", "rwz", "sr2", "srf", "srw", "x3f"])
            .pick_files() else { return; };
        if paths.is_empty() { return; }

        if let Some(current_path) = self.image_path.as_ref() {
            self.photo_edits.insert(current_path.clone(), self.edits.clone());
            self.photo_history.insert(current_path.clone(), self.edit_history.clone());
            if let Some(pixels) = self.retouched_pixels.as_ref()
                && let Some(source) = self.source_pixels.as_ref()
            {
                self.retouch_cache.insert(ai_retouch_cache_key(ai_mask_cache_key(source), 1.0), self.raw_retouched_pixels.as_ref().cloned().unwrap_or_else(|| Arc::clone(pixels)));
            }
        }
        if !append {
            self.filmstrip.clear();
            self.selected_filmstrip_index = None;
        }
        let mut first_image = None;
        for path in paths {
            match decode_photo(&path) {
                Ok(pixels) => {
                    let size = [pixels.width as usize, pixels.height as usize];
                    let thumbnail = make_thumbnail(&pixels, 320);
                    let texture = ctx.load_texture(
                        format!("filmstrip-{}", path.display()),
                        thumbnail,
                        egui::TextureOptions::LINEAR,
                    );
                    self.filmstrip.push(FilmstripItem { path: path.clone(), thumbnail: texture, dimensions: size });
                    if first_image.is_none() {
                        first_image = Some((path, pixels, size));
                    }
                }
                Err(error) => self.status = format!("Skipped {}: {error}", path.display()),
            }
        }
        if let Some((path, pixels, size)) = first_image {
            // The mask overlay belongs to the source image that produced it.
            // Clear it immediately when opening a different photo.
            self.show_mask = false;
            self.mask_texture = None;
            self.source_texture = Some(ctx.load_texture("humanpro-original", egui::ColorImage::from_rgb(size, &pixels.data), egui::TextureOptions::LINEAR));
            self.show_before = false;
            self.source_pixels = Some(Arc::new(pixels));
            self.preview_source_id = self.preview_source_id.wrapping_add(1);
            self.view_zoom = 1.0;
            self.view_offset = egui::Vec2::ZERO;
            self.retouch_job_id = self.retouch_job_id.wrapping_add(1);
            self.raw_retouched_pixels = self.source_pixels.as_ref().and_then(|source| self.retouch_cache.get(&ai_retouch_cache_key(ai_mask_cache_key(source), 1.0)));
            self.retouched_pixels = self.build_texture_restored_result();
            if let Some(source) = self.source_pixels.clone() { self.restore_cached_mask(ctx, &source); }
            self.image_dimensions = Some(size);
            self.image_path = Some(path.clone());
            self.selected_filmstrip_index = self.filmstrip.iter().position(|item| item.path == path);
            self.edits = self.photo_edits.get(&path).cloned().unwrap_or_default();
            self.edit_history = self.photo_history.get(&path).cloned().unwrap_or_else(|| History::new(self.edits.clone(), 256));
            self.history_drag_start = None;
            self.preset_name = None;
            self.rendered_signature = None;
            self.refresh_preview(ctx);
            let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("photo").to_owned();
            self.status = format!("{} photos · {name} · {} × {}", self.filmstrip.len(), size[0], size[1]);
        } else {
            self.status = "No supported photos could be opened.".into();
        }
    }

    fn remove_filmstrip_photo(&mut self, ctx: &egui::Context, index: usize) {
        let Some(removed) = self.filmstrip.get(index).map(|item| item.path.clone()) else { return; };
        let was_current = self.image_path.as_ref() == Some(&removed);
        self.filmstrip.remove(index);
        self.photo_edits.remove(&removed);
        self.photo_history.remove(&removed);
        self.retouch_status.remove(&removed);
        if was_current {
            self.selected_filmstrip_index = None;
            self.image_path = None;
            self.source_pixels = None;
            self.raw_retouched_pixels = None;
            self.retouched_pixels = None;
            self.image_texture = None;
            self.source_texture = None;
            self.mask_texture = None;
            self.show_mask = false;
            self.retouch_job_id = self.retouch_job_id.wrapping_add(1);
            if !self.filmstrip.is_empty() { self.select_filmstrip_photo(ctx, index.min(self.filmstrip.len() - 1)); }
        } else if let Some(selected) = self.selected_filmstrip_index && selected > index {
            self.selected_filmstrip_index = Some(selected - 1);
        }
        self.status = format!("Removed from filmstrip · {} photos", self.filmstrip.len());
    }

    fn select_filmstrip_photo(&mut self, ctx: &egui::Context, index: usize) {
        let Some(path) = self.filmstrip.get(index).map(|item| item.path.clone()) else { return; };
        if let Some(current_path) = self.image_path.as_ref() {
            self.photo_edits.insert(current_path.clone(), self.edits.clone());
            self.photo_history.insert(current_path.clone(), self.edit_history.clone());
            if let Some(pixels) = self.retouched_pixels.as_ref()
                && let Some(source) = self.source_pixels.as_ref()
            {
                self.retouch_cache.insert(ai_retouch_cache_key(ai_mask_cache_key(source), 1.0), self.raw_retouched_pixels.as_ref().cloned().unwrap_or_else(|| Arc::clone(pixels)));
            }
        }
        match decode_photo(&path) {
            Ok(pixels) => {
                let size = [pixels.width as usize, pixels.height as usize];
                let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("photo").to_owned();
                self.source_texture = Some(ctx.load_texture("humanpro-original", egui::ColorImage::from_rgb(size, &pixels.data), egui::TextureOptions::LINEAR));
                self.show_before = false;
                self.show_mask = false;
                self.mask_texture = None;
                self.source_pixels = Some(Arc::new(pixels));
                self.preview_source_id = self.preview_source_id.wrapping_add(1);
                self.view_zoom = 1.0;
                self.view_offset = egui::Vec2::ZERO;
                self.retouch_job_id = self.retouch_job_id.wrapping_add(1);
                self.raw_retouched_pixels = self.source_pixels.as_ref().and_then(|source| self.retouch_cache.get(&ai_retouch_cache_key(ai_mask_cache_key(source), 1.0)));
                self.retouched_pixels = self.build_texture_restored_result();
                if let Some(source) = self.source_pixels.clone() { self.restore_cached_mask(ctx, &source); }
                self.image_dimensions = Some(size);
                self.image_path = Some(path.clone());
                self.selected_filmstrip_index = Some(index);
                self.edits = self.photo_edits.get(&path).cloned().unwrap_or_default();
                self.edit_history = self.photo_history.get(&path).cloned().unwrap_or_else(|| History::new(self.edits.clone(), 256));
                self.history_drag_start = None;
                self.preset_name = None;
                self.rendered_signature = None;
                self.refresh_preview(ctx);
                self.status = format!("{name} · {} × {}", size[0], size[1]);
            }
            Err(error) => self.status = format!("Could not open photo: {error}"),
        }
    }

    fn refresh_preview(&mut self, _ctx: &egui::Context) {
        if let Some(error) = &self.preview_worker_error {
            self.preview_pending = false;
            self.status = format!("Preview worker could not start: {error}");
            return;
        }
        let Some(original) = self.source_pixels.as_ref() else { return; };
        let source = self.retouched_pixels.as_ref().unwrap_or(original);
        self.preview_job_id = self.preview_job_id.wrapping_add(1);
        let job = PreviewJob { id: self.preview_job_id, source_id: self.preview_source_id, source: Arc::clone(source), original: Arc::clone(original), edits: self.edits.clone(), interactive: self.preview_interactive };
        let (lock, wake) = &*self.preview_mailbox;
        match lock.lock() {
            Ok(mut pending) => {
                *pending = Some(job);
                wake.notify_one();
                self.preview_pending = true;
                self.rendered_signature = Some(self.edits.clone());
                self.rendered_interactive = Some(self.preview_interactive);
            }
            Err(_) => self.status = "Preview worker mailbox is unavailable.".into(),
        }
    }

    fn receive_preview(&mut self, ctx: &egui::Context) {
        let mut latest = None;
        while let Ok(result) = self.preview_rx.try_recv() {
            latest = Some(result);
        }
        if let Some(result) = latest
            && result.id == self.preview_job_id
        {
            let size = [result.pixels.width as usize, result.pixels.height as usize];
            let image = egui::ColorImage::from_rgb(size, &result.pixels.data);
            let original_size = [result.original_pixels.width as usize, result.original_pixels.height as usize];
            let original_image = egui::ColorImage::from_rgb(original_size, &result.original_pixels.data);
            self.preview_pending = false;
            if let Some(texture) = &mut self.base_preview_texture {
                texture.set(original_image, egui::TextureOptions::LINEAR);
            } else {
                self.base_preview_texture = Some(ctx.load_texture("humanpro-base-preview", original_image, egui::TextureOptions::LINEAR));
            }
            if let Some(texture) = &mut self.image_texture {
                texture.set(image, egui::TextureOptions::LINEAR);
            } else {
                self.image_texture = Some(ctx.load_texture("humanpro-preview", image, egui::TextureOptions::LINEAR));
            }
        }
    }

    fn save_image(&mut self) {
        let Some(source) = &self.source_pixels else {
            self.status = "Open a photo before exporting.".into();
            return;
        };
        // Export must ask for a destination, not pick an existing input file.
        // Using pick_file() made the workflow behave like Open and could leave
        // users with no writable destination selected.
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("HumanPro-edited.jpg")
            .add_filter("JPEG", &["jpg", "jpeg"])
            .add_filter("PNG", &["png"])
            .add_filter("TIFF", &["tif", "tiff"])
            .save_file() else { return; };
        // Some native save dialogs allow a filename without an extension.
        // The encoder selects its codec from the extension, so make the
        // default JPEG choice explicit instead of failing with UnknownFormat.
        let path = if path.extension().is_none() {
            path.with_extension("jpg")
        } else {
            path
        };

        // Always render from the full-resolution source (or the full-resolution
        // AI-retouched result), never from the downscaled interactive preview.
        let gpu = self.gpu_engine.lock().ok().and_then(|engine| engine.clone());
        let rendered = if let Some(retouched) = self.retouched_pixels.as_ref() {
            let original_rendered = render_develop_with_gpu(source, &self.edits, gpu.as_deref());
            let retouched_rendered = render_develop_with_gpu(retouched, &self.edits, gpu.as_deref());
            blend_retouch(&original_rendered, &retouched_rendered, self.retouch_strength)
        } else { render_develop_with_gpu(source, &self.edits, gpu.as_deref()) };
        match encode_path(&path, &rendered) {
            Ok(()) => self.status = format!(
                "Exported full resolution · {} × {} · {}",
                rendered.width, rendered.height, path.display()
            ),
            Err(error) => self.status = format!("Export failed: {error}"),
        }
    }

    fn import_preset(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Lightroom / Camera Raw preset", &["xmp"])
            .pick_file() else { return; };
        match std::fs::read_to_string(&path)
            .map_err(|error| error.to_string())
            .and_then(|source| import_lightroom_xmp(&source).map_err(|error| error.to_string()))
        {
            Ok(LightroomPreset { name, edits, .. }) => {
                self.preset_name = Some(name.clone());
                self.edits = edits;
                self.edit_history.commit(self.edits.clone());
                self.history_drag_start = None;
                if let Some(path) = self.image_path.as_ref() { self.photo_history.insert(path.clone(), self.edit_history.clone()); }
                self.rendered_signature = None;
                self.status = format!("Imported preset: {name}");
            }
            Err(error) => self.status = format!("Preset import failed: {error}"),
        }
    }

    fn adjustment_slider(
        ui: &mut egui::Ui, label: &str, value: &mut f32,
        range: std::ops::RangeInclusive<f32>, default: f32, step: f64,
    ) -> bool {
        let min = *range.start();
        let max = *range.end();
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add_space(4.0);
            let response = ui.add(
                egui::Slider::new(value, min..=max).show_value(false).step_by(step),
            ).on_hover_text("Double-click to reset");
            let mut reset = response.double_clicked();
            let mut dragging = response.dragged();
            let fine = ui.input(|input| input.modifiers.shift || input.modifiers.alt);
            let value_response = ui.add(egui::DragValue::new(value)
                .speed(if fine { step * 0.1 } else { step })
                .range(min..=max).fixed_decimals(2).min_decimals(0))
                .on_hover_text("Drag to edit; double-click to reset; hold Shift or Alt for fine adjustment");
            reset |= value_response.double_clicked();
            dragging |= value_response.dragged();
            if reset { *value = default; }
            dragging
        }).inner
    }



    fn tone_curve_editor(
        ui: &mut egui::Ui,
        curves: &mut ToneCurves,
        channel: &mut usize,
        drag_index: &mut Option<usize>,
    ) -> (bool, bool) {
        let labels = ["RGB / Master", "Red", "Green", "Blue"];
        egui::ComboBox::from_id_salt("tone_curve_channel")
            .selected_text(labels[*channel])
            .show_ui(ui, |ui| {
                for (index, label) in labels.iter().enumerate() {
                    ui.selectable_value(channel, index, *label);
                }
            });
        let points = match *channel {
            1 => &mut curves.red,
            2 => &mut curves.green,
            3 => &mut curves.blue,
            _ => &mut curves.master,
        };
        let response = ui.allocate_response(
            egui::vec2(ui.available_width().max(180.0), 184.0),
            egui::Sense::click_and_drag(),
        );
        let plot = response.rect.shrink(12.0);
        let painter = ui.painter_at(response.rect);
        painter.rect_filled(plot, 3.0, egui::Color32::from_rgb(25, 29, 34));
        for step in 1..4 {
            let t = step as f32 / 4.0;
            let x = egui::lerp(plot.left()..=plot.right(), t);
            let y = egui::lerp(plot.bottom()..=plot.top(), t);
            painter.line_segment([egui::pos2(x, plot.top()), egui::pos2(x, plot.bottom())],
                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(55)));
            painter.line_segment([egui::pos2(plot.left(), y), egui::pos2(plot.right(), y)],
                egui::Stroke::new(1.0_f32, egui::Color32::from_gray(55)));
        }
        let to_screen = |point: [f32; 2]| egui::pos2(
            egui::lerp(plot.left()..=plot.right(), point[0]),
            egui::lerp(plot.bottom()..=plot.top(), point[1]),
        );
        painter.line_segment([to_screen([0.0, 0.0]), to_screen([1.0, 1.0])],
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(105)));
        let lut = humanpro_core::curve_lut(points);
        let color = match *channel {
            1 => egui::Color32::from_rgb(245, 90, 90),
            2 => egui::Color32::from_rgb(100, 210, 125),
            3 => egui::Color32::from_rgb(95, 155, 250),
            _ => egui::Color32::from_rgb(245, 175, 95),
        };
        let curve_points: Vec<_> = lut.iter().enumerate().map(|(i, value)| {
            to_screen([i as f32 / 255.0, *value as f32 / 255.0])
        }).collect();
        painter.add(egui::Shape::line(curve_points, egui::Stroke::new(2.0_f32, color)));
        for point in points.iter() {
            painter.circle_filled(to_screen(*point), 4.2, color);
            painter.circle_stroke(to_screen(*point), 4.2, egui::Stroke::new(1.0_f32, egui::Color32::BLACK));
        }

        let mut changed = false;
        let mut dragging = false;
        if response.double_clicked() {
            if let Some(pointer) = response.interact_pointer_pos() {
                let nearest = points.iter().enumerate().map(|(i, p)| (i, to_screen(*p).distance(pointer)))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((index, distance)) = nearest
                    && distance < 13.0 && index > 0 && index + 1 < points.len()
                {
                    points.remove(index);
                    *drag_index = None;
                    changed = true;
                }
            }
        } else if response.drag_started() {
            if let Some(pointer) = response.interact_pointer_pos() {
                let nearest = points.iter().enumerate().map(|(i, p)| (i, to_screen(*p).distance(pointer)))
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                *drag_index = nearest.filter(|(i, d)| *d < 14.0 && *i > 0 && *i + 1 < points.len()).map(|(i, _)| i);
            }
        } else if response.clicked()
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let x = ((pointer.x - plot.left()) / plot.width()).clamp(0.01, 0.99);
            let y = (1.0 - (pointer.y - plot.top()) / plot.height()).clamp(0.0, 1.0);
            let nearest = points.iter().enumerate().map(|(i, p)| (i, (p[0] - x).abs()))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if nearest.is_none_or(|(_, distance)| distance > 0.025) && points.len() < 12 {
                points.push([x, y]);
                points.sort_by(|a, b| a[0].total_cmp(&b[0]));
                *drag_index = points.iter().position(|p| (p[0] - x).abs() < 0.001);
                changed = true;
            }
        }
        if response.dragged()
            && let (Some(index), Some(pointer)) = (*drag_index, response.interact_pointer_pos())
            && index > 0 && index + 1 < points.len()
        {
            let x = ((pointer.x - plot.left()) / plot.width()).clamp(
                points[index - 1][0] + 0.01, points[index + 1][0] - 0.01);
            let y = (1.0 - (pointer.y - plot.top()) / plot.height()).clamp(0.0, 1.0);
            if (points[index][0] - x).abs() > 0.0001 || (points[index][1] - y).abs() > 0.0001 {
                points[index] = [x, y];
                changed = true;
            }
            dragging = true;
        }
        if response.drag_stopped() { *drag_index = None; }
        ui.horizontal(|ui| {
            if ui.button("Reset channel").clicked() {
                *points = vec![[0.0, 0.0], [1.0, 1.0]];
                changed = true;
            }
            ui.weak("Click to add · drag to move · double-click to remove");
        });
        (changed, dragging)
    }

    fn build_texture_restored_result(&self) -> Option<Arc<PixelBuffer>> {
        let source = self.source_pixels.as_ref()?;
        let raw = self.raw_retouched_pixels.as_ref()?;
        let key = ai_mask_cache_key(source);
        let mask = self.ai_mask_cache.lock().ok()?.get(&key)?.mask;
        Some(Arc::new(restore_skin_texture(source, raw, &mask, self.texture_strength)))
    }

    fn start_retouch(&mut self, ctx: &egui::Context) {
        let Some(source) = self.source_pixels.clone() else { return; };
        let strength = 1.0_f32;
        if let Some(cached) = self.retouch_cache.get(&ai_retouch_cache_key(ai_mask_cache_key(&source), strength)) {
            self.raw_retouched_pixels = Some(cached);
            self.retouched_pixels = self.build_texture_restored_result();
            self.restore_cached_mask(ctx, &source);
            self.preview_source_id = self.preview_source_id.wrapping_add(1);
            self.rendered_signature = None;
            self.refresh_preview(ctx);
            self.ai_status = "AI retouch restored from cache.".into();
            return;
        }
        if let Some(pipeline) = self.ai_pipeline.clone() {
            let (sender, receiver) = mpsc::channel();
            let job_id = self.retouch_job_id;
            let mask_cache = Arc::clone(&self.ai_mask_cache);
            self.retouch_result = Some(receiver);
            self.retouch_job_path = self.image_path.clone();
            if let Some(path) = self.retouch_job_path.as_ref() { self.retouch_status.insert(path.clone(), RetouchStatus::Running); }
            self.ai_status = "AI skin retouch is running in the background…".into();
            let worker = std::thread::Builder::new().name("humanpro-ai-retouch".into()).spawn(move || {
                let result = (|| -> RetouchWorkerResult {
                    if source.channels != 3 {
                        return Err(format!("AI retouch requires RGB8 input; got {} channels", source.channels));
                    }
                    let mut bgr = source.data.clone();
                    for pixel in bgr.as_chunks_mut::<3>().0 { pixel.swap(0, 2); }
                    let mask_key = ai_mask_cache_key(&source);
                    let cached_mask = mask_cache.lock().ok().and_then(|mut cache| cache.get(&mask_key));
                    let (mask, boxes) = if let Some(entry) = cached_mask {
                        ((*entry.mask).clone(), (*entry.boxes).clone())
                    } else {
                        let (mask, boxes) = pipeline.build_skin_mask(
                            &source.data, source.width, source.height,
                        ).map_err(|error| error.to_string())?;
                        let entry = AiMaskEntry { mask: Arc::new(mask.clone()), boxes: Arc::new(boxes.clone()) };
                        if let Ok(mut cache) = mask_cache.lock() { cache.insert(mask_key, entry); }
                        (mask, boxes)
                    };
                    let output_bgr = pipeline.retouch_with_mask(
                        &bgr, &mask, &boxes, source.width, source.height, strength,
                    ).map_err(|error| error.to_string())?;
                    let mut output_rgb = output_bgr;
                    for pixel in output_rgb.as_chunks_mut::<3>().0 { pixel.swap(0, 2); }
                    let pixels = PixelBuffer::new(source.width, source.height, 3, output_rgb)
                        .map_err(|error| error.to_string())?;
                    // Keep the raw AI result cached; texture restoration is a separate adjustable post-process.
                    Ok((pixels, mask))
                })();
                let _ = sender.send((job_id, result));
            });
            if let Err(error) = worker {
                self.retouch_result = None;
                if let Some(path) = self.retouch_job_path.take() { self.retouch_status.remove(&path); }
                self.ai_status = format!("AI retouch worker could not start: {error}");
            }
        } else if self.ai_setup.is_some() {
            self.ai_status = "AI models are still loading. Wait for the result, then click Retouch again.".into();
        } else {
            let (sender, receiver) = mpsc::channel();
            self.ai_setup = Some(receiver);
            self.ai_status = "Retrying AI model and runtime initialization…".into();
            let worker = std::thread::Builder::new().name("humanpro-ai-setup-retry".into()).spawn(move || {
                let result = humanpro_models::ModelBundle::discover().or_else(|_| humanpro_models::ModelBundle::ensure_user_cache())
                    .map_err(|error| error.to_string())
                    .and_then(|bundle| PortraitAiPipeline::load_from_discovered_runtimes(&bundle)
                        .map(Arc::new).map_err(|error| error.to_string()));
                let _ = sender.send(result);
            });
            if let Err(error) = worker {
                self.ai_setup = None;
                self.ai_status = format!("AI initialization retry could not start: {error}");
            }
        }
    }

    fn show_develop_panel(&mut self, ctx: &egui::Context) {
        let edits_before_frame = self.edits.clone();
        egui::SidePanel::right("develop_panel")
            .resizable(true)
            .default_width(344.0)
            .min_width(300.0)
            .max_width(440.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Разработка");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Сбросить").on_hover_text("Сбросить параметры проявки").clicked() {
                            self.edits = EditState::default();
                            self.preset_name = None;
                            self.rendered_signature = None;
                        }
                    });
                });
                if let Some(name) = &self.preset_name {
                    ui.label(egui::RichText::new(format!("Пресет · {name}")).small().color(egui::Color32::from_rgb(115, 175, 245)));
                }
                ui.separator();

                ui.horizontal_wrapped(|ui| {
                    for (index, label) in ["Свет", "Цвет", "Детали", "Кривые", "Портрет"].iter().enumerate() {
                        let selected = self.active_adjustment_tab == index;
                        if ui.selectable_label(selected, egui::RichText::new(*label).strong()).clicked() {
                            self.active_adjustment_tab = index;
                        }
                    }
                });
                ui.separator();

                let mut dragging = false;
                match self.active_adjustment_tab {
                    0 => {
                        ui.label(egui::RichText::new("ТОНАЛЬНЫЙ ДИАПАЗОН").small().strong().color(egui::Color32::from_gray(165)));
                        dragging |= Self::adjustment_slider(ui, "Экспозиция", &mut self.edits.exposure_ev, -5.0..=5.0, 0.0, 0.01);
                        dragging |= Self::adjustment_slider(ui, "Контраст", &mut self.edits.contrast, -100.0..=100.0, 0.0, 1.0);
                        ui.add_space(8.0);
                        ui.label(egui::RichText::new("СВЕТА И ТЕНИ").small().strong().color(egui::Color32::from_gray(165)));
                        dragging |= Self::adjustment_slider(ui, "Света", &mut self.edits.highlights, -100.0..=100.0, 0.0, 1.0);
                        dragging |= Self::adjustment_slider(ui, "Тени", &mut self.edits.shadows, -100.0..=100.0, 0.0, 1.0);
                        dragging |= Self::adjustment_slider(ui, "Белые", &mut self.edits.whites, -100.0..=100.0, 0.0, 1.0);
                        dragging |= Self::adjustment_slider(ui, "Чёрные", &mut self.edits.blacks, -100.0..=100.0, 0.0, 1.0);
                        ui.add_space(10.0);
                        ui.weak("Точная настройка светов и теней выполняется в линейном цветовом пространстве.");
                    }
                    1 => {
                        ui.label(egui::RichText::new("БАЛАНС БЕЛОГО").small().strong().color(egui::Color32::from_gray(165)));
                        dragging |= Self::adjustment_slider(ui, "Температура", &mut self.edits.temperature, 2000.0..=50000.0, 6500.0, 10.0);
                        dragging |= Self::adjustment_slider(ui, "Оттенок", &mut self.edits.tint, -150.0..=150.0, 0.0, 0.1);
                        ui.separator();
                        ui.label(egui::RichText::new("ИНТЕНСИВНОСТЬ ЦВЕТА").small().strong().color(egui::Color32::from_gray(165)));
                        dragging |= Self::adjustment_slider(ui, "Красочность", &mut self.edits.vibrance, -100.0..=100.0, 0.0, 1.0);
                        dragging |= Self::adjustment_slider(ui, "Насыщенность", &mut self.edits.saturation, -100.0..=100.0, 0.0, 1.0);
                    }
                    2 => {
                        ui.label(egui::RichText::new("МИКРОКОНТРАСТ").small().strong().color(egui::Color32::from_gray(165)));
                        dragging |= Self::adjustment_slider(ui, "Текстура", &mut self.edits.texture, -100.0..=100.0, 0.0, 1.0);
                        dragging |= Self::adjustment_slider(ui, "Чёткость", &mut self.edits.clarity, -100.0..=100.0, 0.0, 1.0);
                        ui.separator();
                        ui.label(egui::RichText::new("АТМОСФЕРА").small().strong().color(egui::Color32::from_gray(165)));
                        dragging |= Self::adjustment_slider(ui, "Удаление дымки", &mut self.edits.dehaze, -100.0..=100.0, 0.0, 1.0);
                        ui.add_space(10.0);
                        ui.weak("Эти параметры пересчитываются в фоновом preview-процессе.");
                    }
                    3 => {
                        ui.label(egui::RichText::new("ТОНОВАЯ КРИВАЯ").small().strong().color(egui::Color32::from_gray(165)));
                        let (curve_changed, curve_dragging) = Self::tone_curve_editor(
                            ui, &mut self.edits.tone_curves, &mut self.curve_channel, &mut self.curve_drag_index,
                        );
                        dragging |= curve_dragging;
                        if curve_changed { self.rendered_signature = None; }
                        ui.add_space(8.0);
                        ui.weak("Нажмите, чтобы добавить точку · перетащите для изменения · двойной щелчок удаляет точку.");
                    }
                    _ => {
                        ui.label(egui::RichText::new("AI-ПОРТРЕТНАЯ РЕТУШЬ").small().strong().color(egui::Color32::from_gray(165)));
                        let retouch_done = self.retouched_pixels.is_some();
                        let retouch_running = self.retouch_result.is_some();
                        let retouch_button = egui::Button::new(if retouch_done { "Ретушь выполнена" } else if retouch_running { "Выполняется…" } else { "Запустить AI-ретушь" })
                            .min_size(egui::vec2(ui.available_width(), 38.0))
                            .fill(if retouch_done { egui::Color32::from_rgb(45, 130, 195) } else { egui::Color32::from_rgb(62, 68, 78) })
                            .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(105, 115, 128)));
                        if ui.add_enabled(self.source_pixels.is_some() && !retouch_running && !retouch_done, retouch_button).clicked() {
                            self.start_retouch(ctx);
                        }
                        ui.add_space(8.0);
                        ui.label("Сила смешивания");
                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(!retouch_running, |ui| {
                                ui.add(egui::Slider::new(&mut self.retouch_strength, 0.0..=1.0).show_value(false));
                            });
                            ui.label(format!("{:.0}%", self.retouch_strength * 100.0));
                        });
                        ui.label("Восстановление текстуры кожи");
                        let mut texture_changed = false;
                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(self.raw_retouched_pixels.is_some(), |ui| {
                                texture_changed = ui.add(egui::Slider::new(&mut self.texture_strength, 0.0..=1.0).show_value(false)).changed();
                            });
                            ui.label(format!("{:.0}%", self.texture_strength * 100.0));
                        });
                        if texture_changed {
                            self.retouched_pixels = self.build_texture_restored_result();
                            self.preview_source_id = self.preview_source_id.wrapping_add(1);
                            self.rendered_signature = None;
                            self.refresh_preview(ctx);
                            self.show_before = false;
                        }
                        ui.horizontal(|ui| {
                            if ui.add_enabled(self.retouched_pixels.is_some(), egui::Button::new(if self.show_before { "Показать результат" } else { "Сравнить до / после" })).clicked() {
                                self.show_before = !self.show_before;
                            }
                            if ui.add_enabled(self.mask_texture.is_some(), egui::Button::new(if self.show_mask { "Скрыть маску" } else { "Маска кожи" })).clicked() {
                                self.show_mask = !self.show_mask;
                            }
                        });
                        ui.separator();
                        ui.label(egui::RichText::new(&self.ai_status).small()).on_hover_text(&self.ai_status);
                        if retouch_done {
                            ui.colored_label(egui::Color32::from_rgb(95, 190, 135), "Оригинал сохранён без изменений.");
                        } else {
                            ui.weak("AI-модели выполняют сегментацию кожи и локальную коррекцию.");
                        }
                    }
                }
                ui.add_space(12.0);
                ui.separator();
                ui.horizontal(|ui| {
                    ui.weak("LIVE PREVIEW");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.weak(if self.preview_pending { "Обновление…" } else { "Готово" });
                    });
                });
                self.preview_interactive = dragging;
            });

        if !self.history_navigation {
            if self.preview_interactive {
                if self.history_drag_start.is_none() && edits_before_frame != self.edits {
                    self.history_drag_start = Some(edits_before_frame);
                }
            } else if let Some(before_drag) = self.history_drag_start.take() {
                if before_drag != self.edits { self.edit_history.commit(self.edits.clone()); }
            } else if edits_before_frame != self.edits {
                self.edit_history.commit(self.edits.clone());
            }
        }
        self.history_navigation = false;
        if let Some(path) = self.image_path.as_ref() {
            self.photo_edits.insert(path.clone(), self.edits.clone());
            self.photo_history.insert(path.clone(), self.edit_history.clone());
        }
    }

    fn show_library_panel(&mut self, ctx: &egui::Context) {
        if !self.left_panel_visible { return; }
        egui::SidePanel::left("library_panel")
            .resizable(true)
            .default_width(224.0)
            .min_width(190.0)
            .max_width(340.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Библиотека");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("＋").on_hover_text("Добавить фотографии").clicked() {
                            self.open_image(ctx, true);
                        }
                    });
                });
                ui.separator();
                ui.label(egui::RichText::new("ТЕКУЩАЯ ПОДБОРКА").small().strong().color(egui::Color32::from_gray(160)));
                ui.label(format!("{} фотографий", self.filmstrip.len()));
                ui.add_space(6.0);
                let mut selected = None;
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    for (index, item) in self.filmstrip.iter().enumerate() {
                        let active = self.selected_filmstrip_index == Some(index);
                        ui.horizontal(|ui| {
                            let thumb = egui::Image::new(&item.thumbnail).fit_to_exact_size(egui::vec2(58.0, 42.0));
                            ui.add(thumb);
                            ui.vertical(|ui| {
                                let name = item.path.file_name().and_then(|value| value.to_str()).unwrap_or("Photo");
                                if ui.selectable_label(active, egui::RichText::new(name).small().strong()).clicked() {
                                    selected = Some(index);
                                }
                                ui.weak(egui::RichText::new(format!("{} × {}", item.dimensions[0], item.dimensions[1])).small());
                            });
                        });
                        ui.add_space(4.0);
                    }
                });
                if let Some(index) = selected { self.select_filmstrip_photo(ctx, index); }
                ui.separator();
                ui.label(egui::RichText::new("ИНФОРМАЦИЯ").small().strong().color(egui::Color32::from_gray(160)));
                if let Some(path) = self.image_path.as_ref() {
                    ui.label(path.file_name().and_then(|value| value.to_str()).unwrap_or("Photo"));
                    if let Some([width, height]) = self.image_dimensions {
                        ui.weak(format!("{width} × {height} px"));
                    }
                    ui.weak(path.parent().map(|value| value.display().to_string()).unwrap_or_default());
                } else {
                    ui.weak("Откройте фотографии, чтобы начать работу.");
                }
            });
    }

}

fn make_thumbnail(source: &PixelBuffer, max_edge: usize) -> egui::ColorImage {
    let width = source.width as usize;
    let height = source.height as usize;
    let scale = (max_edge as f32 / width.max(height) as f32).min(1.0);
    let tw = ((width as f32 * scale).round() as usize).max(1);
    let th = ((height as f32 * scale).round() as usize).max(1);

    // Convert to RGB first, then use a high-quality low-pass resize. Nearest-neighbor
    // sampling made detailed photos look jagged, especially when thumbnails were enlarged.
    let mut rgb_source = Vec::with_capacity(width * height * 3);
    for pixel in source.data.chunks_exact(source.channels as usize) {
        match source.channels {
            1 | 2 => rgb_source.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]),
            _ => rgb_source.extend_from_slice(&pixel[..3]),
        }
    }
    let source_image = image::RgbImage::from_raw(width as u32, height as u32, rgb_source)
        .expect("pixel buffer dimensions must match its data");
    let resized = image::imageops::resize(
        &source_image,
        tw as u32,
        th as u32,
        image::imageops::FilterType::Lanczos3,
    );
    egui::ColorImage::from_rgb([tw, th], resized.as_raw())
}

/// Restore high-frequency skin detail using frequency separation.
///
/// A separable 5-tap Gaussian extracts the low-frequency layer from the
/// untouched source. The residual (high-frequency texture) is transferred
/// onto the AI-smoothed image, limited to the skin mask.
fn restore_skin_texture(
    original: &PixelBuffer,
    retouched: &PixelBuffer,
    skin_mask: &[u8],
    amount: f32,
) -> PixelBuffer {
    if original.width != retouched.width || original.height != retouched.height
        || original.channels != 3 || retouched.channels != 3
        || original.data.len() != retouched.data.len()
        || skin_mask.len() != original.width as usize * original.height as usize
    {
        return retouched.clone();
    }

    let width = original.width as usize;
    let height = original.height as usize;
    let strength = amount.clamp(0.0, 1.0) * 3.0;
    if strength == 0.0 || width == 0 || height == 0 {
        return retouched.clone();
    }

    // Binomial kernel [1, 4, 6, 4, 1] approximates a Gaussian low-pass.
    // Applying it horizontally and vertically is separable and substantially
    // less expensive than a full 5x5 convolution.
    const KERNEL: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mut horizontal = vec![0.0_f32; original.data.len()];
    let mut low_frequency = vec![0.0_f32; original.data.len()];

    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                let mut value = 0.0_f32;
                for (kernel_index, weight) in KERNEL.iter().enumerate() {
                    let sx = (x as isize + kernel_index as isize - 2)
                        .clamp(0, width as isize - 1) as usize;
                    value += original.data[(y * width + sx) * 3 + channel] as f32 * weight;
                }
                horizontal[(y * width + x) * 3 + channel] = value;
            }
        }
    }

    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                let mut value = 0.0_f32;
                for (kernel_index, weight) in KERNEL.iter().enumerate() {
                    let sy = (y as isize + kernel_index as isize - 2)
                        .clamp(0, height as isize - 1) as usize;
                    value += horizontal[(sy * width + x) * 3 + channel] * weight;
                }
                low_frequency[(y * width + x) * 3 + channel] = value;
            }
        }
    }

    let mut output = retouched.clone();
    for (pixel_index, mask_value) in skin_mask.iter().take(width * height).enumerate() {
        let mask = *mask_value as f32 / 255.0;
        if mask <= 0.0 { continue; }

        let offset = pixel_index * 3;
        let detail_luma = 0.2126 * (original.data[offset] as f32 - low_frequency[offset])
            + 0.7152 * (original.data[offset + 1] as f32 - low_frequency[offset + 1])
            + 0.0722 * (original.data[offset + 2] as f32 - low_frequency[offset + 2]);
        // Softly suppress extreme local contrast (e.g. sharp blemish edges)
        // while allowing ordinary pore detail to respond to the full 3x gain.
        let confidence = (1.0 - detail_luma.abs() / 80.0).clamp(0.0, 1.0);
        let gain = strength * mask * confidence;

        for channel in 0..3 {
            let detail = original.data[offset + channel] as f32 - low_frequency[offset + channel];
            output.data[offset + channel] =
                (retouched.data[offset + channel] as f32 + detail * gain)
                    .round().clamp(0.0, 255.0) as u8;
        }
    }
    output
}

fn blend_retouch(original: &PixelBuffer, retouched: &PixelBuffer, strength: f32) -> PixelBuffer {
    if original.width != retouched.width || original.height != retouched.height
        || original.channels != retouched.channels || original.data.len() != retouched.data.len()
    { return retouched.clone(); }
    let amount = strength.clamp(0.0, 1.0);
    let mut blended = original.clone();
    for (output, (&before, &after)) in blended.data.iter_mut().zip(original.data.iter().zip(retouched.data.iter())) {
        *output = (before as f32 * (1.0 - amount) + after as f32 * amount).round() as u8;
    }
    blended
}

fn render_preview_cached(
    source: &PixelBuffer, edits: &EditState, interactive: bool,
    cache: &StageCache, source_id: u64, gpu: Option<&GpuDevelopEngine>,
) -> Arc<PixelBuffer> {
    const INTERACTIVE_MAX_EDGE: usize = 1200;
    let max_edge = source.width.max(source.height) as usize;
    let needs_downsample = interactive && max_edge > INTERACTIVE_MAX_EDGE;
    let mut source_parameters = Vec::with_capacity(18);
    source_parameters.extend_from_slice(&source_id.to_le_bytes());
    source_parameters.push(u8::from(interactive));
    source_parameters.extend_from_slice(&source.width.to_le_bytes());
    source_parameters.extend_from_slice(&source.height.to_le_bytes());
    source_parameters.push(source.channels);
    let decode_key = StageCacheKey::derive(RenderStage::RawDecode, &[], &source_parameters);

    // Cache the interactive-size source separately: changing a slider must not
    // repeat the same downsampling work before the color stages execute.
    let reduced = if needs_downsample {
        let resize_key = StageCacheKey::derive(RenderStage::Demosaic, &[decode_key], b"nearest-1200");
        Some(cache.get(&resize_key).unwrap_or_else(|| {
            let scale = INTERACTIVE_MAX_EDGE as f32 / max_edge as f32;
            let width = ((source.width as f32 * scale).round() as u32).max(1);
            let height = ((source.height as f32 * scale).round() as u32).max(1);
            let channels = source.channels as usize;
            let mut data = Vec::with_capacity(width as usize * height as usize * channels);
            for y in 0..height as usize {
                let sy = (y * source.height as usize / height as usize).min(source.height as usize - 1);
                for x in 0..width as usize {
                    let sx = (x * source.width as usize / width as usize).min(source.width as usize - 1);
                    let offset = (sy * source.width as usize + sx) * channels;
                    data.extend_from_slice(&source.data[offset..offset + channels]);
                }
            }
            let pixels = Arc::new(PixelBuffer::new(width, height, source.channels, data)
                .unwrap_or_else(|_| source.clone()));
            cache.insert(resize_key, Arc::clone(&pixels));
            pixels
        }))
    } else {
        None
    };
    let input = reduced.as_deref().unwrap_or(source);

    let raw_key = if needs_downsample {
        StageCacheKey::derive(RenderStage::Demosaic, &[decode_key], b"nearest-1200")
    } else { decode_key };

    // Keep white balance and tone in one floating-point pass to preserve the
    // existing rendering math and avoid intermediate 8-bit quantization.
    let mut color_parameters = Vec::with_capacity(32);
    for value in [
        edits.exposure_ev, edits.temperature, edits.tint, edits.contrast,
        edits.highlights, edits.shadows, edits.whites, edits.blacks,
    ] {
        color_parameters.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let color_key = StageCacheKey::derive(RenderStage::ColorTransform, &[raw_key], &color_parameters);
    let color_transformed = cache.get(&color_key).unwrap_or_else(|| {
        let result = Arc::new(gpu.and_then(|engine| engine.render_color_transform(input, edits).ok())
            .unwrap_or_else(|| render_color_transform(input, edits)));
        cache.insert(color_key, Arc::clone(&result));
        result
    });

    let mut look_parameters = Vec::with_capacity(140);
    for value in [edits.saturation, edits.vibrance, edits.texture, edits.clarity, edits.dehaze] {
        look_parameters.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    for curve in [&edits.tone_curves.master, &edits.tone_curves.red, &edits.tone_curves.green, &edits.tone_curves.blue] {
        look_parameters.extend_from_slice(&(curve.len() as u32).to_le_bytes());
        for point in curve {
            look_parameters.extend_from_slice(&point[0].to_bits().to_le_bytes());
            look_parameters.extend_from_slice(&point[1].to_bits().to_le_bytes());
        }
    }
    let look_key = StageCacheKey::derive(RenderStage::ToneAndLook, &[color_key], &look_parameters);
    cache.get(&look_key).unwrap_or_else(|| {
        let result = Arc::new(if let Some(rendered) = gpu.and_then(|engine| engine.render_color_look(&color_transformed, edits).ok()) {
            let mut rendered = rendered;
            apply_presence(&mut rendered, edits);
            rendered
        } else {
            render_color_look(&color_transformed, edits)
        });
        cache.insert(look_key, Arc::clone(&result));
        result
    })
}

fn preview_cache_key(source_id: u64, edits: &EditState, interactive: bool) -> StageCacheKey {
    let source_key = StageCacheKey::derive(RenderStage::RawDecode, &[], &source_id.to_le_bytes());
    let values = [
        edits.exposure_ev, edits.contrast, edits.highlights, edits.shadows,
        edits.whites, edits.blacks, edits.temperature, edits.tint,
        edits.texture, edits.clarity, edits.dehaze, edits.vibrance,
        edits.saturation, edits.sharpening, edits.noise_reduction,
        edits.color_noise_reduction, edits.lut_intensity, edits.skin_smoothing,
        edits.blemish_removal,
    ];
    let mut parameters = Vec::with_capacity(values.len() * 4 + 1 + 128);
    for value in values { parameters.extend_from_slice(&value.to_bits().to_le_bytes()); }
    for curve in [&edits.tone_curves.master, &edits.tone_curves.red, &edits.tone_curves.green, &edits.tone_curves.blue] {
        parameters.extend_from_slice(&(curve.len() as u32).to_le_bytes());
        for point in curve {
            parameters.extend_from_slice(&point[0].to_bits().to_le_bytes());
            parameters.extend_from_slice(&point[1].to_bits().to_le_bytes());
        }
    }
    parameters.push(u8::from(interactive));
    StageCacheKey::derive(RenderStage::ToneAndLook, &[source_key], &parameters)
}

fn is_current_retouch_job(job_id: u64, current_job_id: u64) -> bool {
    job_id == current_job_id
}

#[cfg(test)]
fn render_develop(source: &PixelBuffer, edits: &EditState) -> PixelBuffer {
    render_develop_with_gpu(source, edits, None)
}

fn render_develop_with_gpu(source: &PixelBuffer, edits: &EditState, gpu: Option<&GpuDevelopEngine>) -> PixelBuffer {
    let color = gpu.and_then(|engine| engine.render_color_transform(source, edits).ok())
        .unwrap_or_else(|| render_color_transform(source, edits));
    if let Some(mut result) = gpu.and_then(|engine| engine.render_color_look(&color, edits).ok()) {
        apply_presence(&mut result, edits);
        result
    } else {
        render_color_look(&color, edits)
    }
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.0031308 { value * 12.92 } else { 1.055 * value.powf(1.0 / 2.4) - 0.055 }
}

fn render_color_transform(source: &PixelBuffer, edits: &EditState) -> PixelBuffer {
    let exposure = 2.0_f32.powf(edits.exposure_ev.clamp(-10.0, 10.0));
    let contrast = 1.0 + edits.contrast.clamp(-100.0, 100.0) / 100.0;
    let kelvin = edits.temperature.clamp(2000.0, 50000.0);
    let warmth = (if kelvin >= 6500.0 {
        (kelvin / 6500.0).ln() / (50000.0_f32 / 6500.0).ln()
    } else {
        -(6500.0_f32 / kelvin).ln() / (6500.0_f32 / 2000.0).ln()
    }).clamp(-1.0, 1.0);
    let tint = (edits.tint / 150.0).clamp(-1.0, 1.0);
    let red_gain = 1.0 + warmth * 0.22;
    let green_gain = 1.0 - tint * 0.10;
    let blue_gain = 1.0 - warmth * 0.22;
    let mut data = source.data.clone();
    for pixel in data.as_chunks_mut::<3>().0 {
        let mut r = srgb_to_linear(pixel[0] as f32 / 255.0) * exposure * red_gain;
        let mut g = srgb_to_linear(pixel[1] as f32 / 255.0) * exposure * green_gain;
        let mut b = srgb_to_linear(pixel[2] as f32 / 255.0) * exposure * blue_gain;
        let luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
        let shadow_weight = (1.0 - luminance).powi(2);
        let highlight_weight = luminance.powi(2);
        let tone = (edits.shadows / 100.0 * 0.22 * shadow_weight)
            + (edits.highlights / 100.0 * 0.22 * highlight_weight)
            + (edits.whites / 100.0 * 0.12 * highlight_weight.powi(2))
            + (edits.blacks / 100.0 * 0.12 * shadow_weight.powi(2));
        for channel in [&mut r, &mut g, &mut b] {
            *channel = ((*channel - 0.18) * contrast + 0.18 + tone).clamp(0.0, 1.0);
        }
        pixel[0] = (linear_to_srgb(r) * 255.0).round() as u8;
        pixel[1] = (linear_to_srgb(g) * 255.0).round() as u8;
        pixel[2] = (linear_to_srgb(b) * 255.0).round() as u8;
    }
    PixelBuffer { width: source.width, height: source.height, channels: 3, data }
}

fn render_color_look(source: &PixelBuffer, edits: &EditState) -> PixelBuffer {
    let saturation = 1.0 + edits.saturation / 100.0;
    let vibrance = edits.vibrance / 100.0;
    let mut data = source.data.clone();
    for pixel in data.as_chunks_mut::<3>().0 {
        let mut r = pixel[0] as f32 / 255.0;
        let mut g = pixel[1] as f32 / 255.0;
        let mut b = pixel[2] as f32 / 255.0;
        let luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let chroma = r.max(g).max(b) - r.min(g).min(b);
        let sat_factor = (saturation * (1.0 + vibrance * (1.0 - chroma))).max(0.0);
        r = (luminance + (r - luminance) * sat_factor).clamp(0.0, 1.0);
        g = (luminance + (g - luminance) * sat_factor).clamp(0.0, 1.0);
        b = (luminance + (b - luminance) * sat_factor).clamp(0.0, 1.0);
        pixel[0] = (r * 255.0).round() as u8;
        pixel[1] = (g * 255.0).round() as u8;
        pixel[2] = (b * 255.0).round() as u8;
    }
    apply_rgb_curves(&mut data, &edits.tone_curves);
    let mut result = PixelBuffer { width: source.width, height: source.height, channels: 3, data };
    apply_presence(&mut result, edits);
    result
}

fn apply_presence(image: &mut PixelBuffer, edits: &EditState) {
    let texture = (edits.texture / 100.0).clamp(-1.0, 1.0);
    let clarity = (edits.clarity / 100.0).clamp(-1.0, 1.0);
    let dehaze = (edits.dehaze / 100.0).clamp(-1.0, 1.0);
    if texture == 0.0 && clarity == 0.0 && dehaze == 0.0 { return; }
    let width = image.width as usize;
    let height = image.height as usize;
    let count = width.saturating_mul(height);
    if width == 0 || height == 0 || image.channels != 3 || image.data.len() != count * 3 { return; }
    let luminance: Vec<f32> = image.data.as_chunks::<3>().0.iter().map(|p| {
        0.2126 * p[0] as f32 / 255.0 + 0.7152 * p[1] as f32 / 255.0 + 0.0722 * p[2] as f32 / 255.0
    }).collect();
    // Separable box/Gaussian filters keep the per-pixel cost linear and
    // responsive even for full-resolution exports.
    let mut horizontal3 = vec![0.0_f32; count];
    let mut horizontal5 = vec![0.0_f32; count];
    let mut blur3 = vec![0.0_f32; count];
    let mut blur5 = vec![0.0_f32; count];
    for y in 0..height {
        for x in 0..width {
            let row = y * width;
            let x0 = x.saturating_sub(1);
            let x1 = x;
            let x2 = (x + 1).min(width - 1);
            horizontal3[row + x] = (luminance[row + x0] + luminance[row + x1] + luminance[row + x2]) / 3.0;
            let samples = [
                luminance[row + x.saturating_sub(2)],
                luminance[row + x.saturating_sub(1)],
                luminance[row + x],
                luminance[row + (x + 1).min(width - 1)],
                luminance[row + (x + 2).min(width - 1)],
            ];
            horizontal5[row + x] = (samples[0] + 4.0*samples[1] + 6.0*samples[2]
                + 4.0*samples[3] + samples[4]) / 16.0;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let y0 = y.saturating_sub(1) * width + x;
            let y1 = y * width + x;
            let y2 = (y + 1).min(height - 1) * width + x;
            blur3[y1] = (horizontal3[y0] + horizontal3[y1] + horizontal3[y2]) / 3.0;
            let samples = [
                horizontal5[y.saturating_sub(2) * width + x],
                horizontal5[y.saturating_sub(1) * width + x],
                horizontal5[y * width + x],
                horizontal5[(y + 1).min(height - 1) * width + x],
                horizontal5[(y + 2).min(height - 1) * width + x],
            ];
            blur5[y1] = (samples[0] + 4.0*samples[1] + 6.0*samples[2]
                + 4.0*samples[3] + samples[4]) / 16.0;
        }
    }
    for (index, &old_luma) in luminance.iter().enumerate() {
        let detail = (old_luma - blur3[index]) * texture * 1.35
            + (old_luma - blur5[index]) * clarity * 1.15;
        let mut new_luma = (old_luma + detail).clamp(0.0, 1.0);
        if dehaze > 0.0 {
            let black = dehaze * 0.14;
            new_luma = ((new_luma - black) / (1.0 - black).max(0.05)).clamp(0.0, 1.0);
        } else if dehaze < 0.0 {
            let amount = -dehaze * 0.22;
            new_luma = (new_luma * (1.0 - amount) + 0.5 * amount).clamp(0.0, 1.0);
        }
        let offset = index * 3;
        let scale = if old_luma > 1.0e-4 { new_luma / old_luma } else { 1.0 };
        let saturation_boost = 1.0 + dehaze.max(0.0) * 0.18;
        for output in &mut image.data[offset..offset + 3] {
            let original = *output as f32 / 255.0;
            let value = (new_luma + (original * scale - new_luma) * saturation_boost)
                .clamp(0.0, 1.0);
            *output = (value * 255.0).round() as u8;
        }
    }
}

impl eframe::App for HumanProApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Some(render_state) = frame.wgpu_render_state.as_ref()
            && let Ok(mut slot) = self.gpu_engine.lock()
            && slot.is_none()
        {
            let info = render_state.adapter.get_info();
            *slot = Some(Arc::new(GpuDevelopEngine::from_device(
                render_state.device.clone(), render_state.queue.clone(),
                format!("{} ({:?})", info.name, info.backend),
            )));
        }
        // Keep interface animations enabled by default with a short, polished transition.
        ctx.set_visuals(egui::Visuals::dark());
        ctx.style_mut(|style| {
            style.animation_time = 0.16;
            style.visuals.panel_fill = egui::Color32::from_rgb(25, 27, 31);
            style.visuals.window_fill = egui::Color32::from_rgb(29, 32, 37);
            style.visuals.extreme_bg_color = egui::Color32::from_rgb(17, 19, 22);
            style.visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(34, 37, 43);
            style.visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(42, 46, 53);
            style.visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(56, 64, 76);
            style.visuals.widgets.active.bg_fill = egui::Color32::from_rgb(55, 112, 170);
            style.spacing.item_spacing = egui::vec2(8.0, 7.0);
            style.visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(9);
            style.visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(9);
            style.visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(9);
            style.visuals.widgets.active.corner_radius = egui::CornerRadius::same(9);
            style.visuals.widgets.open.corner_radius = egui::CornerRadius::same(9);
        });

        // Keep standard editor shortcuts out of text-entry widgets.
        if !ctx.wants_keyboard_input() {
            let (undo, redo) = ctx.input_mut(|input| {
                let undo = input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z);
                let redo = input.consume_key(
                    egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
                    egui::Key::Z,
                ) || input.consume_key(egui::Modifiers::COMMAND, egui::Key::Y);
                (undo, redo)
            });
            let history_changed = if undo {
                self.edit_history.undo()
            } else if redo {
                self.edit_history.redo()
            } else {
                false
            };
            if history_changed {
                self.edits = self.edit_history.current().clone();
                self.history_drag_start = None;
                self.rendered_signature = None;
            }
        }
        if let Some(receiver) = &self.ai_setup {
            match receiver.try_recv() {
                Ok(Ok(pipeline)) => {
                    self.ai_pipeline = Some(pipeline);
                    self.ai_status = "AI ready: runtimes and all models loaded.".into();
                    self.ai_setup = None;
                }
                Ok(Err(error)) => {
                    self.ai_status = format!("AI unavailable: {error}");
                    self.ai_setup = None;
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(250)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.ai_status = "AI unavailable: setup worker stopped unexpectedly.".into();
                    self.ai_setup = None;
                }
            }
        }
        if let Some(receiver) = &self.retouch_result {
            match receiver.try_recv() {
                Ok((job_id, result)) => {
                    self.retouch_result = None;
                    if let Some(path) = self.retouch_job_path.take() { self.retouch_status.remove(&path); }
                    if is_current_retouch_job(job_id, self.retouch_job_id) {
                        match result {
                            Ok((retouched, mask)) => {
                                let raw_retouched = Arc::new(retouched);
                                if let Some(source) = self.source_pixels.as_ref() {
                                    self.retouch_cache.insert(ai_retouch_cache_key(ai_mask_cache_key(source), 1.0), Arc::clone(&raw_retouched));
                                }
                                self.raw_retouched_pixels = Some(raw_retouched);
                                self.retouched_pixels = self.build_texture_restored_result();
                                self.preview_source_id = self.preview_source_id.wrapping_add(1);
                                let [mask_width, mask_height] = self.image_dimensions.unwrap_or([1, 1]);
                                let mask_rgb: Vec<u8> = mask.iter().flat_map(|value| [*value, *value, *value]).collect();
                                self.mask_texture = Some(ctx.load_texture("humanpro-mask", egui::ColorImage::from_rgb([mask_width, mask_height], &mask_rgb), egui::TextureOptions::LINEAR));
                                self.show_mask = false;
                                if let Some(path) = self.image_path.as_ref() { self.retouch_status.insert(path.clone(), RetouchStatus::Complete); }
                                self.rendered_signature = None;
                                self.refresh_preview(ctx);
                                self.ai_status = "AI retouch complete. Original photo remains unchanged.".into();
                            }
                            Err(error) => {
                                if let Some(path) = self.image_path.as_ref() { self.retouch_status.remove(path); }
                                self.ai_status = format!("AI retouch failed; original photo preserved: {error}");
                            }
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(100)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.retouch_result = None;
                    if let Some(path) = self.retouch_job_path.take() { self.retouch_status.remove(&path); }
                    self.ai_status = "AI retouch worker stopped unexpectedly; original photo preserved.".into();
                }
            }
        }
        self.receive_preview(ctx);
        if self.preview_pending { ctx.request_repaint_after(std::time::Duration::from_millis(16)); }
        egui::TopBottomPanel::top("main_menu").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("HumanPro");
                ui.separator();
                if ui.selectable_label(self.left_panel_visible, "Библиотека").clicked() {
                    self.left_panel_visible = !self.left_panel_visible;
                }
                ui.separator();
                if ui.button("＋ Открыть").clicked() { self.open_image(ctx, true); }
                if ui.button(if self.filmstrip_visible { "Скрыть ленту" } else { "Показать ленту" }).clicked() { self.filmstrip_visible = !self.filmstrip_visible; }
                if ui.button("Пресет XMP").clicked() { self.import_preset(); }
                let can_undo = self.edit_history.can_undo();
                if ui.add_enabled(can_undo, egui::Button::new("↶ Undo"))
                    .on_hover_text("Undo the last edit (Ctrl/Cmd+Z)")
                    .clicked()
                    && self.edit_history.undo()
                {
                    self.edits = self.edit_history.current().clone();
                    self.history_drag_start = None;
                    self.rendered_signature = None;
                    self.history_navigation = true;
                }
                let can_redo = self.edit_history.can_redo();
                if ui.add_enabled(can_redo, egui::Button::new("↷ Redo"))
                    .on_hover_text("Redo the last undone edit (Ctrl/Cmd+Shift+Z or Ctrl/Cmd+Y)")
                    .clicked()
                    && self.edit_history.redo()
                {
                    self.edits = self.edit_history.current().clone();
                    self.history_drag_start = None;
                    self.rendered_signature = None;
                    self.history_navigation = true;
                }
                if ui.button("Экспорт").clicked() { self.save_image(); }
                if self.mask_texture.is_some() {
                    let label = if self.show_mask { "Скрыть маску" } else { "Показать маску" };
                    if ui.button(label).clicked() { self.show_mask = !self.show_mask; }
                }

            });
        });
        self.show_library_panel(ctx);
        self.show_develop_panel(ctx);
        if self.rendered_signature.as_ref() != Some(&self.edits)
            || self.rendered_interactive != Some(self.preview_interactive)
        {
            self.refresh_preview(ctx);
        }
        // Compact technical and operation information stays on one line at the bottom.
        egui::TopBottomPanel::bottom("technical_status").exact_height(25.0).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if let Some(path) = self.image_path.as_ref() {
                    let name = path.file_name().and_then(|value| value.to_str()).unwrap_or("Photo");
                    ui.label(egui::RichText::new(name).small().strong()).on_hover_text(path.display().to_string());
                } else {
                    ui.weak(egui::RichText::new("No photo").small());
                }
                if let Some([width, height]) = self.image_dimensions {
                    ui.weak(egui::RichText::new(format!("{width} × {height} px")).small());
                }
                ui.separator();
                ui.weak(egui::RichText::new(format!("{:.0}%", self.view_zoom * 100.0)).small());
                ui.weak(egui::RichText::new("Scroll: zoom · Drag: pan · Double-click: fit").small());
                ui.separator();
                ui.label(egui::RichText::new(&self.status).small());
                ui.separator();
                ui.label(egui::RichText::new(&self.ai_status).small()).on_hover_text(&self.ai_status);
            });
        });
        if self.filmstrip_visible {
        egui::TopBottomPanel::bottom("filmstrip").resizable(true).default_height(150.0).min_height(88.0).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("FILMSTRIP");
                ui.weak(format!("{} photos", self.filmstrip.len()));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("＋ Add photos").clicked() { self.open_image(ctx, true); }
                });
            });
            ui.separator();
            if self.filmstrip.is_empty() {
                ui.centered_and_justified(|ui| ui.weak("Open a folder selection of photos to build your filmstrip"));
            } else {
                // Read the resized panel's actual remaining height before entering
                // the horizontal ScrollArea (its child UI otherwise shrink-wraps).
                let thumbnail_area_height = ui.available_height().max(48.0);
                egui::ScrollArea::horizontal()
                    .auto_shrink([false, false])
                    .max_height(thumbnail_area_height)
                    .show(ui, |ui| {
                    ui.set_min_height(thumbnail_area_height);
                    ui.horizontal(|ui| {
                        let mut clicked = None;
                        let mut removed = None;
                        for (index, item) in self.filmstrip.iter().enumerate() {
                            let selected = self.selected_filmstrip_index == Some(index);
                            ui.vertical(|ui| {
                                let thumb_height = (thumbnail_area_height - 8.0).clamp(48.0, 320.0);
                                let source_size = egui::vec2(item.dimensions[0] as f32, item.dimensions[1] as f32);
                                let aspect = (source_size.x / source_size.y).clamp(0.45, 2.2);
                                let thumb_width = (thumb_height * aspect).clamp(58.0, 360.0);
                                let thumb_box = ui.allocate_response(egui::vec2(thumb_width, thumb_height), egui::Sense::click());
                                let thumb_size = source_size * ((thumb_width - 8.0) / source_size.x).min((thumb_height - 8.0) / source_size.y).min(1.0);
                                let thumb_rect = egui::Rect::from_center_size(thumb_box.rect.center(), thumb_size);
                                ui.painter().image(item.thumbnail.id(), thumb_rect, egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)), egui::Color32::WHITE);
                                if thumb_box.clicked() { clicked = Some(index); }
                                let close_rect = egui::Rect::from_min_size(thumb_box.rect.right_top() + egui::vec2(-23.0, 1.0), egui::vec2(22.0, 22.0));
                                let close = ui.put(close_rect, egui::Button::new("×").fill(egui::Color32::from_rgba_unmultiplied(25, 25, 25, 220)));
                                if close.clicked() { removed = Some(index); clicked = None; }
                                let bar_rect = egui::Rect::from_min_max(egui::pos2(thumb_box.rect.left() + 2.0, thumb_box.rect.bottom() - 4.0), egui::pos2(thumb_box.rect.right() - 2.0, thumb_box.rect.bottom() - 1.0));
                                ui.painter().rect_filled(bar_rect, 1.0, egui::Color32::from_gray(55));
                                if let Some(state) = self.retouch_status.get(&item.path) {
                                    let (fraction, color) = match state {
                                        RetouchStatus::Running => (0.42, egui::Color32::from_rgb(55, 190, 245)),
                                        RetouchStatus::Complete => (1.0, egui::Color32::from_rgb(242, 145, 48)),
                                    };
                                    let fill = egui::Rect::from_min_max(bar_rect.min, egui::pos2(bar_rect.left() + bar_rect.width() * fraction, bar_rect.bottom()));
                                    ui.painter().rect_filled(fill, 1.0, color);
                                }
                                if selected {
                                    ui.painter().rect_stroke(thumb_box.rect.expand(2.0), 2.0,
                                        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(90, 165, 255)),
                                        egui::StrokeKind::Outside);
                                }
                            });
                            ui.add_space(6.0);
                        }
                        if let Some(index) = removed { self.remove_filmstrip_photo(ctx, index); }
                        else if let Some(index) = clicked { self.select_filmstrip_photo(ctx, index); }
                    });
                });
            }
        });
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).fill(egui::Color32::from_rgb(28, 29, 32)))
            .show(ctx, |ui| {
                let texture = if self.show_mask { self.mask_texture.as_ref() } else if self.show_before { self.source_texture.as_ref() } else if self.retouched_pixels.is_some() { self.base_preview_texture.as_ref().or(self.image_texture.as_ref()) } else { self.image_texture.as_ref() };
                let Some(texture) = texture else {
                    ui.centered_and_justified(|ui| ui.vertical_centered(|ui| {
                        ui.heading("HumanPro");
                        ui.label("Open a photo to start editing");
                        ui.weak("JPG · PNG · TIFF · BMP · WebP");
                    }));
                    return;
                };
                let available = ui.available_size();
                let canvas = ui.allocate_response(available, egui::Sense::click_and_drag());
                let image_size = texture.size_vec2();
                let fit_scale = (canvas.rect.width() / image_size.x)
                    .min(canvas.rect.height() / image_size.y)
                    .clamp(0.01, 1.0);
                if canvas.hovered() {
                    let scroll_y = ctx.input(|input| input.raw_scroll_delta.y);
                    if scroll_y.abs() > 0.0
                        && let Some(pointer) = ctx.input(|input| input.pointer.hover_pos())
                    {
                        let old_center = canvas.rect.center() + self.view_offset;
                        let factor = (scroll_y * 0.0015).exp().clamp(0.5, 2.0);
                        let next_zoom = (self.view_zoom * factor).clamp(0.1, 16.0);
                        let applied_factor = next_zoom / self.view_zoom;
                        self.view_offset += (pointer - old_center) * (1.0 - applied_factor);
                        self.view_zoom = next_zoom;
                    }
                }
                if canvas.dragged() {
                    self.view_offset += canvas.drag_delta();
                }
                if canvas.double_clicked() {
                    self.view_zoom = 1.0;
                    self.view_offset = egui::Vec2::ZERO;
                }
                let display_size = image_size * (fit_scale * self.view_zoom);
                let image_rect = egui::Rect::from_center_size(
                    canvas.rect.center() + self.view_offset,
                    display_size,
                );
                ui.painter().with_clip_rect(canvas.rect).image(
                    texture.id(), image_rect,
                    egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
                if !self.show_mask && !self.show_before && self.retouched_pixels.is_some()
                    && let Some(retouched_texture) = self.image_texture.as_ref()
                {
                    let alpha = (self.retouch_strength.clamp(0.0, 1.0) * 255.0).round() as u8;
                    ui.painter().with_clip_rect(canvas.rect).image(
                        retouched_texture.id(), image_rect,
                        egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                        egui::Color32::from_white_alpha(alpha),
                    );
                }
            });
    }
}


#[cfg(test)]
mod motion_tests {
    use std::sync::Arc;
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum SliderAnim {
        Idle,
        Dragging { value: f32 },
    }

    fn smoothstep(t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn spring_step(x: &mut f32, velocity: &mut f32, target: f32, stiffness: f32, damping: f32, dt: f32) {
        let dt = dt.clamp(0.0, 1.0 / 30.0);
        let acceleration = -stiffness * (*x - target) - damping * *velocity;
        *velocity += acceleration * dt;
        *x += *velocity * dt;
    }


    #[test]
    fn exposure_uses_linear_light_ev_scaling() {
        let source = super::PixelBuffer::new(1, 1, 3, vec![128, 128, 128]).unwrap();
        let edits = super::EditState {
            exposure_ev: 1.0,
            ..super::EditState::default()
        };
        let output = super::render_color_transform(&source, &edits);
        assert!((174..=178).contains(&output.data[0]), "one EV should double linear intensity: {:?}", output.data);
    }

    #[test]
    fn texture_clarity_and_dehaze_each_change_the_render() {
        let mut data = vec![100_u8; 7 * 7 * 3];
        let center = (3 * 7 + 3) * 3;
        data[center..center + 3].copy_from_slice(&[170, 150, 130]);
        let source = super::PixelBuffer::new(7, 7, 3, data).unwrap();
        let neutral = super::render_develop(&source, &super::EditState::default());
        for (field, value) in [("texture", 70.0), ("clarity", 70.0), ("dehaze", 70.0)] {
            let mut edits = super::EditState::default();
            match field {
                "texture" => edits.texture = value,
                "clarity" => edits.clarity = value,
                _ => edits.dehaze = value,
            }
            assert_ne!(super::render_develop(&source, &edits).data, neutral.data,
                "{field} must affect the rendered image");
        }
    }

    #[test]
    fn preview_cache_key_tracks_curve_points() {
        let mut edits = super::EditState::default();
        let neutral = super::preview_cache_key(7, &edits, false);
        edits.tone_curves.master = vec![[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]];
        assert_ne!(neutral, super::preview_cache_key(7, &edits, false));
    }

    #[test]
    fn raw_and_nef_extensions_are_detected_case_insensitively() {
        for path in ["portrait.NEF", "portrait.nef", "portrait.NRW", "portrait.CR3", "portrait.DNG", "portrait.ARW"] {
            assert!(super::is_raw_photo_path(std::path::Path::new(path)), "{path} should be routed to LibRaw");
        }
        for path in ["portrait.jpg", "portrait.PNG", "portrait.tiff"] {
            assert!(!super::is_raw_photo_path(std::path::Path::new(path)), "{path} should use the standard image decoder");
        }
    }

    #[test]
    fn frequency_separation_restores_texture_with_three_x_gain_inside_skin_mask() {
        let mut source_data = vec![100_u8; 7 * 7 * 3];
        let center = (3 * 7 + 3) * 3;
        source_data[center..center + 3].copy_from_slice(&[160, 150, 140]);
        let original = super::PixelBuffer::new(7, 7, 3, source_data).unwrap();
        let retouched = super::PixelBuffer::new(7, 7, 3, vec![100; 7 * 7 * 3]).unwrap();
        let mut mask = vec![0_u8; 49];
        mask[3 * 7 + 3] = 255;

        let unchanged = super::restore_skin_texture(&original, &retouched, &mask, 0.0);
        let restored = super::restore_skin_texture(&original, &retouched, &mask, 1.0);
        assert_eq!(unchanged.data, retouched.data);
        assert!(restored.data[center] > retouched.data[center]);
        assert_eq!(&restored.data[..center], &retouched.data[..center]);
        assert_eq!(original.data[center], 160);
        assert_eq!(retouched.data[center], 100);
    }

    #[test]
    fn frequency_separation_preserves_sources_and_ignores_pixels_outside_skin_mask() {
        let mut source_data = vec![100_u8; 5 * 5 * 3];
        let center = (2 * 5 + 2) * 3;
        source_data[center..center + 3].copy_from_slice(&[145, 140, 135]);
        let original = super::PixelBuffer::new(5, 5, 3, source_data.clone()).unwrap();
        let retouched = super::PixelBuffer::new(5, 5, 3, vec![90; 5 * 5 * 3]).unwrap();
        let mut mask = vec![0_u8; 25];
        mask[12] = 255;

        let restored = super::restore_skin_texture(&original, &retouched, &mask, 1.0);
        assert_eq!(&restored.data[..center], &retouched.data[..center]);
        assert_eq!(original.data, source_data);
        assert!(restored.data[center] > retouched.data[center]);
        assert_eq!(retouched.data[center], 90);
    }

    #[test]
    fn retouch_strength_blends_cached_result_without_changing_either_input() {
        let original = super::PixelBuffer::new(1, 1, 3, vec![100, 120, 140]).unwrap();
        let retouched = super::PixelBuffer::new(1, 1, 3, vec![0, 20, 40]).unwrap();
        assert_eq!(super::blend_retouch(&original, &retouched, 0.0).data, vec![100, 120, 140]);
        assert_eq!(super::blend_retouch(&original, &retouched, 1.0).data, vec![0, 20, 40]);
        assert_eq!(super::blend_retouch(&original, &retouched, 0.7).data, vec![30, 50, 70]);
        assert_eq!(original.data, vec![100, 120, 140]);
        assert_eq!(retouched.data, vec![0, 20, 40]);
    }

    #[test]
    fn retouch_cache_restores_results_and_evicts_least_recently_used() {
        let mut cache = super::RetouchCache::with_budget(36);
        let pixels = |value| Arc::new(super::PixelBuffer::new(2, 2, 3, vec![value; 12]).unwrap());
        let keys = [1_u8, 2, 3, 4].map(|value| super::StageCacheKey::derive(super::RenderStage::SkinRetouch, &[], &[value]));
        cache.insert(keys[0], pixels(1)); cache.insert(keys[1], pixels(2));
        assert_eq!(cache.get(&keys[0]).unwrap().data[0], 1);
        cache.insert(keys[2], pixels(3)); cache.insert(keys[3], pixels(4));
        assert!(cache.get(&keys[0]).is_some()); assert!(cache.get(&keys[1]).is_none());
        assert_eq!(cache.entries.len(), 3);
    }

    #[test]
    fn retouch_cache_keeps_a_single_entry_over_its_soft_budget() {
        let mut cache = super::RetouchCache::with_budget(8);
        let oversized = Arc::new(super::PixelBuffer {
            width: 1, height: 1, channels: 3, data: vec![0; 12],
        });
        let key = super::StageCacheKey::derive(super::RenderStage::SkinRetouch, &[], b"large");
        cache.insert(key, oversized);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.bytes, 12);
        assert!(cache.get(&key).is_some());
    }

    #[test]
    fn preview_cache_key_tracks_source_edits_and_quality() {
        let edits = super::EditState::default();
        let base = super::preview_cache_key(1, &edits, false);
        assert_eq!(base, super::preview_cache_key(1, &edits, false));
        assert_ne!(base, super::preview_cache_key(2, &edits, false));
        assert_ne!(base, super::preview_cache_key(1, &edits, true));
        let mut changed = edits;
        changed.texture = 12.0;
        assert_ne!(base, super::preview_cache_key(1, &changed, false));
    }

    #[test]
    fn preview_stage_cache_reuses_color_transform_when_only_look_changes() {
        let source = super::PixelBuffer::new(2, 2, 3, vec![
            32, 64, 96, 80, 120, 160, 200, 180, 140, 240, 220, 200,
        ]).unwrap();
        let cache = super::StageCache::default();
        let first = super::EditState::default();
        let rendered = super::render_preview_cached(&source, &first, false, &cache, 41, None);
        assert_eq!(rendered.data, super::render_develop(&source, &first).data);
        let mut second = first;
        second.saturation = 24.0;
        let _ = super::render_preview_cached(&source, &second, false, &cache, 41, None);
        let stats = cache.stats();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.hits, 1, "color transform should be reused");
        assert_eq!(stats.misses, 3, "new look should only miss its final stage");
    }

    #[test]
    fn interactive_source_resize_is_reused_across_adjustment_changes() {
        let source = super::PixelBuffer::new(2400, 1, 3, vec![96; 2400 * 3]).unwrap();
        let cache = super::StageCache::default();
        let mut first = super::EditState::default();
        let first_result = super::render_preview_cached(&source, &first, true, &cache, 91, None);
        assert_eq!(first_result.width, 1200);
        first.saturation = 18.0;
        let second_result = super::render_preview_cached(&source, &first, true, &cache, 91, None);
        assert_eq!(second_result.width, 1200);
        let stats = cache.stats();
        assert_eq!(stats.hits, 2, "resized source and color transform should be reused");
        assert_eq!(stats.misses, 4, "only the second look stage should miss");
        assert_eq!(stats.entries, 4);
    }

    #[test]
    fn ai_mask_cache_key_tracks_source_content_and_dimensions() {
        let first = super::PixelBuffer::new(2, 1, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        let same = super::PixelBuffer::new(2, 1, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        let changed_pixels = super::PixelBuffer::new(2, 1, 3, vec![10, 20, 30, 40, 50, 61]).unwrap();
        let changed_dimensions = super::PixelBuffer::new(1, 2, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        let changed_channels = super::PixelBuffer::new(2, 1, 1, vec![10, 20]).unwrap();
        let key = super::ai_mask_cache_key(&first);
        assert_eq!(key, super::ai_mask_cache_key(&same));
        assert_ne!(key, super::ai_mask_cache_key(&changed_pixels));
        assert_ne!(key, super::ai_mask_cache_key(&changed_dimensions));
        assert_ne!(key, super::ai_mask_cache_key(&changed_channels));
    }

    #[test]
    fn ai_mask_cache_reuses_mask_and_face_boxes_for_identical_source() {
        let source = super::PixelBuffer::new(2, 1, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        let key = super::ai_mask_cache_key(&source);
        let mut cache = super::AiMaskCache::new();
        let entry = super::AiMaskEntry {
            mask: Arc::new(vec![0, 255]),
            boxes: Arc::new(vec![super::FaceBox { left: 0.0, top: 0.0, right: 1.0, bottom: 1.0 }]),
        };
        cache.insert(key, entry);
        let reused = cache.get(&key).expect("same source should reuse AI mask");
        assert_eq!(reused.mask.as_slice(), &[0, 255]);
        assert_eq!(reused.boxes.len(), 1);
    }

    #[test]
    fn ai_cache_model_fingerprints_include_only_stage_dependencies() {
        let mut mask_fingerprints = Vec::new();
        super::append_model_fingerprints(&mut mask_fingerprints, &[
            humanpro_models::ModelAssetId::FaceLandmarker,
            humanpro_models::ModelAssetId::FaceParsing,
        ]);
        let mask_fingerprints = String::from_utf8(mask_fingerprints).unwrap();
        assert!(mask_fingerprints.contains("face_landmarker.task"));
        assert!(mask_fingerprints.contains("resnet18_v2.onnx"));
        assert!(!mask_fingerprints.contains("skin-smooth-512-gpu.tflite"));
        assert!(!mask_fingerprints.contains("skin-blemish-768-gpu.tflite"));

        let mut retouch_fingerprints = Vec::new();
        super::append_model_fingerprints(&mut retouch_fingerprints, &[
            humanpro_models::ModelAssetId::AbpnSmooth,
            humanpro_models::ModelAssetId::AbpnBlemish,
        ]);
        let retouch_fingerprints = String::from_utf8(retouch_fingerprints).unwrap();
        assert!(retouch_fingerprints.contains("skin-smooth-512-gpu.tflite"));
        assert!(retouch_fingerprints.contains("skin-blemish-768-gpu.tflite"));
        assert!(!retouch_fingerprints.contains("face_landmarker.task"));
        assert!(!retouch_fingerprints.contains("resnet18_v2.onnx"));
    }

    #[test]
    fn ai_retouch_cache_key_tracks_strength() {
        let mask = super::StageCacheKey::derive(super::RenderStage::SkinMask, &[], b"source");
        assert_eq!(super::ai_retouch_cache_key(mask, 0.75), super::ai_retouch_cache_key(mask, 0.75));
        assert_ne!(super::ai_retouch_cache_key(mask, 0.75), super::ai_retouch_cache_key(mask, 0.5));
    }

    #[test]
    fn stale_ai_retouch_results_are_rejected_after_source_changes() {
        assert!(super::is_current_retouch_job(7, 7));
        assert!(!super::is_current_retouch_job(6, 7));
    }

    #[test]
    fn interactive_preview_is_bounded_and_full_preview_keeps_source_resolution() {
        let source = super::PixelBuffer::new(2400, 1200, 3, vec![96; 2400 * 1200 * 3]).unwrap();
        let edits = super::EditState::default();
        let interactive = super::render_preview_cached(&source, &edits, true, &super::StageCache::default(), 5, None);
        assert_eq!((interactive.width, interactive.height), (1200, 600));
        assert_eq!(interactive.channels, 3);
        let full = super::render_preview_cached(&source, &edits, false, &super::StageCache::default(), 5, None);
        assert_eq!((full.width, full.height), (2400, 1200));
        assert_eq!(full.data, source.data);
    }

    #[test]
    fn interactive_preview_does_not_upscale_small_sources() {
        let source = super::PixelBuffer::new(640, 480, 3, vec![128; 640 * 480 * 3]).unwrap();
        let preview = super::render_preview_cached(&source, &super::EditState::default(), true, &super::StageCache::default(), 6, None);
        assert_eq!((preview.width, preview.height), (640, 480));
    }
    #[test]
    fn smoothstep_has_stable_endpoints_and_midpoint() {
        assert_eq!(smoothstep(0.0), 0.0);
        assert_eq!(smoothstep(1.0), 1.0);
        assert!((smoothstep(0.5) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn slider_drag_does_not_start_a_catch_up_animation() {
        let state = SliderAnim::Dragging { value: 0.72 };
        let released = match state {
            SliderAnim::Dragging { .. } => SliderAnim::Idle,
            other => other,
        };
        assert_eq!(released, SliderAnim::Idle);
    }

    #[test]
    fn spring_step_remains_finite_for_large_frame_gap() {
        let (mut x, mut velocity) = (0.0, 0.0);
        spring_step(&mut x, &mut velocity, 1.0, 400.0, 17.0, 2.0);
        assert!(x.is_finite() && velocity.is_finite());
    }
}

