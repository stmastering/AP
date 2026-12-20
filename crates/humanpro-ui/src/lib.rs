//! Native photo editor shell with image preview and non-destructive controls.
use eframe::egui;
use humanpro_core::{EditState, LightroomPreset, import_lightroom_xmp};
use humanpro_imaging::decode_path;
use std::path::PathBuf;

pub struct HumanProApp {
    status: String,
    edits: EditState,
    preset_name: Option<String>,
    image_path: Option<PathBuf>,
    image_texture: Option<egui::TextureHandle>,
    image_dimensions: Option<[usize; 2]>,
}

impl Default for HumanProApp {
    fn default() -> Self {
        Self {
            status: "Open a photo to begin editing.".into(),
            edits: EditState::default(),
            preset_name: None,
            image_path: None,
            image_texture: None,
            image_dimensions: None,
        }
    }
}

impl HumanProApp {
    fn open_image(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Images", &["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"])
            .pick_file() else { return; };
        match decode_path(&path) {
            Ok(decoded) => {
                let size = [decoded.pixels.width as usize, decoded.pixels.height as usize];
                let color_image = egui::ColorImage::from_rgb(size, &decoded.pixels.data);
                let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("photo");
                self.image_texture = Some(ctx.load_texture(
                    format!("photo-{}", path.display()),
                    color_image,
                    egui::TextureOptions::LINEAR,
                ));
                self.image_dimensions = Some(size);
                self.image_path = Some(path);
                self.status = format!("{name} · {} × {}", size[0], size[1]);
            }
            Err(error) => self.status = format!("Could not open image: {error}"),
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
                self.status = format!("Imported preset: {name}");
            }
            Err(error) => self.status = format!("Preset import failed: {error}"),
        }
    }

    /// Slider with numeric entry, fine adjustment and double-click reset.
    fn adjustment_slider(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f32,
        range: std::ops::RangeInclusive<f32>,
        default: f32,
        step: f64,
    ) {
        let min = *range.start();
        let max = *range.end();
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add_space(4.0);
            let response = ui.add(
                egui::Slider::new(value, min..=max)
                    .show_value(false)
                    .step_by(step),
            ).on_hover_text("Double-click to reset");
            if response.double_clicked() {
                *value = default;
            }
            let fine = ui.input(|input| input.modifiers.shift || input.modifiers.alt);
            ui.add(
                egui::DragValue::new(value)
                    .speed(if fine { step * 0.1 } else { step })
                    .range(min..=max)
                    .fixed_decimals(2)
                    .min_decimals(0),
            ).on_hover_text("Drag to edit; hold Shift or Alt for fine adjustment");
        });
    }

    fn show_develop_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("develop_panel")
            .resizable(true)
            .default_width(330.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Develop");
                    if let Some(name) = &self.preset_name {
                        ui.label(format!("Preset: {name}"));
                    }
                    ui.separator();
                    ui.label("LIGHT");
                    Self::adjustment_slider(ui, "Exposure (EV)", &mut self.edits.exposure_ev, -5.0..=5.0, 0.0, 0.01);
                    Self::adjustment_slider(ui, "Contrast", &mut self.edits.contrast, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Highlights", &mut self.edits.highlights, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Shadows", &mut self.edits.shadows, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Whites", &mut self.edits.whites, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Blacks", &mut self.edits.blacks, -100.0..=100.0, 0.0, 1.0);
                    ui.separator();
                    ui.label("PRESENCE & COLOR");
                    Self::adjustment_slider(ui, "Texture", &mut self.edits.texture, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Clarity", &mut self.edits.clarity, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Dehaze", &mut self.edits.dehaze, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Vibrance", &mut self.edits.vibrance, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Saturation", &mut self.edits.saturation, -100.0..=100.0, 0.0, 1.0);
                    Self::adjustment_slider(ui, "Temperature", &mut self.edits.temperature, 2000.0..=50000.0, 6500.0, 10.0);
                    Self::adjustment_slider(ui, "Tint", &mut self.edits.tint, -150.0..=150.0, 0.0, 0.1);
                });
            });
    }
}

impl eframe::App for HumanProApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("main_menu").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("HumanPro");
                ui.separator();
                if ui.button("Open photo").clicked() {
                    self.open_image(ctx);
                }
                if ui.button("Import XMP preset").clicked() {
                    self.import_preset();
                }
                ui.separator();
                ui.label(&self.status);
            });
        });

        self.show_develop_panel(ctx);

        egui::TopBottomPanel::bottom("filmstrip")
            .resizable(false)
            .default_height(42.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if let Some(path) = &self.image_path {
                        ui.label(path.file_name().and_then(|name| name.to_str()).unwrap_or("Photo"));
                    } else {
                        ui.weak("Filmstrip · open a photo to get started");
                    }
                    if let Some([width, height]) = self.image_dimensions {
                        ui.separator();
                        ui.weak(format!("{width} × {height}"));
                    }
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).fill(egui::Color32::from_rgb(28, 29, 32)))
            .show(ctx, |ui| {
                let Some(texture) = &self.image_texture else {
                    ui.centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.heading("HumanPro");
                            ui.label("Open a photo to start editing");
                            ui.weak("JPG · PNG · TIFF · BMP · WebP");
                        });
                    });
                    return;
                };
                let available = ui.available_size();
                let image_size = texture.size_vec2();
                let scale = (available.x / image_size.x).min(available.y / image_size.y).min(1.0);
                let display_size = image_size * scale.max(0.01);
                ui.centered_and_justified(|ui| {
                    ui.image((texture.id(), display_size));
                });
            });
    }
}
