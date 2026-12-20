//! Native editor shell with non-destructive preset import.
use eframe::egui;
use humanpro_core::{EditState, LightroomPreset, import_lightroom_xmp};

pub struct HumanProApp {
    status: String,
    edits: EditState,
    preset_name: Option<String>,
}

impl Default for HumanProApp {
    fn default() -> Self {
        Self {
            status: "Open an image to begin editing. Lightroom XMP presets can be imported now.".into(),
            edits: EditState::default(),
            preset_name: None,
        }
    }
}

impl HumanProApp {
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
}

impl eframe::App for HumanProApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("main_menu").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("HumanPro");
                ui.separator();
                ui.label("Rust editor");
                ui.separator();
                if ui.button("Import Lightroom preset (.xmp)").clicked() {
                    self.import_preset();
                }
            });
        });
        egui::SidePanel::right("develop_panel").resizable(true).default_width(260.0).show(ctx, |ui| {
            ui.heading("Develop");
            if let Some(name) = &self.preset_name {
                ui.label(format!("Preset: {name}"));
            }
            ui.add(egui::Slider::new(&mut self.edits.exposure_ev, -5.0..=5.0).text("Exposure (EV)"));
            ui.add(egui::Slider::new(&mut self.edits.contrast, -100.0..=100.0).text("Contrast"));
            ui.add(egui::Slider::new(&mut self.edits.highlights, -100.0..=100.0).text("Highlights"));
            ui.add(egui::Slider::new(&mut self.edits.shadows, -100.0..=100.0).text("Shadows"));
            ui.add(egui::Slider::new(&mut self.edits.whites, -100.0..=100.0).text("Whites"));
            ui.add(egui::Slider::new(&mut self.edits.blacks, -100.0..=100.0).text("Blacks"));
            ui.add(egui::Slider::new(&mut self.edits.texture, -100.0..=100.0).text("Texture"));
            ui.add(egui::Slider::new(&mut self.edits.clarity, -100.0..=100.0).text("Clarity"));
            ui.add(egui::Slider::new(&mut self.edits.dehaze, -100.0..=100.0).text("Dehaze"));
            ui.add(egui::Slider::new(&mut self.edits.vibrance, -100.0..=100.0).text("Vibrance"));
            ui.add(egui::Slider::new(&mut self.edits.saturation, -100.0..=100.0).text("Saturation"));
            ui.add(egui::Slider::new(&mut self.edits.temperature, 2000.0..=50000.0).text("Temperature"));
            ui.add(egui::Slider::new(&mut self.edits.tint, -150.0..=150.0).text("Tint"));
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(32.0);
                ui.heading("HumanPro");
                ui.label(&self.status);
                ui.add_space(12.0);
                ui.label("Non-destructive develop settings are ready for the image renderer.");
                ui.label("XMP import maps supported Adobe Camera Raw settings into a HumanPro recipe.");
            });
        });
    }
}
