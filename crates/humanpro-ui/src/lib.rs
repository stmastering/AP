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

    /// Compact adjustment control: slider, editable numeric value and double-click reset.
    /// Holding Shift or Alt makes the adjacent drag-value field more precise.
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
            let slider = egui::Slider::new(value, min..=max)
                .show_value(false)
                .step_by(step);
            let response = ui.add(slider).on_hover_text("Double-click to reset");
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
            )
            .on_hover_text(if fine {
                "Fine adjustment (Shift/Alt)"
            } else {
                "Drag to edit; hold Shift or Alt for fine adjustment"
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
                ui.label("Rust editor");
                ui.separator();
                if ui.button("Import Lightroom preset (.xmp)").clicked() {
                    self.import_preset();
                }
            });
        });
        egui::SidePanel::right("develop_panel")
            .resizable(true)
            .default_width(320.0)
            .show(ctx, |ui| {
                ui.heading("Develop");
                if let Some(name) = &self.preset_name {
                    ui.label(format!("Preset: {name}"));
                }
                Self::adjustment_slider(ui, "Exposure (EV)", &mut self.edits.exposure_ev, -5.0..=5.0, 0.0, 0.01);
                Self::adjustment_slider(ui, "Contrast", &mut self.edits.contrast, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Highlights", &mut self.edits.highlights, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Shadows", &mut self.edits.shadows, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Whites", &mut self.edits.whites, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Blacks", &mut self.edits.blacks, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Texture", &mut self.edits.texture, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Clarity", &mut self.edits.clarity, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Dehaze", &mut self.edits.dehaze, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Vibrance", &mut self.edits.vibrance, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Saturation", &mut self.edits.saturation, -100.0..=100.0, 0.0, 1.0);
                Self::adjustment_slider(ui, "Temperature", &mut self.edits.temperature, 2000.0..=50000.0, 6500.0, 10.0);
                Self::adjustment_slider(ui, "Tint", &mut self.edits.tint, -150.0..=150.0, 0.0, 0.1);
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
