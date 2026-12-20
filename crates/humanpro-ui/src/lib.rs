//! egui shell. Heavy decoding, rendering, and inference must run off-thread.
use eframe::egui;
pub struct HumanProApp { status: String }
impl Default for HumanProApp {
    fn default() -> Self { Self { status: "Rust foundation initialized".into() } }
}
impl eframe::App for HumanProApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::TopBottomPanel::top("main_menu").show(ctx, |ui| {
            ui.horizontal(|ui| { ui.heading("HumanPro"); ui.separator(); ui.label("Rust rewrite · foundation"); });
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(48.0); ui.heading("HumanPro"); ui.label(&self.status);
                ui.add_space(16.0);
                ui.label("Editor features will be introduced incrementally.");
            });
        });
    }
}
