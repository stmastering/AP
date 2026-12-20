fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")))
        .init();
    eframe::run_native("HumanPro", eframe::NativeOptions::default(),
        Box::new(|_cc| Ok(Box::new(humanpro_ui::HumanProApp::default()))))
}
