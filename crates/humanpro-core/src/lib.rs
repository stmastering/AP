//! Domain types independent from UI, codecs, and inference runtimes.
pub mod document;
pub mod history;
pub mod recipe;
pub use document::{DocumentId, ImageDocument, ImageDimensions};
pub use history::History;
pub use recipe::{EditState, Recipe, RECIPE_FORMAT_VERSION};
