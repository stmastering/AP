//! Batch domain types; execution and scheduling are intentionally deferred.
use humanpro_core::Recipe;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchItem { pub input: PathBuf, pub output: PathBuf, pub recipe: Recipe }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BatchStatus { Queued, Running, Succeeded, Failed, Cancelled }
