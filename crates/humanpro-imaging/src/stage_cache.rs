//! Content-addressed cache for reusable intermediate render stages.
use crate::{LinearPixelBuffer, PixelBuffer};
use sha2::{Digest, Sha256};
use std::{collections::{HashMap, VecDeque}, sync::{Arc, Mutex}};

/// Processing stage identity. A downstream key must include the keys of all
/// upstream inputs that affect its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RenderStage {
    RawDecode = 1,
    Demosaic = 2,
    WhiteBalance = 3,
    ColorTransform = 4,
    Denoise = 5,
    FaceDetection = 6,
    SkinMask = 7,
    SkinRetouch = 8,
    LocalAdjustments = 9,
    ToneAndLook = 10,
}

/// Stable SHA-256 identity of a stage's inputs and parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageCacheKey(pub [u8; 32]);

impl StageCacheKey {
    pub fn derive(stage: RenderStage, upstream: &[StageCacheKey], parameters: &[u8]) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"humanpro-render-stage-v1");
        hash.update([stage as u8]);
        hash.update((upstream.len() as u64).to_le_bytes());
        for key in upstream { hash.update(key.0); }
        hash.update((parameters.len() as u64).to_le_bytes());
        hash.update(parameters);
        Self(hash.finalize().into())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageCacheStats {
    pub entries: usize,
    pub resident_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

pub trait StageCacheValue {
    /// Number of resident bytes owned by this stage output.
    fn resident_bytes(&self) -> usize;
}

impl StageCacheValue for PixelBuffer {
    fn resident_bytes(&self) -> usize { self.data.len() }
}

impl StageCacheValue for LinearPixelBuffer {
    fn resident_bytes(&self) -> usize { self.data.len().saturating_mul(std::mem::size_of::<f32>()) }
}

struct CacheState<T> {
    entries: HashMap<StageCacheKey, Arc<T>>,
    lru: VecDeque<StageCacheKey>,
    resident_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// Thread-safe cache of expensive stage outputs. The byte limit is a soft
/// target (2 GiB by default), not an entry-count limit. Callers may raise it;
/// a single oversized result is retained rather than silently discarded.
pub struct StageCache<T: StageCacheValue = PixelBuffer> {
    state: Mutex<CacheState<T>>,
    soft_budget_bytes: usize,
}

impl<T: StageCacheValue> Default for StageCache<T> {
    fn default() -> Self { Self::new(2 * 1024 * 1024 * 1024) }
}

impl<T: StageCacheValue> StageCache<T> {
    pub fn new(soft_budget_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState {
                entries: HashMap::new(), lru: VecDeque::new(),
                resident_bytes: 0, hits: 0, misses: 0, evictions: 0,
            }),
            soft_budget_bytes,
        }
    }

    pub fn get(&self, key: &StageCacheKey) -> Option<Arc<T>> {
        let Ok(mut state) = self.state.lock() else { return None; };
        let Some(value) = state.entries.get(key).cloned() else {
            state.misses = state.misses.saturating_add(1);
            return None;
        };
        state.lru.retain(|candidate| candidate != key);
        state.lru.push_back(*key);
        state.hits = state.hits.saturating_add(1);
        Some(value)
    }

    pub fn insert(&self, key: StageCacheKey, value: Arc<T>) {
        let Ok(mut state) = self.state.lock() else { return; };
        if let Some(previous) = state.entries.remove(&key) {
            state.resident_bytes = state.resident_bytes.saturating_sub(previous.resident_bytes());
            state.lru.retain(|candidate| candidate != &key);
        }
        let bytes = value.resident_bytes();
        while state.resident_bytes.saturating_add(bytes) > self.soft_budget_bytes {
            let Some(oldest) = state.lru.pop_front() else { break; };
            if let Some(removed) = state.entries.remove(&oldest) {
                state.resident_bytes = state.resident_bytes.saturating_sub(removed.resident_bytes());
                state.evictions = state.evictions.saturating_add(1);
            }
        }
        state.resident_bytes = state.resident_bytes.saturating_add(bytes);
        state.entries.insert(key, value);
        state.lru.push_back(key);
    }

    pub fn stats(&self) -> StageCacheStats {
        let Ok(state) = self.state.lock() else { return StageCacheStats::default(); };
        StageCacheStats {
            entries: state.entries.len(), resident_bytes: state.resident_bytes,
            hits: state.hits, misses: state.misses, evictions: state.evictions,
        }
    }

    pub fn clear(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.entries.clear();
            state.lru.clear();
            state.resident_bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixels(value: u8, len: usize) -> Arc<PixelBuffer> {
        Arc::new(PixelBuffer::new(len as u32, 1, 1, vec![value; len]).unwrap())
    }

    #[test]
    fn keys_change_when_stage_or_upstream_changes() {
        let a = StageCacheKey::derive(RenderStage::Demosaic, &[], b"camera-a");
        let b = StageCacheKey::derive(RenderStage::Demosaic, &[], b"camera-b");
        let c = StageCacheKey::derive(RenderStage::WhiteBalance, &[a], b"camera-a");
        assert_ne!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn cache_reuses_results_and_evicts_least_recently_used() {
        let cache = StageCache::new(6);
        let a = StageCacheKey::derive(RenderStage::RawDecode, &[], b"a");
        let b = StageCacheKey::derive(RenderStage::Demosaic, &[a], b"b");
        cache.insert(a, pixels(1, 4));
        cache.insert(b, pixels(2, 4));
        assert!(cache.get(&a).is_none());
        assert!(cache.get(&b).is_some());
        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);
    }

    #[test]
    fn linear_cache_accounts_for_float_bytes_and_preserves_hdr() {
        let cache = StageCache::<LinearPixelBuffer>::new(12);
        let key = StageCacheKey::derive(RenderStage::RawDecode, &[], b"linear");
        let value = Arc::new(LinearPixelBuffer::new(1, 1, 3, vec![1.5, 0.25, -0.1]).unwrap());

        cache.insert(key, value);
        let cached = cache.get(&key).expect("linear stage should be cached");
        assert_eq!(cached.data, vec![1.5, 0.25, -0.1]);
        assert_eq!(cache.stats().resident_bytes, 12);
    }

    #[test]
    fn oversized_single_result_is_kept() {
        let cache = StageCache::new(2);
        let key = StageCacheKey::derive(RenderStage::SkinMask, &[], b"full-res");
        cache.insert(key, pixels(7, 8));
        assert!(cache.get(&key).is_some());
    }
}
