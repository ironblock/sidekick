//! What the loop needs of a decoder: token ids in, one logits row out
//! (docs/design/open-llm.md, "One call, T tokens"). The Core ML chain
//! (`sidekick_coreml::KvDecoder`) implements it behind the `coreml`
//! feature ([`crate::coreml`]); tests implement it with fakes.

use sidekick_core::Result;
use std::sync::Arc;
use std::time::Duration;

/// The shapes the loop plans with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderSpec {
    /// T: tokens per call.
    pub tokens_per_call: usize,
    /// The usable context: prompt plus completion, C − T + 1.
    pub context_length: usize,
    /// V: the logits row's width.
    pub vocab_size: usize,
}

/// A loaded decoder, driven by one thread at a time.
///
/// Its KV state carries over from request to request: a request writes its
/// prompt from position 0, and the mask hides every key past a query's own
/// position, so an earlier request's keys never reach it. A decoder
/// replaces its state itself after a failed call.
pub trait Decoder: Send {
    fn spec(&self) -> DecoderSpec;

    /// The prompt, from position 0: returns its last token's logits.
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]>;

    /// One call: `tokens` (1 to T of them) at cache positions `pos`,
    /// `pos + 1`, …: returns the last one's logits. Generation feeds one
    /// sampled token a call, followed by any tokens a grammar forces after
    /// it, which fill the call's padding slots at no extra cost.
    fn step(&mut self, tokens: &[u32], pos: usize) -> Result<&[f32]>;

    /// The decoder's health, readable from any thread while it runs.
    fn probe(&self) -> Arc<dyn DecoderProbe>;

    /// What loading the decoder added to the process's Neural Engine
    /// footprint, when it was measured.
    fn ane_bytes(&self) -> Option<u64> {
        None
    }
}

/// A decoder's health, from any thread.
pub trait DecoderProbe: Send + Sync {
    fn status(&self) -> DecoderStatus;

    /// Another model has had the Neural Engine since the decoder's last
    /// call (another model's turn on the lane: Foundation Models'), so its
    /// next call may reload its programs: if slow, within
    /// `sidekick_coreml::RELOAD_MAX`, it counts as a reload, not a stall.
    fn expect_reload(&self) {}
}

/// A snapshot of a decoder's health (`sidekick_coreml::DecoderHealth`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecoderStatus {
    /// Why the decoder can no longer serve: a call that hung. Its thread
    /// can't be stopped, so recovery is a restart.
    pub failed: Option<String>,
    /// T-token calls since the load.
    pub calls: u64,
    /// Calls slower than five times the warm median: other work on the
    /// Neural Engine, this daemon's or another app's. Reloads aren't
    /// counted here.
    pub stalls: u64,
    pub warm_median_ms: Option<f64>,
    pub last_stall_ms: Option<f64>,
    pub since_last_stall: Option<Duration>,
    /// Calls as slow as a stall that were the first after Foundation
    /// Models' turn in the lane: its model evicted the decoder's programs,
    /// and the call ran them back.
    pub reloads: u64,
    pub last_reload_ms: Option<f64>,
    pub since_last_reload: Option<Duration>,
    /// Times the KV state was replaced after a failed call.
    pub state_resets: u64,
}

/// A probe for a decoder that can't fail and keeps no counts.
#[derive(Debug, Default)]
pub struct NoProbe;

impl DecoderProbe for NoProbe {
    fn status(&self) -> DecoderStatus {
        DecoderStatus::default()
    }
}
