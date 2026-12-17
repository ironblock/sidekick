use crate::{Availability, JsonSchema, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// Backend-neutral chat request. The server translates OpenAI wire format
/// into this; a future library API constructs it directly.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    /// Sampling temperature; 0 asks for greedy decoding.
    pub temperature: Option<f32>,
    /// Nucleus sampling: sample from the smallest set of tokens whose
    /// probabilities add up to at least this (0 to 1).
    pub top_p: Option<f32>,
    /// Makes sampling at a temperature above 0 repeatable.
    pub seed: Option<u64>,
    pub max_tokens: Option<u32>,
    /// Schema for constrained output, already validated against the
    /// supported subset ([`crate::schema`]). When set, a backend returns
    /// JSON matching it, re-serialized with [`JsonSchema::conform`], and
    /// reports `ChatResponse::constrained`.
    pub schema: Option<JsonSchema>,
    /// Stop sequences (OpenAI semantics): the reply ends before the earliest
    /// occurrence of any of them, which is not included.
    pub stop: Vec<String>,
    /// When the request's work must be done by, if earlier than the
    /// backend's own timeout would make it: a request that waited in a
    /// queue first (the ANE chat lane, D53). A backend that honors it times
    /// out at the deadline through its own timeout and cancel path.
    pub deadline: Option<std::time::Instant>,
    /// Kept alive until the backend's work on this request has actually
    /// finished, not just until the backend stops waiting for it: a backend
    /// moves the request into the thread that does the work. The ANE chat
    /// lane puts its turn here, so that the next request doesn't start on
    /// the Neural Engine while an abandoned one still runs. A backend calls
    /// [`WorkHold::started`] once its model has begun generating.
    pub hold: Option<WorkHold>,
}

/// What a [`WorkHold`] holds: kept alive while a request's work runs, and
/// told when the work has started using the model.
pub trait Hold: Send + Sync {
    /// The model has begun generating for the request: it has produced
    /// output, so it ran. The default does nothing.
    fn started(&self) {}
}

/// Something a [`ChatRequest`] keeps alive while its work runs.
#[derive(Clone)]
pub struct WorkHold(pub std::sync::Arc<dyn Hold>);

impl WorkHold {
    /// Tell the holder that the model has begun generating (see
    /// [`Hold::started`]). Calling it again does no harm.
    pub fn started(&self) {
        self.0.started();
    }
}

impl std::fmt::Debug for WorkHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WorkHold")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ContentFilter,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Part of `prompt_tokens` served from a cache (e.g. a reused session),
    /// when the backend reports real usage; None when usage is estimated.
    pub cached_tokens: Option<u32>,
    /// Part of `completion_tokens` spent on reasoning, when reported.
    pub reasoning_tokens: Option<u32>,
}

/// Facts about the model behind a chat backend, where it can report them.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Human-readable model name (Foundation Models on macOS 27: e.g.
    /// "AFM 3 Core"). May be localized; use `variant_id` in logic.
    pub variant: Option<String>,
    /// Stable model identifier (Foundation Models: "core3",
    /// "core_advanced3", or "other").
    pub variant_id: Option<String>,
    /// Combined input+output token budget.
    pub context_size: Option<usize>,
    /// What the *model* supports (e.g. "guided_generation", "tool_calling",
    /// "vision", "reasoning") — not necessarily what the daemon exposes.
    pub capabilities: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub content: String,
    pub finish: FinishReason,
    pub usage: Usage,
    /// True when the output was produced under real constrained decoding
    /// (as opposed to best-effort prompting).
    pub constrained: bool,
}

/// Receives streamed reply text, one delta at a time. Returning false means
/// the receiver is gone (e.g. the client disconnected) and generation should
/// stop.
pub type DeltaSink = Box<dyn FnMut(&str) -> bool + Send>;

/// A generation backend. Implementations: Foundation Models (macOS 26+),
/// future Core ML LLM tier, mock (tests).
///
/// Multi-turn state is the caller's concern: requests carry full history,
/// OpenAI-style. Backends may internally cache sessions keyed on history
/// prefixes (see sidekick-server's session cache), but must produce correct
/// results for any history from a cold start.
#[async_trait::async_trait]
pub trait ChatBackend: Send + Sync {
    /// Stable identifier, used as the OpenAI `model` name (e.g. "apple-fm").
    fn id(&self) -> &str;

    /// Combined input+output token budget, if the backend has a hard one
    /// (Foundation Models on-device: 4096 for AFM 3 Core).
    fn context_limit(&self) -> Option<usize> {
        None
    }

    /// Facts about the underlying model, if the backend can report them.
    async fn model_info(&self) -> Option<ModelInfo> {
        None
    }

    async fn availability(&self) -> Availability;

    async fn complete(&self, req: ChatRequest) -> Result<ChatResponse>;

    /// Like [`complete`](Self::complete), streaming the reply text through
    /// `sink` as it is generated; the returned response's `content` is the
    /// concatenation of everything sent. The default sends the whole reply
    /// as one delta.
    async fn complete_stream(&self, req: ChatRequest, mut sink: DeltaSink) -> Result<ChatResponse> {
        let response = self.complete(req).await?;
        sink(&response.content);
        Ok(response)
    }
}
