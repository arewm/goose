//! Composite provider for gateways that serve one model catalog over several
//! API dialects (e.g. EnMaaS exposing Anthropic Messages and an OpenAI-
//! compatible surface for the same models).
//!
//! Discovery unions every engine's model listing, and each request is routed
//! to an engine that serves the requested model: per-model availability
//! learned from discovery picks the dialect, family heuristics and the
//! default engine act as fallbacks before discovery runs, and a cross-engine
//! retry recovers when a routed request names a model the engine does not
//! serve.

use anyhow::Result;
use futures::future::BoxFuture;
use oi_kit_providers::declarative::{DeclarativeProviderConfig, ProviderEngine};

use crate::providers::base::{
    find_declared_model, merge_configured_model_info, MessageStream, ModelInfo, Provider,
    ProviderDef, ProviderDescriptor, ProviderMetadata,
};
use oi_kit_providers::conversation::message::Message;
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use std::collections::HashMap;
use std::sync::RwLock;

/// One gateway dialect and the provider instance speaking it.
struct Engine {
    engine: ProviderEngine,
    provider: Box<dyn Provider>,
}

pub struct GatewayProvider {
    name: String,
    default_engine_idx: usize,
    engines: Vec<Engine>,
    /// Model id -> index of the engine serving it, learned from discovery.
    availability: RwLock<HashMap<String, usize>>,
    declared_models: Vec<ModelInfo>,
    skip_canonical_filtering: bool,
}

/// OpenAI-convention base URLs name the chat root with a trailing `/v1`; the
/// Anthropic dialect appends its own `v1/messages` path, so the suffix would
/// double up. Bare gateway hosts (EnMaaS style, no `/v1`) are left untouched.
fn normalize_gateway_anthropic_base_url(base_url: &str) -> String {
    base_url
        .trim_end_matches('/')
        .strip_suffix("/v1")
        .map(|host| host.to_string())
        .unwrap_or_else(|| base_url.to_string())
}

impl GatewayProvider {
    pub fn new(
        name: impl Into<String>,
        default_engine: ProviderEngine,
        engines: Vec<(ProviderEngine, Box<dyn Provider>)>,
        declared_models: Vec<ModelInfo>,
    ) -> Result<Self> {
        if engines.is_empty() {
            anyhow::bail!("gateway provider serves no engines");
        }
        let default_engine_idx = engines
            .iter()
            .position(|(engine, _)| *engine == default_engine)
            .unwrap_or(0);
        Ok(Self {
            name: name.into(),
            default_engine_idx,
            engines: engines
                .into_iter()
                .map(|(engine, provider)| Engine { engine, provider })
                .collect(),
            availability: RwLock::new(HashMap::new()),
            declared_models,
            skip_canonical_filtering: false,
        })
    }

    /// Build every declared engine of a resolved declarative config. Each
    /// engine reuses the plain single-engine constructors, so auth, headers,
    /// and transport behavior match what the split providers had. Model
    /// declarations stay composite-level: sub-engines discover API listings
    /// only, so per-model availability reflects what each dialect genuinely
    /// serves, and each sub-engine picks up its own dialect defaults where
    /// the shared config carries none.
    pub fn build(
        config: DeclarativeProviderConfig,
        tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> Result<Self> {
        let name = config.name.clone();
        let default_engine = config.engine.clone();
        let declared_models = config.models.clone();
        let skip_canonical_filtering = config.skip_canonical_filtering;
        if config.dynamic_models == Some(false) {
            anyhow::bail!(
                "gateway provider '{}' sets dynamic_models: false, but multi-engine \
                 gateways discover their catalog per dialect and do not serve static \
                 model lists; register a single-engine provider for static lists",
                name
            );
        }
        let mut requested = vec![default_engine.clone()];
        for engine in config.engines.clone().unwrap_or_default() {
            if !requested.contains(&engine) {
                requested.push(engine);
            }
        }
        let mut engines = Vec::new();
        for engine in requested {
            let mut engine_config = config.clone();
            engine_config.engine = engine.clone();
            if engine != default_engine {
                engine_config.preserves_thinking =
                    oi_kit_providers::declarative::should_preserve_thinking_by_default(&engine);
            }
            engine_config.models = Vec::new();
            if engine == ProviderEngine::Anthropic {
                engine_config.base_url =
                    normalize_gateway_anthropic_base_url(&engine_config.base_url);
            }
            let provider: Box<dyn Provider> = match engine {
                ProviderEngine::OpenAI => {
                    Box::new(crate::providers::openai_def::from_custom_config(
                        engine_config,
                        tls_config.clone(),
                    )?)
                }
                ProviderEngine::Anthropic => {
                    Box::new(crate::providers::anthropic_def::from_custom_config(
                        engine_config,
                        tls_config.clone(),
                    )?)
                }
                ProviderEngine::Ollama => {
                    anyhow::bail!("gateway providers do not support the ollama dialect")
                }
            };
            engines.push((engine, provider));
        }
        Self::new(name, default_engine, engines, declared_models).map(|provider| GatewayProvider {
            skip_canonical_filtering,
            ..provider
        })
    }

    fn engine_for(&self, model: &str) -> usize {
        if let Some(idx) = self
            .availability
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(model)
        {
            return *idx;
        }
        // Before discovery runs, only the claude family is dialect-specific
        // enough to predict its engine; everything else prefers the default.
        // Match on the final path segment so prefixed ids keep the heuristic.
        if model
            .rsplit('/')
            .next()
            .unwrap_or(model)
            .to_lowercase()
            .starts_with("claude")
        {
            for (idx, engine) in self.engines.iter().enumerate() {
                if engine.engine == ProviderEngine::Anthropic {
                    return idx;
                }
            }
        }
        self.default_engine_idx
    }

    /// True when discovery has not taught us which engine serves the model;
    /// routing then ran on a guess and a cross-engine retry is legitimate.
    fn engine_unknown(&self, model: &str) -> bool {
        !self
            .availability
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(model)
    }
}

#[async_trait::async_trait]
impl Provider for GatewayProvider {
    fn get_name(&self) -> &str {
        &self.name
    }

    fn provider_session_id(&self) -> Option<String> {
        self.engines[self.default_engine_idx]
            .provider
            .provider_session_id()
    }

    async fn resume(&self, session_id: &str) -> Result<(), ProviderError> {
        // A session may have streamed through any engine, so every engine
        // gets the chance to restore its state, not just the default's.
        for engine in &self.engines {
            engine.provider.resume(session_id).await?;
        }
        Ok(())
    }

    async fn stream(
        &self,
        model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[rmcp::model::Tool],
    ) -> Result<MessageStream, ProviderError> {
        let model = model_config.model_name.clone();
        // Declared per-model entries belong to the composite: sub-engines
        // see raw API ids only. Wire aliases resolve to their target id,
        // and per-model request params and vision annotations carry on the
        // config so the routed engine applies them like a single provider.
        let mut config = model_config.clone();
        let mut routing_key = model.clone();
        if let Some(declared) = find_declared_model(&self.declared_models, &model) {
            if let Some(resolved) = declared.resolved_model.clone() {
                config.model_name = resolved.clone();
                routing_key = resolved;
            }
            if let Some(params) = declared.request_params.clone() {
                config.request_params = Some(match config.request_params.take() {
                    Some(user_params) => {
                        let mut merged = params;
                        merged.extend(user_params);
                        merged
                    }
                    None => params,
                });
            }
            if let Some(vision) = declared.supports_vision {
                config.supports_vision = Some(vision);
            }
        }
        let routed = self.engine_for(&routing_key);
        match self.engines[routed]
            .provider
            .stream(&config, system, messages, tools)
            .await
        {
            Ok(stream) => Ok(stream),
            Err(error) => {
                // Discovery already told us which engine serves the model,
                // so the failure is a provider problem (rate limit, outage,
                // refusal) retrying another dialect cannot fix — and for
                // models served by both dialects, a dialect switch
                // mid-session would silently drop reasoning continuity. Only
                // an untaught routing guess may fall back, and a successful
                // fallback teaches the learned map.
                if !self.engine_unknown(&routing_key) {
                    return Err(error);
                }
                let mut other = (0..self.engines.len())
                    .filter(|idx| *idx != routed)
                    .collect::<Vec<_>>();
                other.sort_by_key(|idx| (*idx != self.default_engine_idx, *idx));
                for alternate in other {
                    tracing::warn!(
                        provider = %self.name,
                        model = %routing_key,
                        engine = ?self.engines[alternate].engine,
                        "routed engine failed the request; retrying on an alternate dialect"
                    );
                    if let Ok(stream) = self.engines[alternate]
                        .provider
                        .stream(&config, system, messages, tools)
                        .await
                    {
                        self.availability
                            .write()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .insert(routing_key, alternate);
                        return Ok(stream);
                    }
                }
                Err(error)
            }
        }
    }

    async fn get_context_limit(&self, model: &str, override_limit: Option<usize>) -> usize {
        // Declared context limits belong to the composite: the sub-engines
        // carry no static catalog, so a per-model declared limit must
        // outrank whatever the routed engine's catalog resolves.
        if let Some(limit) = override_limit.or_else(|| {
            find_declared_model(&self.declared_models, model).and_then(|info| info.context_limit)
        }) {
            return limit;
        }
        self.engines[self.engine_for(model)]
            .provider
            .get_context_limit(model, None)
            .await
    }

    fn retry_config(&self) -> crate::providers::retry::RetryConfig {
        self.engines[self.default_engine_idx]
            .provider
            .retry_config()
    }

    async fn fetch_supported_models(&self) -> Result<Vec<String>, ProviderError> {
        let default_first = self.default_engine_idx;
        let mut order: Vec<usize> = (0..self.engines.len()).collect();
        order.sort_by_key(|idx| (*idx != default_first, *idx));
        let mut union: Vec<String> = Vec::new();
        let mut learned = HashMap::new();
        let mut any_engine_succeeded = false;
        for idx in order {
            match self.engines[idx].provider.fetch_supported_models().await {
                Ok(models) => {
                    any_engine_succeeded = true;
                    for model in &models {
                        learned.entry(model.clone()).or_insert(idx);
                    }
                    union.extend(models);
                }
                Err(error) => tracing::warn!(
                    provider = %self.name,
                    engine = ?self.engines[idx].engine,
                    %error,
                    "engine model discovery failed"
                ),
            }
        }
        if !any_engine_succeeded {
            return Err(ProviderError::ExecutionError(format!(
                "model discovery failed on every gateway engine: {}",
                self.name
            )));
        }
        // One fresh map per discovery: default engine claims shared models,
        // and the swap replaces any stale or half-learned state. A declared
        // alias resolves to a wire id some engine already serves, so its
        // dialect is taught deterministically instead of riding the default
        // engine; declared-only ids stay unknown and keep fallback routing.
        {
            let mut availability = self
                .availability
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *availability = learned;
            for info in &self.declared_models {
                let Some(resolved) = info.resolved_model.as_deref() else {
                    continue;
                };
                if availability.contains_key(&info.name) {
                    continue;
                }
                let Some(idx) = availability.get(resolved).copied() else {
                    continue;
                };
                availability.insert(info.name.clone(), idx);
            }
        }
        // Declared-only models (aliases, unpublished ids) ride the union so
        // the config annotations reach the model list; engine availability
        // keeps learning only from real API listings.
        for info in &self.declared_models {
            union.push(info.name.clone());
        }
        union.sort();
        union.dedup();
        Ok(union)
    }

    async fn fetch_supported_model_info(&self) -> Result<Vec<ModelInfo>, ProviderError> {
        let models = self.fetch_supported_models().await?;
        Ok(merge_configured_model_info(
            &self.name,
            &models,
            &self.declared_models,
        ))
    }

    async fn fetch_model_info(&self, model_name: &str) -> Result<ModelInfo, ProviderError> {
        if let Some(declared) = find_declared_model(&self.declared_models, model_name) {
            return Ok(declared.clone());
        }
        self.engines[self.engine_for(model_name)]
            .provider
            .fetch_model_info(model_name)
            .await
    }

    fn manages_own_context(&self) -> bool {
        false
    }

    fn skip_canonical_filtering(&self) -> bool {
        self.skip_canonical_filtering
    }

    async fn refresh_credentials(&self) -> Result<(), ProviderError> {
        for engine in &self.engines {
            engine.provider.refresh_credentials().await?;
        }
        Ok(())
    }
}

/// Registration flavor for an anthropic-default gateway: reuses the anthropic
/// def's base metadata so custom-provider registration swaps its API key
/// entry for the gateway key, exactly like a single-engine provider.
pub struct GatewayAnthropicDef;

impl ProviderDescriptor for GatewayAnthropicDef {
    fn metadata() -> ProviderMetadata {
        crate::providers::anthropic_def::AnthropicProviderDef::metadata()
    }
}

impl ProviderDef for GatewayAnthropicDef {
    type Provider = GatewayProvider;

    fn from_env(
        _extensions: Vec<crate::config::ExtensionConfig>,
        _tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> BoxFuture<'static, Result<Self::Provider>> {
        Box::pin(async {
            anyhow::bail!("gateway providers are constructible only from declarative config")
        })
    }
}

/// Registration flavor for an openai-default gateway.
pub struct GatewayOpenAiDef;

impl ProviderDescriptor for GatewayOpenAiDef {
    fn metadata() -> ProviderMetadata {
        crate::providers::openai_def::OpenAiProviderDef::metadata()
    }
}

impl ProviderDef for GatewayOpenAiDef {
    type Provider = GatewayProvider;

    fn from_env(
        _extensions: Vec<crate::config::ExtensionConfig>,
        _tls_config: Option<crate::providers::api_client::TlsConfig>,
    ) -> BoxFuture<'static, Result<Self::Provider>> {
        Box::pin(async {
            anyhow::bail!("gateway providers are constructible only from declarative config")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::base::stream_from_single_message;

    struct FakeEngine {
        name: &'static str,
        models: Vec<String>,
        fail_stream: bool,
        resume_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl FakeEngine {
        fn engine(models: Vec<String>, fail_stream: bool) -> Box<dyn Provider> {
            Box::new(FakeEngine {
                name: "fake",
                models,
                fail_stream,
                resume_count: Default::default(),
            })
        }

        fn tracked_engine(
            models: Vec<String>,
            fail_stream: bool,
        ) -> (
            Box<dyn Provider>,
            std::sync::Arc<std::sync::atomic::AtomicUsize>,
        ) {
            let resume_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            (
                Box::new(FakeEngine {
                    name: "fake",
                    models,
                    fail_stream,
                    resume_count: resume_count.clone(),
                }),
                resume_count,
            )
        }
    }

    #[async_trait::async_trait]
    impl Provider for FakeEngine {
        fn get_name(&self) -> &str {
            self.name
        }

        async fn resume(&self, _session_id: &str) -> Result<(), ProviderError> {
            self.resume_count
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }

        async fn stream(
            &self,
            model_config: &ModelConfig,
            _system: &str,
            _messages: &[Message],
            _tools: &[rmcp::model::Tool],
        ) -> Result<MessageStream, ProviderError> {
            if self.fail_stream {
                return Err(ProviderError::ExecutionError(format!(
                    "model '{}' not found",
                    model_config.model_name
                )));
            }
            let message = Message::assistant().with_text(format!("ok:{}", model_config.model_name));
            let usage = oi_kit_providers::conversation::token_usage::ProviderUsage::new(
                model_config.model_name.clone(),
                oi_kit_providers::conversation::token_usage::Usage::default(),
            );
            Ok(stream_from_single_message(message, usage))
        }

        async fn fetch_supported_models(&self) -> Result<Vec<String>, ProviderError> {
            Ok(self.models.clone())
        }
    }

    fn models(list: &[&str]) -> Vec<String> {
        list.iter().map(|m| m.to_string()).collect()
    }

    fn gateway(
        default: ProviderEngine,
        anthropic: (Vec<String>, bool),
        openai: (Vec<String>, bool),
    ) -> GatewayProvider {
        GatewayProvider::new(
            "gateway",
            default,
            vec![
                (
                    ProviderEngine::Anthropic,
                    FakeEngine::engine(anthropic.0, anthropic.1),
                ),
                (
                    ProviderEngine::OpenAI,
                    FakeEngine::engine(openai.0, openai.1),
                ),
            ],
            vec![],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn discovery_unions_and_routes_per_model() {
        let provider = gateway(
            ProviderEngine::Anthropic,
            (
                models(&["claude-sonnet-5-5", "rits/zai-org/glm-5-3"]),
                false,
            ),
            (models(&["gemini-4-neon", "rits/zai-org/glm-5-3"]), false),
        );

        let mut discovered = provider.fetch_supported_models().await.unwrap();
        discovered.sort();
        assert_eq!(
            discovered,
            models(&["claude-sonnet-5-5", "gemini-4-neon", "rits/zai-org/glm-5-3"])
        );

        // Shared models stay on the default engine; dialect-specific models
        // route to the engine whose discovery listed them.
        assert_eq!(provider.engine_for("rits/zai-org/glm-5-3"), 0);
        assert_eq!(provider.engine_for("claude-sonnet-5-5"), 0);
        assert_eq!(provider.engine_for("gemini-4-neon"), 1);
    }

    #[tokio::test]
    async fn claude_routes_by_family_before_discovery() {
        // Anthropic default: claude and unknowns route to the default.
        let provider = gateway(
            ProviderEngine::Anthropic,
            (models(&["a"]), false),
            (models(&["b"]), false),
        );
        assert_eq!(provider.engine_for("claude-opus-5"), 0);
        assert_eq!(provider.engine_for("unknown-model"), 0);

        // OpenAI default: claude still predicts the anthropic engine.
        let provider = gateway(
            ProviderEngine::OpenAI,
            (models(&["a"]), false),
            (models(&["b"]), false),
        );
        assert_eq!(provider.engine_for("claude-opus-5"), 0);
        assert_eq!(provider.engine_for("unknown-model"), 1);
    }

    #[tokio::test]
    async fn stream_retries_on_the_alternate_engine_and_learns() {
        // The default engine fails the routed request; the alternate serves it.
        let provider = gateway(
            ProviderEngine::Anthropic,
            (models(&["model-x"]), true),
            (models(&["model-x"]), false),
        );

        let model_config = ModelConfig::new("model-x");
        let (message, _) = provider
            .complete(&model_config, "system", &[], &[])
            .await
            .unwrap();
        assert_eq!(
            message.as_concat_text(),
            "ok:model-x".to_string(),
            "the alternate engine must serve the request"
        );
        // The learned routing now prefers the engine that works.
        assert_eq!(provider.engine_for("model-x"), 1);
    }

    #[tokio::test]
    async fn stream_failure_on_every_engine_propagates() {
        let provider = gateway(
            ProviderEngine::Anthropic,
            (models(&["model-x"]), true),
            (models(&["model-x"]), true),
        );

        let result = provider
            .stream(&ModelConfig::new("model-x"), "system", &[], &[])
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn declared_context_limit_overrides_the_engine_catalog() {
        // Sub-engines carry no static model list, so a declared context
        // limit must be honored by the composite itself.
        let provider = GatewayProvider::new(
            "gateway",
            ProviderEngine::Anthropic,
            vec![(
                ProviderEngine::Anthropic,
                FakeEngine::engine(models(&["model-x"]), false),
            )],
            vec![ModelInfo::new("model-x").with_context_limit(40_000)],
        )
        .unwrap();

        assert_eq!(provider.get_context_limit("model-x", None).await, 40_000);
    }

    #[tokio::test]
    async fn declared_only_models_ride_the_union_without_claiming_availability() {
        // Aliases inherit their resolved target's dialect; unpublished
        // declared ids appear in the list but keep fallback routing.
        let provider = GatewayProvider::new(
            "gateway",
            ProviderEngine::Anthropic,
            vec![
                (
                    ProviderEngine::Anthropic,
                    FakeEngine::engine(models(&["claude-x"]), false),
                ),
                (
                    ProviderEngine::OpenAI,
                    FakeEngine::engine(models(&["gpt-x"]), false),
                ),
            ],
            vec![
                ModelInfo {
                    resolved_model: Some("gpt-x".to_string()),
                    ..ModelInfo::new("alias-a")
                },
                ModelInfo::new("unpublished-2"),
            ],
        )
        .unwrap();

        let union = provider.fetch_supported_models().await.unwrap();
        assert!(union.contains(&"alias-a".to_string()));
        assert!(union.contains(&"unpublished-2".to_string()));
        assert_eq!(
            provider.engine_for("alias-a"),
            1,
            "alias routes like its target"
        );
        assert_eq!(
            provider.engine_for("claude-x"),
            0,
            "API listings still teach availability"
        );
        assert_eq!(
            provider.engine_for("unpublished-2"),
            0,
            "declared-only ids ride the default engine"
        );
    }

    #[tokio::test]
    async fn declared_aliases_stream_via_their_resolved_target() {
        // The alias must hit the engine serving the wire id, and the engine
        // must see the wire id — not the alias — on the request.
        let provider = GatewayProvider::new(
            "gateway",
            ProviderEngine::Anthropic,
            vec![
                (
                    ProviderEngine::Anthropic,
                    FakeEngine::engine(models(&["claude-x"]), false),
                ),
                (
                    ProviderEngine::OpenAI,
                    FakeEngine::engine(models(&["gpt-x"]), false),
                ),
            ],
            vec![ModelInfo {
                resolved_model: Some("gpt-x".to_string()),
                ..ModelInfo::new("alias-a")
            }],
        )
        .unwrap();
        provider.fetch_supported_models().await.unwrap();

        let (message, _) = provider
            .complete(&ModelConfig::new("alias-a"), "system", &[], &[])
            .await
            .unwrap();
        assert_eq!(message.as_concat_text(), "ok:gpt-x".to_string());
    }

    #[test]
    fn anthropic_engine_base_url_strips_the_openai_convention_suffix() {
        assert_eq!(
            normalize_gateway_anthropic_base_url("https://gw.example/v1"),
            "https://gw.example"
        );
        assert_eq!(
            normalize_gateway_anthropic_base_url("https://gw.example/v1/"),
            "https://gw.example"
        );
        assert_eq!(
            normalize_gateway_anthropic_base_url("https://gw.example"),
            "https://gw.example"
        );
        assert_eq!(
            normalize_gateway_anthropic_base_url("https://gw.example/api/v1"),
            "https://gw.example/api"
        );
    }

    #[tokio::test]
    async fn static_model_lists_fail_build_with_a_clear_message() {
        let config = serde_json::from_value::<DeclarativeProviderConfig>(serde_json::json!({
            "name": "gateway",
            "display_name": "Gateway",
            "description": "Composite gateway provider",
            "engine": "anthropic",
            "engines": ["openai"],
            "base_url": "https://gw.example",
            "api_key_env": "GW_KEY",
            "dynamic_models": false,
            "models": [{ "name": "model-x" }]
        }))
        .unwrap();
        let error = GatewayProvider::build(config, None)
            .err()
            .expect("static gateway must fail build");
        assert!(error.to_string().contains("static"));
    }

    #[tokio::test]
    async fn resume_fans_out_to_every_engine() {
        // A session may have streamed through any engine, so every engine
        // restores its state, not just the default dialect's.
        let (anthropic, anthropic_resumes) =
            FakeEngine::tracked_engine(models(&["model-x"]), false);
        let (openai, openai_resumes) = FakeEngine::tracked_engine(models(&["model-x"]), false);
        let provider = GatewayProvider::new(
            "gateway",
            ProviderEngine::Anthropic,
            vec![
                (ProviderEngine::Anthropic, anthropic),
                (ProviderEngine::OpenAI, openai),
            ],
            vec![],
        )
        .unwrap();

        provider.resume("session-1").await.unwrap();

        assert_eq!(
            anthropic_resumes.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!(openai_resumes.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn transient_failure_on_a_known_engine_never_flips_dialect() {
        // Discovery taught the default engine serves the model; its stream
        // failure is a provider problem the alternate dialect cannot fix,
        // and switching mid-session would drop reasoning continuity.
        let provider = gateway(
            ProviderEngine::Anthropic,
            (models(&["dual-7"]), true),
            (models(&["dual-7"]), false),
        );
        provider.fetch_supported_models().await.unwrap();
        assert_eq!(provider.engine_for("dual-7"), 0);

        let result = provider
            .stream(&ModelConfig::new("dual-7"), "system", &[], &[])
            .await;
        assert!(result.is_err(), "known-engine failures must propagate");
        assert_eq!(
            provider.engine_for("dual-7"),
            0,
            "a transient failure must not flip the routed dialect"
        );
    }

    #[tokio::test]
    async fn declared_only_models_do_not_claim_engine_availability() {
        // Composite-level declarations annotate metadata; only the engines'
        // API listings teach routing, so a declared model neither engine
        // serves stays on the guess path rather than mis-claiming one.
        let provider = GatewayProvider::new(
            "gateway",
            ProviderEngine::Anthropic,
            vec![
                (
                    ProviderEngine::Anthropic,
                    FakeEngine::engine(models(&["api-only-2"]), false),
                ),
                (
                    ProviderEngine::OpenAI,
                    FakeEngine::engine(Vec::new(), false),
                ),
            ],
            vec![ModelInfo::new("declared-only-3")],
        )
        .unwrap();

        provider.fetch_supported_models().await.unwrap();
        assert!(
            provider.engine_unknown("declared-only-3"),
            "declarations must not claim engine availability"
        );
        assert!(!provider.engine_unknown("api-only-2"));
    }
}
