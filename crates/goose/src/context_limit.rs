use anyhow::Result;
use oi_kit_providers::context_limit::ContextLimitResolver;

use crate::config::Config;
use crate::providers::base::Provider;

fn provider_declared_context_limit(provider_name: &str, model: &str) -> Option<usize> {
    #[cfg(feature = "aws-providers")]
    if provider_name == "aws_bedrock" {
        if let Some(limit) = crate::providers::bedrock::local_context_limit(model) {
            return Some(limit);
        }
    }

    #[cfg(feature = "local-inference")]
    if provider_name == "local" {
        if let Some(limit) = crate::providers::local_inference::local_context_limit(model) {
            return Some(limit);
        }
    }

    crate::config::declarative_providers::load_provider(provider_name)
        .ok()?
        .config
        .models
        .into_iter()
        .find(|declared| declared.name == model)?
        .context_limit
}

fn global_declared_context_limit(model: &str) -> Option<usize> {
    oi_kit_providers::declarative::load_custom_providers(
        &crate::config::declarative_providers::custom_providers_dir(),
    )
    .unwrap_or_default()
    .into_iter()
    .flat_map(|cfg| cfg.models)
    .find(|m| m.name == model)
    .and_then(|m| m.context_limit)
}

pub async fn get_context_limit(provider: &dyn Provider, model: &str) -> Result<usize> {
    let override_limit = Config::global().get_goose_context_limit()?;
    if override_limit.is_some() {
        return Ok(provider.get_context_limit(model, override_limit).await);
    }
    // Precedence: provider-local declarations beat discovery and non-default
    // canonical values, which beat the shared custom_providers fallback.
    // The provider cannot tell us whether its answer came from discovery,
    // from the canonical catalog, or from the built-in 128_000 default, so
    // the shared fallback only applies when the provider gives nothing else
    // usable. This fails safe: compaction may trigger early (upstream's
    // conservative canonical floor) but never late.
    let provider_name = provider.get_name().to_string();
    if let Some(limit) = provider_declared_context_limit(&provider_name, model) {
        return Ok(limit);
    }
    let provider_limit = provider.get_context_limit(model, None).await;
    if provider_limit != oi_kit_providers::model::DEFAULT_CONTEXT_LIMIT {
        return Ok(provider_limit);
    }
    if let Some(limit) = global_declared_context_limit(model) {
        return Ok(limit);
    }
    Ok(provider_limit)
}

pub fn get_local_context_limit(provider_name: &str, model: &str) -> Result<usize> {
    let override_limit = Config::global().get_goose_context_limit()?;
    let mut configured_limits = Vec::new();

    if let Some(limit) = provider_declared_context_limit(provider_name, model) {
        configured_limits.push((model.to_string(), limit));
    }

    // Global declarative fallback: any custom_providers/*.json entry for this
    // model patches the limit regardless of which provider discovered it (EnMaaS
    // single endpoint advertises same IDs on both engines).
    {
        let global_limits = oi_kit_providers::declarative::load_custom_providers(
            &crate::config::declarative_providers::custom_providers_dir(),
        )
        .unwrap_or_default()
        .into_iter()
        .flat_map(|cfg| cfg.models)
        .filter_map(|m| m.context_limit.map(|limit| (m.name, limit)));
        // Prefer provider-local entries: only add global if not already present
        // (exact-case match, mirroring ContextLimitResolver precedence).
        let mut seen: std::collections::HashSet<String> =
            configured_limits.iter().map(|(n, _)| n.clone()).collect();
        for (name, limit) in global_limits {
            if seen.insert(name.clone()) {
                configured_limits.push((name, limit));
            }
        }
    }

    Ok(
        ContextLimitResolver::new(crate::providers::catalog_provider_id(provider_name))
            .with_configured_limits(configured_limits)
            .resolve_local(model, override_limit),
    )
}
