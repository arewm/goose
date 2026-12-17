//! Catalog-aware resolution of user-requested model names, shared by the
//! in-session `/model` handler, launch-time `--model` validation, and the
//! summon delegate sweep.

use crate::config::Config;
use std::future::Future;
use std::time::Duration;

/// Outcome of resolving a model request against provider catalogs.
pub enum ModelRequestResolution {
    /// A single catalog entry matched; callers proceed with this
    /// (provider, model) pair, which may differ from the session's current
    /// provider when the model is served elsewhere.
    Resolved { provider: String, model: String },
    /// Multiple catalog entries matched; the caller presents the candidates
    /// for the user to choose between.
    Ambiguous { candidates: Vec<(String, String)> },
    /// Nothing matched; the closest suggestions are included for the error.
    NotFound { suggestions: Vec<String> },
    /// The provider's catalog could not be fetched, so the request cannot be
    /// validated; callers fall back to accepting the raw name.
    CatalogUnavailable,
}

/// Fetch a provider's model catalog, returning `None` when the provider
/// cannot be constructed, does not answer in time, or exposes no usable
/// catalog. Multi-engine gateways fan a listing out into per-dialect
/// roundtrips, so the fetch is always timeout-gated.
pub async fn fetch_provider_catalog_with_timeout(provider: &str) -> Option<Vec<String>> {
    let fetch = async {
        let instance = match crate::providers::create(provider, Vec::new()).await {
            Ok(instance) => instance,
            Err(error) => {
                tracing::warn!(provider, %error, "could not construct provider for catalog fetch");
                return None;
            }
        };
        match instance.fetch_supported_models().await {
            Ok(models) if !models.is_empty() => Some(models),
            Ok(_) => {
                tracing::warn!(
                    provider,
                    "provider returned an empty model catalog; skipping"
                );
                None
            }
            Err(error) => {
                tracing::warn!(provider, %error, "could not fetch model catalog; skipping");
                None
            }
        }
    };
    match tokio::time::timeout(Duration::from_secs(10), fetch).await {
        Ok(result) => result,
        Err(_) => {
            tracing::warn!(provider, "model catalog fetch timed out; skipping");
            None
        }
    }
}

/// The enabled-config gate the cross-provider sweep applies: a provider is
/// swept only when it is inventory-configured and enabled in user config.
/// `default_when_unset` controls providers with no explicit config entry: the
/// CLI passes `false` so sweeps stay opt-in, delegates pass `true` so models
/// usable from any configured key resolve.
pub fn sweep_gate(
    inventory_configured: bool,
    enabled: Option<bool>,
    default_when_unset: bool,
) -> bool {
    inventory_configured && enabled.unwrap_or(default_when_unset)
}

/// Names of the other providers the resolver is willing to sweep, applying
/// the same inventory-configured + enabled gate as before.
pub async fn sweep_provider_names(target_provider: &str, default_when_unset: bool) -> Vec<String> {
    let mut names = Vec::new();
    for (metadata, _) in crate::providers::providers().await {
        if metadata.name == target_provider || metadata.name.ends_with("-acp") {
            continue;
        }
        let inventory_configured = crate::providers::get_from_registry(&metadata.name)
            .await
            .map(|entry| entry.inventory_configured())
            .unwrap_or(false);
        let enabled = crate::config::get_provider_entry(Config::global(), &metadata.name)
            .map(|entry| entry.enabled);
        if sweep_gate(inventory_configured, enabled, default_when_unset) {
            names.push(metadata.name.clone());
        }
    }
    names
}

/// Resolve a `/model <name>`-style request against provider catalogs.
///
/// When `provider_explicit` is set, only that provider's catalog is searched.
/// Otherwise the target provider is searched first, and, if it serves no
/// match, every other configured provider is swept so a family name available
/// elsewhere (e.g. `sol` on an OpenAI-compatible provider while the session
/// runs an Anthropic-compatible one) can still resolve, switching providers
/// as part of the resolution.
///
/// `fetch` is injectable so tests can supply synthetic catalogs.
/// `sweep_default_enabled` controls whether providers with no explicit config
/// entry may be swept (delegates pass true; the CLI passes false so sweeps
/// stay opt-in).
pub async fn resolve_model_request<F, Fut>(
    requested: &str,
    target_provider: &str,
    provider_explicit: bool,
    sweep_default_enabled: bool,
    fetch: F,
) -> ModelRequestResolution
where
    F: Fn(String) -> Fut,
    Fut: Future<Output = Option<Vec<String>>>,
{
    let target_catalog = fetch(target_provider.to_string()).await;
    resolve_request(
        requested,
        target_provider,
        provider_explicit,
        target_catalog,
        None,
        sweep_default_enabled,
        fetch,
    )
    .await
}

/// Hermetic variant of [`resolve_model_request`] with the sweep list injected.
#[cfg(test)]
pub async fn resolve_model_request_with_sweep<F, Fut>(
    requested: &str,
    target_provider: &str,
    provider_explicit: bool,
    sweep: Vec<String>,
    fetch: F,
) -> ModelRequestResolution
where
    F: Fn(String) -> Fut,
    Fut: Future<Output = Option<Vec<String>>>,
{
    let target_catalog = fetch(target_provider.to_string()).await;
    resolve_request(
        requested,
        target_provider,
        provider_explicit,
        target_catalog,
        Some(sweep),
        true,
        fetch,
    )
    .await
}

async fn resolve_request<F, Fut>(
    requested: &str,
    target_provider: &str,
    provider_explicit: bool,
    target_catalog: Option<Vec<String>>,
    sweep: Option<Vec<String>>,
    sweep_default_enabled: bool,
    fetch: F,
) -> ModelRequestResolution
where
    F: Fn(String) -> Fut,
    Fut: Future<Output = Option<Vec<String>>>,
{
    use crate::providers::model_resolution::{matching_models, token_shared_suggestions};

    if provider_explicit {
        let catalog = match target_catalog {
            Some(catalog) => catalog,
            None => return ModelRequestResolution::CatalogUnavailable,
        };
        let matches = matching_models(requested, &catalog);
        return match matches.len() {
            0 => ModelRequestResolution::NotFound {
                suggestions: token_shared_suggestions(
                    requested,
                    &[(target_provider.to_string(), catalog)],
                ),
            },
            1 => ModelRequestResolution::Resolved {
                provider: target_provider.to_string(),
                model: matches.into_iter().next().expect("non-empty"),
            },
            _ => ModelRequestResolution::Ambiguous {
                candidates: matches
                    .iter()
                    .rev()
                    .map(|model| (target_provider.to_string(), model.clone()))
                    .collect(),
            },
        };
    }

    if let Some(catalog) = &target_catalog {
        let matches = matching_models(requested, catalog);
        match matches.len() {
            0 => {}
            1 => {
                return ModelRequestResolution::Resolved {
                    provider: target_provider.to_string(),
                    model: matches.into_iter().next().expect("non-empty"),
                }
            }
            _ => {
                let candidates = matches
                    .iter()
                    .rev()
                    .map(|model| (target_provider.to_string(), model.clone()))
                    .collect();
                return ModelRequestResolution::Ambiguous { candidates };
            }
        }
    }

    // The target provider serves no match; sweep the other configured
    // providers so a family name served elsewhere can resolve. Fetches run
    // concurrently under one shared budget.
    let sweep = match sweep {
        Some(sweep) => sweep,
        None => sweep_provider_names(target_provider, sweep_default_enabled).await,
    };
    let fetches = sweep.iter().map(|name| fetch(name.clone()));
    // Each fetch bounds itself (see fetch_provider_catalog_with_timeout); a
    // slow provider must not erase what its siblings already returned.
    let mut catalogs = futures::future::join_all(fetches).await.into_iter();
    let mut other_providers: Vec<(String, Vec<String>)> = Vec::new();
    for name in sweep {
        if let Some(Some(catalog)) = catalogs.next() {
            other_providers.push((name, catalog));
        }
    }

    let mut candidates: Vec<(String, String)> = Vec::new();
    for (name, catalog) in &other_providers {
        for model in matching_models(requested, catalog) {
            candidates.push((name.clone(), model));
        }
    }
    if !candidates.is_empty() {
        // Best (most advanced) variant of each provider sorts last from
        // matching_models; present providers in a stable order with the
        // best candidate first overall.
        candidates.sort();
        candidates.dedup();
        candidates.reverse();
        if candidates.len() == 1 {
            let (provider, model) = candidates.remove(0);
            return ModelRequestResolution::Resolved { provider, model };
        }
        return ModelRequestResolution::Ambiguous { candidates };
    }

    let mut suggestion_catalogs = other_providers;
    if let Some(catalog) = target_catalog {
        suggestion_catalogs.push((target_provider.to_string(), catalog));
    }
    let suggestions = token_shared_suggestions(requested, &suggestion_catalogs);
    ModelRequestResolution::NotFound { suggestions }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn synthetic_fetch(
        catalogs: HashMap<String, Vec<String>>,
    ) -> impl Fn(String) -> std::future::Ready<Option<Vec<String>>> {
        let catalogs = Arc::new(catalogs);
        move |name: String| std::future::ready(catalogs.get(&name).cloned())
    }

    fn catalogs(entries: &[(&str, &[&str])]) -> HashMap<String, Vec<String>> {
        entries
            .iter()
            .map(|(name, models)| {
                (
                    name.to_string(),
                    models.iter().map(|m| m.to_string()).collect(),
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn resolves_single_match_on_target_provider() {
        let fetch = synthetic_fetch(catalogs(&[("enmaas", &["rits/zai-org/glm-5-3"])]));
        match resolve_model_request("glm-5-3", "enmaas", true, true, fetch).await {
            ModelRequestResolution::Resolved { provider, model } => {
                assert_eq!(provider, "enmaas");
                assert_eq!(model, "rits/zai-org/glm-5-3");
            }
            _ => panic!("expected Resolved"),
        }
    }

    #[tokio::test]
    async fn ambiguous_when_multiple_variants_match() {
        let fetch = synthetic_fetch(catalogs(&[(
            "enmaas",
            &["rits/zai-org/glm-5-2", "rits/zai-org/glm-5-3"],
        )]));
        match resolve_model_request("glm", "enmaas", true, true, fetch).await {
            ModelRequestResolution::Ambiguous { candidates } => {
                assert_eq!(candidates.len(), 2);
                assert!(candidates.iter().all(|(provider, _)| provider == "enmaas"));
            }
            _ => panic!("expected Ambiguous"),
        }
    }

    #[tokio::test]
    async fn not_found_includes_suggestions() {
        let fetch = synthetic_fetch(catalogs(&[("enmaas", &["rits/zai-org/glm-5-3"])]));
        match resolve_model_request("glm-5-4", "enmaas", true, true, fetch).await {
            ModelRequestResolution::NotFound { suggestions } => {
                assert!(
                    suggestions
                        .iter()
                        .any(|s| s.contains("rits/zai-org/glm-5-3 (enmaas)")),
                    "suggestions should name the close catalog entry with its provider: {suggestions:?}"
                );
            }
            _ => panic!("expected NotFound"),
        }
    }

    #[tokio::test]
    async fn catalog_unavailable_when_explicit_provider_has_no_catalog() {
        let fetch = synthetic_fetch(HashMap::new());
        match resolve_model_request("glm-5-3", "offline-provider", true, true, fetch).await {
            ModelRequestResolution::CatalogUnavailable => {}
            _ => panic!("expected CatalogUnavailable"),
        }
    }

    #[tokio::test]
    async fn explicit_provider_never_triggers_sweep() {
        // Only the explicit provider fails; the sweep would find a match elsewhere.
        let fetch = synthetic_fetch(catalogs(&[("other", &["glm-5-3"])]));
        match resolve_model_request_with_sweep(
            "glm-5-3",
            "target",
            true,
            vec!["other".to_string()],
            fetch,
        )
        .await
        {
            ModelRequestResolution::CatalogUnavailable => {}
            _ => panic!("explicit provider must not fall back to the sweep"),
        }
    }

    #[tokio::test]
    async fn sweep_resolves_model_served_elsewhere() {
        let fetch = synthetic_fetch(catalogs(&[
            ("target", &["unrelated-model"]),
            ("other", &["acme/glm-5-3"]),
        ]));
        match resolve_model_request_with_sweep(
            "glm-5-3",
            "target",
            false,
            vec!["other".to_string()],
            fetch,
        )
        .await
        {
            ModelRequestResolution::Resolved { provider, model } => {
                assert_eq!(provider, "other");
                assert_eq!(model, "acme/glm-5-3");
            }
            _ => panic!("expected sweep to resolve against the other provider"),
        }
    }

    #[tokio::test]
    async fn sweep_candidates_merge_into_ambiguous() {
        let fetch = synthetic_fetch(catalogs(&[
            ("other-a", &["acme/glm-5-3"]),
            ("other-b", &["beta/glm-5-3"]),
        ]));
        match resolve_model_request_with_sweep(
            "glm-5-3",
            "target",
            false,
            vec!["other-a".to_string(), "other-b".to_string()],
            fetch,
        )
        .await
        {
            ModelRequestResolution::Ambiguous { candidates } => {
                assert_eq!(candidates.len(), 2);
            }
            _ => panic!("expected Ambiguous merged across providers"),
        }
    }

    #[tokio::test]
    async fn empty_sweep_yields_not_found_with_target_suggestions() {
        let fetch = synthetic_fetch(catalogs(&[("target", &["rits/zai-org/glm-5-3"])]));
        match resolve_model_request_with_sweep("glm-5-4", "target", false, vec![], fetch).await {
            ModelRequestResolution::NotFound { suggestions } => {
                assert!(!suggestions.is_empty());
            }
            _ => panic!("expected NotFound"),
        }
    }

    #[tokio::test]
    async fn sweep_skips_providers_without_catalogs() {
        let fetch = synthetic_fetch(catalogs(&[("target", &["other-model"])]));
        match resolve_model_request_with_sweep(
            "glm-5-3",
            "target",
            false,
            vec!["gone".to_string()],
            fetch,
        )
        .await
        {
            ModelRequestResolution::NotFound { .. } => {}
            _ => panic!("a failing sweep provider must not error the resolution"),
        }
    }

    #[test]
    fn sweep_gate_requires_inventory_and_enabled() {
        assert!(sweep_gate(true, Some(true), false));
        assert!(!sweep_gate(false, Some(true), false));
        assert!(!sweep_gate(true, Some(false), false));
        assert!(!sweep_gate(true, None, false));
        assert!(!sweep_gate(false, None, false));
        assert!(sweep_gate(true, None, true));
    }
}
