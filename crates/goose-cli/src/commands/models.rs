//! `goose models` — inspect and resolve models across configured providers.

use anyhow::Result;
use clap::{Args, Subcommand};
use goose::config::Config;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::future::Future;

use goose::providers::model_requests::{
    fetch_provider_catalog_with_timeout, resolve_model_request, sweep_provider_names,
    ModelRequestResolution,
};

#[derive(Subcommand, Clone)]
pub enum ModelsCommand {
    /// List models served by configured providers
    #[command(about = "List models from the configured provider and other enabled providers")]
    List(ModelsListArgs),
    /// Resolve a model name against provider catalogs
    #[command(about = "Resolve a model name to its canonical provider and model id")]
    Resolve(ModelsResolveArgs),
}

#[derive(Args, Clone)]
pub struct ModelsListArgs {
    /// Only list this provider instead of the configured set
    #[arg(long, value_name = "PROVIDER")]
    pub provider: Option<String>,
    /// Output format
    #[arg(long, value_name = "FORMAT", default_value = "text", value_parser = ["text", "json"])]
    pub format: String,
}

#[derive(Args, Clone)]
pub struct ModelsResolveArgs {
    /// Model name to resolve
    pub name: String,
    /// Only resolve against this provider
    #[arg(long, value_name = "PROVIDER")]
    pub provider: Option<String>,
    /// Output format
    #[arg(long, value_name = "FORMAT", default_value = "text", value_parser = ["text", "json"])]
    pub format: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ListedProvider {
    pub name: String,
    pub default: String,
    pub models: Vec<String>,
    pub active: bool,
}

/// Fetch catalogs for all names in parallel; providers that fail or return an
/// empty listing are reported as skipped rather than aborting the listing.
pub(crate) async fn fetch_catalogs<F, Fut>(
    names: &[String],
    fetch: F,
) -> (Vec<(String, Vec<String>)>, Vec<String>)
where
    F: Fn(String) -> Fut,
    Fut: Future<Output = Option<Vec<String>>>,
{
    let results = futures::future::join_all(names.iter().map(|name| fetch(name.clone()))).await;
    let mut fetched = Vec::new();
    let mut skipped = Vec::new();
    for (name, catalog) in names.iter().zip(results) {
        match catalog {
            Some(mut models) => {
                models.sort();
                models.dedup();
                fetched.push((name.clone(), models));
            }
            None => skipped.push(name.clone()),
        }
    }
    (fetched, skipped)
}

/// Order the providers: the active/configured provider first, the rest sorted
/// by name. `catalogs` maps provider name to its (already sorted) catalog.
pub(crate) fn assemble_listed(
    active: Option<&str>,
    ordered_names: &[String],
    defaults: &HashMap<String, String>,
    catalogs: &HashMap<String, Vec<String>>,
) -> Vec<ListedProvider> {
    ordered_names
        .iter()
        .filter_map(|name| {
            catalogs.get(name).map(|models| ListedProvider {
                name: name.clone(),
                default: defaults.get(name).cloned().unwrap_or_default(),
                models: models.clone(),
                active: active == Some(name.as_str()),
            })
        })
        .collect()
}

pub(crate) fn list_json(listed: &[ListedProvider]) -> Value {
    json!({
        "providers": listed.iter().map(|provider| json!({
            "name": provider.name,
            "default": provider.default,
            "models": provider.models,
        })).collect::<Vec<_>>()
    })
}

fn render_list_text(listed: &[ListedProvider]) {
    for provider in listed {
        let mut header = provider.name.clone();
        if !provider.default.is_empty() {
            header.push_str(&format!(" (default: {})", provider.default));
        }
        if provider.active {
            header.push_str(" [active]");
        }
        println!("{header}");
        for model in &provider.models {
            if model == &provider.default {
                println!("  {model} (default)");
            } else {
                println!("  {model}");
            }
        }
    }
}

async fn configured_defaults(config: &Config, names: &[String]) -> HashMap<String, String> {
    let mut defaults = HashMap::new();
    for name in names {
        let configured = goose::config::get_provider_entry(config, name)
            .map(|entry| entry.model)
            .filter(|model| !model.is_empty());
        let default = match configured {
            Some(model) => model,
            None => goose::providers::get_from_registry(name)
                .await
                .map(|entry| entry.metadata().default_model.clone())
                .unwrap_or_default(),
        };
        defaults.insert(name.clone(), default);
    }
    defaults
}

async fn resolved_order(active: Option<&str>, explicit: Option<&str>) -> Vec<String> {
    if let Some(provider) = explicit {
        return vec![provider.to_string()];
    }
    let mut ordered: Vec<String> = Vec::new();
    if let Some(active) = active {
        ordered.push(active.to_string());
    }
    let mut others: Vec<String> = sweep_provider_names(active.unwrap_or(""), false)
        .await
        .into_iter()
        .filter(|name| Some(name.as_str()) != active)
        .collect();
    others.sort();
    ordered.extend(others);
    ordered
}

async fn handle_list(args: ModelsListArgs) -> Result<()> {
    let config = Config::global();
    let active = config.get_goose_provider().ok();
    let names = resolved_order(active.as_deref(), args.provider.as_deref()).await;
    let defaults = configured_defaults(config, &names).await;
    let (fetched, skipped) = fetch_catalogs(&names, |name: String| async move {
        fetch_provider_catalog_with_timeout(&name).await
    })
    .await;
    for name in &skipped {
        eprintln!("note: skipping provider '{name}' (catalog unavailable or empty)");
    }
    let catalogs: HashMap<String, Vec<String>> = fetched.into_iter().collect();
    let listed = assemble_listed(active.as_deref(), &names, &defaults, &catalogs);

    match args.format.as_str() {
        "json" => println!("{}", serde_json::to_string(&list_json(&listed))?),
        _ => render_list_text(&listed),
    }
    Ok(())
}

pub(crate) enum ResolveOutcome {
    Ok {
        provider: String,
        model: String,
        unvalidated: bool,
    },
    NotFound {
        suggestions: Vec<String>,
    },
    Ambiguous {
        candidates: Vec<(String, String)>,
    },
}

pub(crate) fn resolve_outcome(
    requested: &str,
    target_provider: &str,
    resolution: ModelRequestResolution,
) -> ResolveOutcome {
    match resolution {
        ModelRequestResolution::Resolved { provider, model } => ResolveOutcome::Ok {
            provider,
            model,
            unvalidated: false,
        },
        ModelRequestResolution::CatalogUnavailable => ResolveOutcome::Ok {
            provider: target_provider.to_string(),
            model: requested.to_string(),
            unvalidated: true,
        },
        ModelRequestResolution::NotFound { suggestions } => {
            ResolveOutcome::NotFound { suggestions }
        }
        ModelRequestResolution::Ambiguous { candidates } => {
            ResolveOutcome::Ambiguous { candidates }
        }
    }
}

pub(crate) fn resolve_payload(outcome: &ResolveOutcome) -> (Value, i32) {
    match outcome {
        ResolveOutcome::Ok {
            provider,
            model,
            unvalidated,
        } => {
            let mut payload = json!({ "provider": provider, "model": model });
            if *unvalidated {
                payload["unvalidated"] = json!(true);
            }
            (payload, 0)
        }
        ResolveOutcome::NotFound { suggestions } => (
            json!({ "error": "not_found", "suggestions": suggestions }),
            2,
        ),
        ResolveOutcome::Ambiguous { candidates } => (
            json!({
                "error": "ambiguous",
                "candidates": candidates.iter().map(|(p, m)| json!([p, m])).collect::<Vec<_>>(),
            }),
            3,
        ),
    }
}

fn render_resolve_text(outcome: &ResolveOutcome) {
    match outcome {
        ResolveOutcome::Ok {
            provider,
            model,
            unvalidated,
        } => {
            if *unvalidated {
                println!("{model} ({provider}) [unvalidated]");
            } else {
                println!("{model} ({provider})");
            }
        }
        ResolveOutcome::NotFound { suggestions } => {
            eprintln!("error: no provider serves a model matching the request");
            if !suggestions.is_empty() {
                eprintln!("closest available models: {}", suggestions.join(", "));
            }
        }
        ResolveOutcome::Ambiguous { candidates } => {
            eprintln!("error: multiple models match:");
            for (provider, model) in candidates {
                eprintln!("  {model} ({provider})");
            }
        }
    }
}

async fn handle_resolve(args: ModelsResolveArgs) -> Result<()> {
    let config = Config::global();
    let target = match args
        .provider
        .clone()
        .or_else(|| config.get_goose_provider().ok())
    {
        Some(provider) => provider,
        None => {
            eprintln!(
                "Error: No provider configured. Run 'goose configure' first, or pass --provider."
            );
            std::process::exit(1);
        }
    };
    let resolution = resolve_model_request(
        &args.name,
        &target,
        args.provider.is_some(),
        false,
        |name: String| async move { fetch_provider_catalog_with_timeout(&name).await },
    )
    .await;
    let outcome = resolve_outcome(&args.name, &target, resolution);
    let (payload, code) = resolve_payload(&outcome);
    match args.format.as_str() {
        "json" => println!("{}", serde_json::to_string(&payload)?),
        _ => render_resolve_text(&outcome),
    }
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

pub async fn handle_models_command(command: ModelsCommand) -> Result<()> {
    match command {
        ModelsCommand::List(args) => handle_list(args).await,
        ModelsCommand::Resolve(args) => handle_resolve(args).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn ready(
        catalogs: HashMap<String, Option<Vec<String>>>,
    ) -> impl Fn(String) -> std::future::Ready<Option<Vec<String>>> {
        move |name: String| std::future::ready(catalogs.get(&name).cloned().flatten())
    }

    #[tokio::test]
    async fn fetch_catalogs_sorts_and_reports_skips() {
        let catalogs: HashMap<String, Option<Vec<String>>> = HashMap::from([
            (
                "b-provider".to_string(),
                Some(vec!["b/m2".to_string(), "b/m1".to_string()]),
            ),
            ("a-provider".to_string(), Some(vec!["a/m1".to_string()])),
            ("gone".to_string(), None),
        ]);
        let names = vec![
            "b-provider".to_string(),
            "a-provider".to_string(),
            "gone".to_string(),
        ];
        let (fetched, skipped) = fetch_catalogs(&names, ready(catalogs)).await;
        assert_eq!(skipped, vec!["gone".to_string()]);
        assert_eq!(fetched[0].0, "b-provider");
        assert_eq!(fetched[0].1, vec!["b/m1".to_string(), "b/m2".to_string()]);
        assert_eq!(fetched[1].1, vec!["a/m1".to_string()]);
    }

    #[test]
    fn list_json_shape_and_stable_ordering() {
        let listed = vec![
            ListedProvider {
                name: "enmaas".to_string(),
                default: "rits/thinkingmachines/Inkling-2-Small".to_string(),
                models: vec!["a".to_string(), "b".to_string()],
                active: true,
            },
            ListedProvider {
                name: "openai".to_string(),
                default: "gpt-5.4".to_string(),
                models: vec!["gpt-5.4".to_string()],
                active: false,
            },
        ];
        let payload = list_json(&listed);
        let providers = payload["providers"].as_array().unwrap();
        assert_eq!(providers.len(), 2);
        assert_eq!(providers[0]["name"], "enmaas");
        assert_eq!(
            providers[0]["default"],
            "rits/thinkingmachines/Inkling-2-Small"
        );
        assert_eq!(providers[0]["models"], serde_json::json!(["a", "b"]));
        assert_eq!(providers[1]["name"], "openai");
    }

    #[test]
    fn assemble_listed_keeps_active_first_and_sorted() {
        let names = vec![
            "enmaas".to_string(),
            "openai".to_string(),
            "anthropic".to_string(),
        ];
        let defaults = HashMap::from([
            ("enmaas".to_string(), "eng/model".to_string()),
            ("openai".to_string(), "gpt-5.4".to_string()),
        ]);
        let catalogs = HashMap::from([
            ("enmaas".to_string(), vec!["eng/model".to_string()]),
            ("openai".to_string(), vec!["gpt-5.4".to_string()]),
            // anthropic has no catalog and must be skipped
        ]);
        let listed = assemble_listed(Some("enmaas"), &names, &defaults, &catalogs);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].name, "enmaas");
        assert!(listed[0].active);
        assert_eq!(listed[1].name, "openai");
        assert!(!listed[1].active);
        assert_eq!(listed[1].default, "gpt-5.4");
    }

    #[test]
    fn resolve_outcome_maps_exit_codes_and_payloads() {
        let resolved = resolve_outcome(
            "glm-5-3",
            "enmaas",
            ModelRequestResolution::Resolved {
                provider: "enmaas".to_string(),
                model: "rits/zai-org/glm-5-3".to_string(),
            },
        );
        let (payload, code) = resolve_payload(&resolved);
        assert_eq!(code, 0);
        assert_eq!(payload["provider"], "enmaas");
        assert_eq!(payload["model"], "rits/zai-org/glm-5-3");
        assert!(payload.get("unvalidated").is_none());

        let unavailable = resolve_outcome(
            "custom-private",
            "static-provider",
            ModelRequestResolution::CatalogUnavailable,
        );
        let (payload, code) = resolve_payload(&unavailable);
        assert_eq!(code, 0);
        assert_eq!(payload["provider"], "static-provider");
        assert_eq!(payload["model"], "custom-private");
        assert_eq!(payload["unvalidated"], true);

        let not_found = resolve_outcome(
            "nope",
            "enmaas",
            ModelRequestResolution::NotFound {
                suggestions: vec!["rits/zai-org/glm-5-3 (enmaas)".to_string()],
            },
        );
        let (payload, code) = resolve_payload(&not_found);
        assert_eq!(code, 2);
        assert_eq!(payload["error"], "not_found");
        assert_eq!(
            payload["suggestions"],
            serde_json::json!(["rits/zai-org/glm-5-3 (enmaas)"])
        );

        let ambiguous = resolve_outcome(
            "glm",
            "enmaas",
            ModelRequestResolution::Ambiguous {
                candidates: vec![
                    ("enmaas".to_string(), "rits/zai-org/glm-5-3".to_string()),
                    ("enmaas".to_string(), "rits/zai-org/glm-5-2".to_string()),
                ],
            },
        );
        let (payload, code) = resolve_payload(&ambiguous);
        assert_eq!(code, 3);
        assert_eq!(payload["error"], "ambiguous");
        assert_eq!(
            payload["candidates"],
            serde_json::json!([
                ["enmaas", "rits/zai-org/glm-5-3"],
                ["enmaas", "rits/zai-org/glm-5-2"]
            ])
        );
    }
}
