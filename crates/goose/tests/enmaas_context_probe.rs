//! Manual probe: print goose's effective context limit for every model each
//! custom provider serves — ids are discovered live per provider (falling back
//! to the provider's declared models on network failure), so this works
//! against any custom provider of any engine, not just EnMaaS. Providers that
//! declare several engines are probed through their composite, which unions
//! every dialect's listing.
//!
//! Bare `cargo test -p goose` graphs do not enable a TLS backend for reqwest
//! (see goose's `rustls-tls` feature), so network discovery requires it:
//!
//!   cargo test -p goose --features rustls-tls \
//!       --test enmaas_context_probe -- --nocapture --ignored
//!
//! Export the gateway's key var (e.g. ENMAAS_KEY) before running.

use goose::config::Config;
use goose::providers::base::Provider;
use goose::providers::custom_provider_config::ConfigKeyResolver;
use oi_kit_providers::declarative::{
    load_custom_providers, DeclarativeProviderConfig, ProviderEngine,
};

#[tokio::test]
#[ignore]
async fn probe_context_limits() {
    let dir = dirs::home_dir()
        .expect("home dir")
        .join(".config/goose/custom_providers");
    let providers = load_custom_providers(&dir).expect("load custom providers");
    for config in providers {
        let provider = probe_provider(&config);
        let provider = match provider {
            Ok(provider) => provider,
            Err(e) => {
                println!("[{}] construct failed: {e}", config.name);
                continue;
            }
        };
        let mut models = match provider.fetch_supported_models().await {
            Ok(models) => models,
            Err(e) => {
                println!(
                    "[{}] model discovery failed ({e}); probing declared models only",
                    config.name
                );
                config.models.iter().map(|m| m.name.clone()).collect()
            }
        };
        models.sort();
        models.dedup();
        println!("=== {} ({} models) ===", config.name, models.len());
        for model in &models {
            match goose::context_limit::get_context_limit(provider.as_ref(), model).await {
                Ok(limit) => println!("  {model:55} {limit:>10}"),
                Err(e) => println!("  {model:55} ERR: {e}"),
            }
        }
    }
}

fn probe_provider(config: &DeclarativeProviderConfig) -> Result<Box<dyn Provider>, anyhow::Error> {
    if config
        .engines
        .as_ref()
        .is_some_and(|engines| engines.iter().any(|engine| *engine != config.engine))
    {
        return Ok(Box::new(goose::providers::gateway::GatewayProvider::build(
            config.clone(),
            None,
        )?));
    }
    match config.engine {
        ProviderEngine::OpenAI => Ok(Box::new(goose::providers::openai_def::from_custom_config(
            config.clone(),
            None,
        )?)),
        ProviderEngine::Anthropic => Ok(Box::new(
            oi_kit_providers::anthropic::from_declarative_config(
                config.clone(),
                None,
                ConfigKeyResolver::new(Config::global()),
            )?
            .build(),
        )),
        ProviderEngine::Ollama => anyhow::bail!("ollama probes unsupported"),
    }
}
