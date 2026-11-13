use anyhow::Result;
use async_trait::async_trait;
use futures::stream;
use goose::context_limit::get_context_limit;
use goose::providers::base::{MessageStream, Provider};
use oi_kit_providers::conversation::message::Message;
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use rmcp::model::Tool;

#[derive(Default)]
struct StubProvider {
    name: &'static str,
    discovered: usize,
}

#[async_trait]
impl Provider for StubProvider {
    fn get_name(&self) -> &str {
        self.name
    }

    async fn get_context_limit(&self, _model: &str, override_limit: Option<usize>) -> usize {
        override_limit.unwrap_or(self.discovered)
    }

    async fn stream(
        &self,
        _model_config: &ModelConfig,
        _system: &str,
        _messages: &[Message],
        _tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        Ok(Box::pin(stream::empty()))
    }
}

fn custom_provider_json(name: &str, model: &str, context_limit: usize) -> String {
    serde_json::json!({
        "name": name,
        "engine": "openai",
        "display_name": name,
        "description": "test provider",
        "api_key_env": "TEST_KEY_UNUSED",
        "base_url": "https://example.invalid/v1",
        "requires_auth": false,
        "dynamic_models": false,
        "models": [{"name": model, "context_limit": context_limit}],
    })
    .to_string()
}

#[tokio::test]
async fn shared_declaration_used_when_provider_has_no_information() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let root = temp_dir.path().to_str().unwrap().to_string();
    let _guard = env_lock::lock_env([
        ("GOOSE_PATH_ROOT", Some(root.as_str())),
        ("GOOSE_CONTEXT_LIMIT", None::<&str>),
    ]);
    let declared_dir: std::path::PathBuf = [&root, "config", "custom_providers"].iter().collect();
    std::fs::create_dir_all(&declared_dir)?;
    std::fs::write(
        declared_dir.join("sibling.json"),
        custom_provider_json("sibling", "shared-model", 200_000),
    )?;

    let provider = StubProvider {
        name: "unknown-provider",
        discovered: 128_000,
    };
    assert_eq!(get_context_limit(&provider, "shared-model").await?, 200_000);
    Ok(())
}

#[tokio::test]
async fn discovered_value_wins_over_shared_declaration() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let root = temp_dir.path().to_str().unwrap().to_string();
    let _guard = env_lock::lock_env([
        ("GOOSE_PATH_ROOT", Some(root.as_str())),
        ("GOOSE_CONTEXT_LIMIT", None::<&str>),
    ]);
    let declared_dir: std::path::PathBuf = [&root, "config", "custom_providers"].iter().collect();
    std::fs::create_dir_all(&declared_dir)?;
    std::fs::write(
        declared_dir.join("sibling.json"),
        custom_provider_json("sibling", "shared-model", 200_000),
    )?;

    let provider = StubProvider {
        name: "unknown-provider",
        discovered: 150_000,
    };
    assert_eq!(get_context_limit(&provider, "shared-model").await?, 150_000);
    Ok(())
}

#[tokio::test]
async fn provider_local_declaration_wins_over_shared_declaration() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let root = temp_dir.path().to_str().unwrap().to_string();
    let _guard = env_lock::lock_env([
        ("GOOSE_PATH_ROOT", Some(root.as_str())),
        ("GOOSE_CONTEXT_LIMIT", None::<&str>),
    ]);
    let declared_dir: std::path::PathBuf = [&root, "config", "custom_providers"].iter().collect();
    std::fs::create_dir_all(&declared_dir)?;
    std::fs::write(
        declared_dir.join("sibling.json"),
        custom_provider_json("sibling", "shared-model", 200_000),
    )?;
    std::fs::write(
        declared_dir.join("local.json"),
        custom_provider_json("local", "shared-model", 128_000),
    )?;

    let provider = StubProvider {
        name: "local",
        discovered: 128_000,
    };
    assert_eq!(get_context_limit(&provider, "shared-model").await?, 128_000);
    Ok(())
}

#[tokio::test]
async fn canonical_agnostic_value_wins_over_shared_declaration() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let root = temp_dir.path().to_str().unwrap().to_string();
    let _guard = env_lock::lock_env([
        ("GOOSE_PATH_ROOT", Some(root.as_str())),
        ("GOOSE_CONTEXT_LIMIT", None::<&str>),
    ]);
    let declared_dir: std::path::PathBuf = [&root, "config", "custom_providers"].iter().collect();
    std::fs::create_dir_all(&declared_dir)?;
    // A shared declaration smaller than what the provider actually
    // resolved must not win.
    std::fs::write(
        declared_dir.join("sibling.json"),
        custom_provider_json("sibling", "shared-model", 204_800),
    )?;

    let provider = StubProvider {
        name: "unknown-provider",
        discovered: 1_048_576,
    };
    assert_eq!(
        get_context_limit(&provider, "shared-model").await?,
        1_048_576
    );
    Ok(())
}

#[tokio::test]
async fn default_without_any_declarations() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let root = temp_dir.path().to_str().unwrap().to_string();
    let _guard = env_lock::lock_env([
        ("GOOSE_PATH_ROOT", Some(root.as_str())),
        ("GOOSE_CONTEXT_LIMIT", None::<&str>),
    ]);

    let provider = StubProvider {
        name: "unknown-provider",
        discovered: 128_000,
    };
    assert_eq!(get_context_limit(&provider, "anything").await?, 128_000);
    Ok(())
}
