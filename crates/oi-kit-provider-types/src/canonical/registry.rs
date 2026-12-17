use super::CanonicalModel;
use anyhow::{bail, Context, Result};
#[cfg(not(target_arch = "wasm32"))]
use futures::StreamExt;
use once_cell::sync::Lazy;
use reqwest::header::{ETAG, IF_NONE_MATCH};
use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{RwLock, RwLockReadGuard};
use std::time::Duration;

const MAX_CATALOG_BYTES: usize = 32 * 1024 * 1024;
const CATALOG_FILENAME: &str = "models_dev_api.json";
const ETAG_FILENAME: &str = "models_dev_api.etag";

static ACTIVE_REGISTRY: Lazy<RwLock<Result<CanonicalModelRegistry>>> = Lazy::new(|| {
    let bundled = zstd::decode_all(
        include_bytes!(concat!(env!("OUT_DIR"), "/canonical_models.json.zst")).as_slice(),
    )
    .context("Failed to decompress bundled canonical models JSON")
    .and_then(|json| CanonicalModelRegistry::from_json(std::str::from_utf8(&json)?));
    RwLock::new(bundled)
});

pub struct CanonicalModelRegistryGuard(RwLockReadGuard<'static, Result<CanonicalModelRegistry>>);

impl Deref for CanonicalModelRegistryGuard {
    type Target = CanonicalModelRegistry;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("validated registry")
    }
}

#[derive(Debug)]
pub struct CanonicalModelRegistry {
    models: HashMap<(String, String), CanonicalModel>,
    agnostic_context_index: std::sync::OnceLock<HashMap<String, usize>>,
    agnostic_output_index: std::sync::OnceLock<HashMap<String, usize>>,
    agnostic_model_index: std::sync::OnceLock<HashMap<String, CanonicalModel>>,
}

impl Clone for CanonicalModelRegistry {
    fn clone(&self) -> Self {
        // A cloned registry's matching index starts cold so later `register`
        // mutations are always reflected.
        Self {
            models: self.models.clone(),
            agnostic_context_index: std::sync::OnceLock::new(),
            agnostic_output_index: std::sync::OnceLock::new(),
            agnostic_model_index: std::sync::OnceLock::new(),
        }
    }
}

impl CanonicalModelRegistry {
    pub fn new() -> Self {
        Self {
            models: HashMap::new(),
            agnostic_context_index: std::sync::OnceLock::new(),
            agnostic_output_index: std::sync::OnceLock::new(),
            agnostic_model_index: std::sync::OnceLock::new(),
        }
    }

    /// Context limit for a model id republished under a gateway path, matched
    /// without knowing the catalog provider: gateway prefixes and serving
    /// quantization tags are stripped, and the longest remaining path suffix
    /// is matched against the catalog's model keys. Where several providers
    /// host the same normalized key with different limits, the smallest
    /// published limit wins, so the resolved value can never exceed a real
    /// window.
    pub fn agnostic_context_limit(&self, model: &str) -> Option<usize> {
        let index = self
            .agnostic_context_index
            .get_or_init(|| self.build_agnostic_context_index());
        agnostic_key_candidates(model)
            .into_iter()
            .filter(|candidate| agnostic_key_selectable(candidate))
            .find_map(|candidate| index.get(&candidate).copied())
    }

    /// Output limit for a model id republished under a gateway path, matched
    /// with the same normalization and smallest-published-limit rule as
    /// [`Self::agnostic_context_limit`]. Rows whose published output is not
    /// below their context window (models.dev uses output == context to mean
    /// unbounded) are ignored, mirroring the provider-relative resolution.
    pub fn agnostic_output_limit(&self, model: &str) -> Option<usize> {
        let index = self
            .agnostic_output_index
            .get_or_init(|| self.build_agnostic_output_index());
        agnostic_key_candidates(model)
            .into_iter()
            .filter(|candidate| agnostic_key_selectable(candidate))
            .find_map(|candidate| index.get(&candidate).copied())
    }

    /// Resolved catalog entry for a model id whose provider-relative lookup
    /// missed, matched with the same provider-agnostic normalization and the
    /// same first-candidate-wins order as [`Self::agnostic_context_limit`].
    /// Rows that normalize to the same key share the matched identity
    /// (family, and the context floor the index tracks), but a majority can
    /// diverge on optional capability fields — the bundled catalog has
    /// multi-row keys with differing `reasoning`, `thinking_mode`, or
    /// `reasoning_efforts` (muse-spark alone publishes nine different effort
    /// sets across its rows). The smallest published limit wins (the
    /// context index's conservative rule), with the smallest id breaking
    /// exact ties so the winner is always deterministic. Consumers here must
    /// only rely on sibling-stable fields, and diverging metadata is a
    /// catalog-side consistency problem to fix upstream, never something
    /// resolution-side heuristics should paper over.
    pub fn agnostic_model(&self, model: &str) -> Option<CanonicalModel> {
        let index = self
            .agnostic_model_index
            .get_or_init(|| self.build_agnostic_model_index());
        agnostic_key_candidates(model)
            .into_iter()
            .filter(|candidate| agnostic_key_selectable(candidate))
            .find_map(|candidate| index.get(&candidate).cloned())
    }

    fn build_agnostic_context_index(&self) -> HashMap<String, usize> {
        let mut index: HashMap<String, usize> = HashMap::new();
        for ((_, key), canonical) in &self.models {
            let context = canonical.limit.context;
            if context == 0 {
                continue;
            }
            for normalized in agnostic_index_keys(key) {
                if !agnostic_key_selectable(&normalized) {
                    continue;
                }
                index
                    .entry(normalized)
                    .and_modify(|existing| *existing = (*existing).min(context))
                    .or_insert(context);
            }
        }
        index
    }

    fn build_agnostic_model_index(&self) -> HashMap<String, CanonicalModel> {
        let mut index: HashMap<String, CanonicalModel> = HashMap::new();
        for ((_, key), canonical) in &self.models {
            if canonical.limit.context == 0 {
                continue;
            }
            for normalized in agnostic_index_keys(key) {
                if !agnostic_key_selectable(&normalized) {
                    continue;
                }
                index
                    .entry(normalized)
                    .and_modify(|existing| {
                        if canonical.limit.context < existing.limit.context
                            || (canonical.limit.context == existing.limit.context
                                && canonical.id < existing.id)
                        {
                            *existing = canonical.clone();
                        }
                    })
                    .or_insert_with(|| canonical.clone());
            }
        }
        index
    }

    fn build_agnostic_output_index(&self) -> HashMap<String, usize> {
        let mut index: HashMap<String, usize> = HashMap::new();
        for ((_, key), canonical) in &self.models {
            let context = canonical.limit.context;
            let Some(output) = canonical.limit.output else {
                continue;
            };
            if context == 0 || output == 0 || output >= context || output > i32::MAX as usize {
                continue;
            }
            for normalized in agnostic_index_keys(key) {
                if !agnostic_key_selectable(&normalized) {
                    continue;
                }
                index
                    .entry(normalized)
                    .and_modify(|existing| *existing = (*existing).min(output))
                    .or_insert(output);
            }
        }
        index
    }

    pub fn bundled() -> Result<CanonicalModelRegistryGuard> {
        let guard = ACTIVE_REGISTRY
            .read()
            .map_err(|_| anyhow::anyhow!("canonical model registry lock poisoned"))?;
        if let Err(error) = &*guard {
            anyhow::bail!("{error}");
        }
        Ok(CanonicalModelRegistryGuard(guard))
    }

    pub fn from_json(content: &str) -> Result<Self> {
        let models: Vec<CanonicalModel> =
            serde_json::from_str(content).context("Failed to parse canonical models JSON")?;
        if models.is_empty() {
            bail!("canonical model catalog is empty");
        }

        let mut seen = HashSet::new();
        let mut registry = Self::new();
        for model in models {
            if !seen.insert(model.id.clone()) {
                bail!("duplicate canonical model id: {}", model.id);
            }
            let (provider, model_name) = model
                .id
                .split_once('/')
                .with_context(|| format!("invalid canonical model id: {}", model.id))?;
            registry.register(provider, model_name, model.clone());
        }
        Ok(registry)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref())
            .context("Failed to read canonical models file")?;
        Self::from_json(&content)
    }

    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut models: Vec<&CanonicalModel> = self.models.values().collect();
        models.sort_by(|a, b| a.id.cmp(&b.id));
        let json = serde_json::to_string_pretty(&models)
            .context("Failed to serialize canonical models")?;
        std::fs::write(path.as_ref(), json).context("Failed to write canonical models file")?;
        Ok(())
    }

    pub fn register(&mut self, provider: &str, model: &str, canonical_model: CanonicalModel) {
        self.models
            .insert((provider.to_string(), model.to_string()), canonical_model);
        self.agnostic_context_index = std::sync::OnceLock::new();
        self.agnostic_output_index = std::sync::OnceLock::new();
        self.agnostic_model_index = std::sync::OnceLock::new();
    }

    pub fn get(&self, provider: &str, model: &str) -> Option<&CanonicalModel> {
        self.models.get(&(provider.to_string(), model.to_string()))
    }

    pub fn get_all_models_for_provider(&self, provider: &str) -> Vec<CanonicalModel> {
        self.models
            .iter()
            .filter(|((p, _), _)| p == provider)
            .map(|(_, model)| model.clone())
            .collect()
    }

    pub fn all_models(&self) -> Vec<&CanonicalModel> {
        self.models.values().collect()
    }

    pub fn count(&self) -> usize {
        self.models.len()
    }
}

impl Default for CanonicalModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn activate(registry: CanonicalModelRegistry) -> Result<()> {
    *ACTIVE_REGISTRY
        .write()
        .map_err(|_| anyhow::anyhow!("canonical model registry lock poisoned"))? = Ok(registry);
    Ok(())
}

pub fn load_cached_catalog(cache_dir: &Path) -> Result<bool> {
    let path = cache_dir.join(CATALOG_FILENAME);
    if !path.exists() {
        return Ok(false);
    }
    let content = std::fs::read_to_string(path)?;
    activate(super::models_dev::from_models_dev(&content)?)?;
    Ok(true)
}

pub struct RemoteCatalog {
    body: Vec<u8>,
    etag: Option<String>,
}

/// Returns `None` when the cached catalog is still current.
pub async fn fetch_remote_catalog(url: &str, cache_dir: &Path) -> Result<Option<RemoteCatalog>> {
    let client = reqwest::Client::builder().build()?;
    let etag_path = cache_dir.join(ETAG_FILENAME);
    let mut request = client.get(url).timeout(Duration::from_secs(15)).header(
        "User-Agent",
        "goose/model-catalog (https://github.com/aaif-goose/goose)",
    );
    if let Ok(etag) = std::fs::read_to_string(&etag_path) {
        request = request.header(IF_NONE_MATCH, etag);
    }

    let response = request.send().await?.error_for_status()?;
    if response.status() == reqwest::StatusCode::NOT_MODIFIED {
        return Ok(None);
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_CATALOG_BYTES as u64)
    {
        bail!("remote canonical model catalog exceeds size limit");
    }
    let etag = response
        .headers()
        .get(ETAG)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = read_catalog_body(response).await?;
    Ok(Some(RemoteCatalog { body, etag }))
}

#[cfg(not(target_arch = "wasm32"))]
async fn read_catalog_body(response: reqwest::Response) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if body.len() + chunk.len() > MAX_CATALOG_BYTES {
            bail!("remote canonical model catalog exceeds size limit");
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[cfg(target_arch = "wasm32")]
async fn read_catalog_body(response: reqwest::Response) -> Result<Vec<u8>> {
    let body = response.bytes().await?;
    if body.len() > MAX_CATALOG_BYTES {
        bail!("remote canonical model catalog exceeds size limit");
    }
    Ok(body.to_vec())
}

impl RemoteCatalog {
    pub fn install(self, cache_dir: &Path) -> Result<()> {
        let content =
            std::str::from_utf8(&self.body).context("canonical model catalog is not UTF-8")?;
        let registry = super::models_dev::from_models_dev(content)?;

        std::fs::create_dir_all(cache_dir)?;
        atomic_write(cache_dir.join(CATALOG_FILENAME), &self.body)?;
        if let Some(etag) = self.etag {
            atomic_write(cache_dir.join(ETAG_FILENAME), etag.as_bytes())?;
        }
        activate(registry)
    }
}

fn atomic_write(destination: PathBuf, content: &[u8]) -> Result<()> {
    let temporary = destination.with_extension(format!("tmp-{}", uuid::Uuid::new_v4()));
    std::fs::write(&temporary, content)?;
    if let Err(error) = std::fs::rename(&temporary, &destination) {
        let _ = std::fs::remove_file(&temporary);
        return Err(error.into());
    }
    Ok(())
}

/// Quantization and serving tags commonly appended to hosted model ids. They
/// change the weights served, not the model's window. Behavioral fine-tune
/// suffixes ("uncensored", "abliterated") are deliberately NOT stripped:
/// those variants publish their own, often much smaller, windows.
const AGNOSTIC_STRIP_TAGS: &[&str] = &[
    "nvfp4", "mxfp4", "fp8", "fp4", "fp6", "int8", "int4", "awq", "gptq", "gguf", "marlin",
    "w4a16", "w8a8",
];

/// Lowercase, dash-joined alphanumerics of one path segment. Colons join
/// like any other separator, so a namespace segment such as "hf:openai"
/// keeps its own identity instead of collapsing to its prefix.
fn normalize_agnostic_segment(segment: &str) -> String {
    segment
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

/// Spellings of the final path segment, stripped spellings first: a
/// digit-free serving tag after a colon ("model:thinking") drops the tag;
/// digit-bearing tags name concrete deployments with their own limits
/// ("Model:peft:262144") and stay part of the key. Quant tags are
/// additionally trimmed from the token tail.
fn normalize_agnostic_tail(segment: &str) -> Vec<String> {
    let stem = match segment.split_once(':') {
        Some((stem, tag)) if !tag.chars().any(|c| c.is_ascii_digit()) => stem,
        _ => segment,
    };
    let tokens: Vec<String> = stem
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect();
    if tokens.is_empty() {
        return vec![];
    }
    let mut variants = vec![tokens.join("-")];
    if tokens.len() > 1 && AGNOSTIC_STRIP_TAGS.contains(&tokens.last().expect("non-empty").as_str())
    {
        let stripped = tokens[..tokens.len() - 1].join("-");
        variants.push(stripped);
    }
    variants
}

/// A key plain enough to trust for matching: bare one-segment keys are
/// adjectives in real catalogs ("auto", "custom", "echo"), so they must
/// carry a version number to count as model-identifying.
fn agnostic_key_selectable(key: &str) -> bool {
    key.contains('/') || key.chars().any(|c| c.is_ascii_digit())
}

/// Normalized spellings a catalog entry registers under: each tail spelling
/// combined with the entry's upstream path.
fn agnostic_index_keys(key: &str) -> Vec<String> {
    let segments: Vec<&str> = key.split('/').collect();
    let (head, tail) = segments.split_at(segments.len() - 1);
    let head = head
        .iter()
        .map(|segment| normalize_agnostic_segment(segment))
        .collect::<Vec<_>>()
        .join("/");
    normalize_agnostic_tail(tail[0])
        .into_iter()
        .map(|tail| {
            if head.is_empty() {
                tail
            } else {
                format!("{}/{}", head, tail)
            }
        })
        .collect()
}

/// Candidate suffix paths for a gateway-republished model id, longest tail
/// spelling ordering first (the raw spelling outranks stripped spellings),
/// then progressively shorter path tails: the gateway namespace may prefix
/// the vendor path.
fn agnostic_key_candidates(model: &str) -> Vec<String> {
    let segments: Vec<&str> = model.split('/').collect();
    let (head, tail) = segments.split_at(segments.len() - 1);
    let head: Vec<String> = head
        .iter()
        .map(|segment| normalize_agnostic_segment(segment))
        .collect();
    let tails = normalize_agnostic_tail(tail[0]);
    let mut candidates = Vec::new();
    for start in 0..=head.len() {
        let prefix = head[start.min(head.len())..].join("/");
        for tail in &tails {
            let candidate = if prefix.is_empty() {
                tail.clone()
            } else {
                format!("{}/{}", prefix, tail)
            };
            if !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_duplicate_and_malformed_catalogs() {
        assert!(CanonicalModelRegistry::from_json("[]").is_err());
        let model = r#"{"id":"openai/test","name":"Test","tool_call":true}"#;
        assert!(CanonicalModelRegistry::from_json(&format!("[{model},{model}]")).is_err());
        assert!(CanonicalModelRegistry::from_json(
            r#"[{"id":"invalid","name":"Test","tool_call":true}]"#
        )
        .is_err());
    }

    fn registry_with(entries: &[(&str, usize)]) -> CanonicalModelRegistry {
        registry_with_output(
            &entries
                .iter()
                .map(|(id, context)| (*id, *context, None))
                .collect::<Vec<_>>(),
        )
    }

    fn registry_with_output(entries: &[(&str, usize, Option<usize>)]) -> CanonicalModelRegistry {
        let models = entries
            .iter()
            .map(|(id, context, output)| {
                let mut limit = serde_json::json!({"context": context});
                if let Some(output) = output {
                    limit["output"] = serde_json::json!(output);
                }
                serde_json::json!({
                    "id": id,
                    "name": id.rsplit('/').next().unwrap_or(id),
                    "tool_call": true,
                    "limit": limit,
                })
                .to_string()
            })
            .collect::<Vec<_>>()
            .join(",");
        CanonicalModelRegistry::from_json(&format!("[{models}]")).expect("valid catalog")
    }

    #[test]
    fn agnostic_context_limit_bridges_gateway_paths_and_quants() {
        let registry = registry_with(&[
            (
                "huggingface/meta-models/Muse-Spark-Open-816B-A42B",
                1_048_576,
            ),
            (
                "togetherai/meta-models/Muse-Spark-Open-816B-A42B",
                1_048_576,
            ),
        ]);

        // Gateway prefix + nested vendor path + serving quant tag.
        assert_eq!(
            registry.agnostic_context_limit("rits/meta-models/Muse-Spark-Open-816B-A42B-NVFP4"),
            Some(1_048_576)
        );
        // Serving variant tags never widen the match.
        assert_eq!(registry.agnostic_context_limit("unknown-model"), None);
    }

    #[test]
    fn agnostic_output_limit_bridges_gateway_paths_and_takes_the_smallest() {
        let registry = registry_with_output(&[
            (
                "deepinfra/thinkingmachines/Inkling-2-Small",
                1_048_576,
                Some(131_072),
            ),
            (
                "nebius/thinkingmachines/Inkling-2-Small",
                1_048_576,
                Some(1_048_576),
            ),
        ]);

        assert_eq!(
            registry.agnostic_output_limit("rits/thinkingmachines/Inkling-2-Small"),
            Some(131_072)
        );
        assert_eq!(registry.agnostic_output_limit("unknown-model"), None);
    }

    #[test]
    fn agnostic_output_limit_ignores_rows_with_unbounded_output() {
        // models.dev uses output == context to mean unbounded; such rows must
        // not widen the resolved cap.
        let registry = registry_with_output(&[(
            "thinkingmachines/thinkingmachines/Inkling-2-Small",
            1_048_576,
            Some(1_048_576),
        )]);

        assert_eq!(
            registry.agnostic_output_limit("rits/thinkingmachines/Inkling-2-Small"),
            None
        );
    }

    #[test]
    fn agnostic_context_limit_bridges_nested_vendor_paths() {
        let registry = registry_with(&[(
            "thinkingmachines/thinkingmachines/Inkling-2-Small",
            1_048_576,
        )]);

        // Nested vendor paths match with a gateway prefix on the request side.
        assert_eq!(
            registry.agnostic_context_limit("rits/thinkingmachines/Inkling-2-Small"),
            Some(1_048_576)
        );
        assert_eq!(
            registry.agnostic_context_limit("thinkingmachines/Inkling-2-Small"),
            Some(1_048_576)
        );
        assert_eq!(
            registry.agnostic_context_limit("thinkingmachines/Foo-9"),
            None
        );
    }

    #[test]
    fn raw_quant_spelling_outranks_the_stripped_fallback() {
        // The catalog carries both the quantized row and its base sibling: a
        // gateway id naming the quant tag must hit the exact row first, not
        // fall back to the unquantized key via tag stripping.
        let registry =
            registry_with(&[("vendor/model-2", 100_000), ("vendor/model-2-fp8", 32_000)]);
        assert_eq!(
            registry.agnostic_context_limit("gateway/vendor/model-2-fp8"),
            Some(32_000)
        );
    }

    #[test]
    fn agnostic_context_limit_resolves_the_smallest_published_limit() {
        // A conservative floor beats consensus: whatever window the smallest
        // host reports cannot overflow the real model window.
        let registry = registry_with(&[
            ("vendor-a/nested/served-2", 1_048_576),
            ("vendor-b/nested/served-2", 1_048_576),
            ("vendor-c/nested/served-2", 1_040_000),
        ]);

        assert_eq!(
            registry.agnostic_context_limit("gateway/nested/served-2"),
            Some(1_040_000)
        );
    }

    #[test]
    fn agnostic_context_limit_breaks_ties_conservatively() {
        let registry = registry_with(&[
            ("vendor-a/contested-2", 1_048_576),
            ("vendor-b/contested-2", 512_000),
        ]);

        assert_eq!(
            registry.agnostic_context_limit("gateway/contested-2"),
            Some(512_000)
        );
    }

    #[test]
    fn agnostic_context_limit_drops_digit_free_serving_tags_only() {
        let registry = registry_with(&[("vendor/thinking-3", 256_000)]);

        // Digit-free tags describe the weights served, not the window.
        assert_eq!(
            registry.agnostic_context_limit("gateway/thinking-3:thinking"),
            Some(256_000)
        );
        // Digit-bearing tags name concrete deployments; without their own
        // catalog row there is no safe answer, so the match refuses.
        assert_eq!(
            registry.agnostic_context_limit("gateway/thinking-3:peft:262144"),
            None
        );

        // With the deployment's own row, the tagged deployment matches
        // exactly instead of inheriting the base model's window.
        let registry = registry_with(&[
            ("vendor/thinking-3", 1_048_576),
            ("vendor/thinking-3:peft:262144", 262_144),
        ]);
        assert_eq!(
            registry.agnostic_context_limit("gateway/thinking-3:peft:262144"),
            Some(262_144)
        );
        assert_eq!(
            registry.agnostic_context_limit("gateway/vendor/thinking-3"),
            Some(1_048_576)
        );
    }

    #[test]
    fn agnostic_context_limit_requires_versions_on_bare_names() {
        let registry = registry_with(&[
            ("generic-journal/custom", 128_000),
            ("vendor-lab/gpt-9", 4_096),
        ]);

        // Bare adjectives never match, with or without the route prefix.
        assert_eq!(registry.agnostic_context_limit("gateway/custom"), None);
        assert_eq!(registry.agnostic_context_limit("custom"), None);
        // Bare names carrying a version do match.
        assert_eq!(
            registry.agnostic_context_limit("gateway/gpt-9"),
            Some(4_096)
        );
    }

    #[test]
    fn agnostic_context_limit_keeps_namespaced_colon_segments_intact() {
        let registry = registry_with(&[("synthetic/hf:openai/gpt-oss-120b", 90_000)]);

        // Colon-tagged namespace segments keep their identity...
        assert_eq!(
            registry.agnostic_context_limit("synthetic/hf:openai/gpt-oss-120b"),
            Some(90_000)
        );
        // ...instead of collapsing every "hf:*" entry onto a short "hf" key.
        let noisy = registry_with(&[
            ("synthetic/hf:openai/gpt-oss-120b", 90_000),
            ("synthetic/hf:qwen/qwen3.8-27b", 131_072),
        ]);
        assert_eq!(
            noisy.agnostic_context_limit("gateway/hf:anthropic/claude-quant"),
            None
        );
    }

    #[test]
    fn agnostic_context_limit_keeps_unusual_fine_tunes_distinct() {
        // Behavioral variants publish their own (smaller) windows and must
        // not inherit their base model's limit.
        let registry = registry_with(&[
            ("zai/glm-5.3", 1_000_000),
            ("some-host/glm-5.3-uncensored", 262_144),
        ]);
        assert_eq!(
            registry.agnostic_context_limit("gateway/glm-5.3-uncensored"),
            Some(262_144)
        );
        assert_eq!(
            registry.agnostic_context_limit("gateway/glm-5.3"),
            Some(1_000_000)
        );
    }
}
