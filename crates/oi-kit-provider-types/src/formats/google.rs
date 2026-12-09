use crate::conversation::token_usage::{ProviderUsage, Usage};
use crate::documents::{
    document_media_type_is_supported, unsupported_document_text, UNSUPPORTED_MEDIA_TYPE_REASON,
};
use crate::errors::ProviderError;
use crate::formats::openai::{
    is_valid_function_name, output_token_limit_marker, output_token_limit_tool_error,
    sanitize_function_name,
};
use crate::maybe_send::MaybeSend;
use crate::mcp_utils::{extract_text_from_resource, format_tool_result_error};
use crate::model::ModelConfig;
use crate::thinking::ThinkingEffort;
use anyhow::Result;
use rmcp::model::{
    object, CallToolRequestParams, ContentBlock, ErrorCode, ErrorData, ResourceContents, Role, Tool,
};
use serde::Serialize;
use std::borrow::Cow;
use uuid::Uuid;

use crate::conversation::message::{Message, MessageContentBlock, ProviderMetadata};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub const THOUGHT_SIGNATURE_KEY: &str = "thoughtSignature";
const SYNTHETIC_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";
const DEFAULT_THINKING_BUDGET: i32 = 8192;
const MAX_TOKENS: &str = "MAX_TOKENS";

pub fn metadata_with_signature(signature: &str) -> ProviderMetadata {
    let mut map = ProviderMetadata::new();
    map.insert(THOUGHT_SIGNATURE_KEY.to_string(), json!(signature));
    map
}

pub fn get_thought_signature(metadata: &Option<ProviderMetadata>) -> Option<&str> {
    metadata
        .as_ref()
        .and_then(|m| m.get(THOUGHT_SIGNATURE_KEY))
        .and_then(|v| v.as_str())
}

fn tool_name_for_response<'a>(
    tool_names: &'a HashMap<String, String>,
    fallback_tool_names: &'a HashMap<String, (usize, String)>,
    response_id: &'a str,
) -> &'a str {
    tool_names
        .get(response_id)
        .map(String::as_str)
        .or_else(|| {
            fallback_tool_names
                .get(response_id)
                .filter(|(count, _)| *count == 1)
                .map(|(_, name)| name.as_str())
        })
        .unwrap_or(response_id)
}

fn is_user_loop_boundary(message: &Message) -> bool {
    message.role == Role::User
        && message
            .content
            .iter()
            .any(|content| !matches!(content, MessageContentBlock::ToolResponse(_)))
}

fn insert_thought_signature(part: &mut Map<String, Value>, signature: &str) {
    part.insert(THOUGHT_SIGNATURE_KEY.to_string(), json!(signature));
}

fn build_function_response_part(
    id: &str,
    name: &str,
    text: String,
    media: Vec<Value>,
) -> Map<String, Value> {
    let mut part = Map::new();
    let mut function_response = Map::new();
    function_response.insert("id".to_string(), json!(id));
    function_response.insert("name".to_string(), json!(name));
    function_response.insert("response".to_string(), json!({"content": {"text": text}}));
    if !media.is_empty() {
        function_response.insert("parts".to_string(), json!(media));
    }
    part.insert("functionResponse".to_string(), json!(function_response));
    part
}

/// Convert internal Message format to Google's API message specification
pub fn format_messages(messages: &[Message], nested_function_response_media: bool) -> Vec<Value> {
    let filtered: Vec<_> = messages
        .iter()
        .filter(|m| m.is_agent_visible())
        .filter(|message| {
            message.content.iter().any(|content| {
                !matches!(
                    content,
                    MessageContentBlock::ToolConfirmationRequest(_)
                        | MessageContentBlock::ActionRequired(_)
                )
            })
        })
        .collect();

    // Last-resort names for response ids that never matched a request in the
    // conversation. Ambiguous reuses are dropped: an id used by several calls
    // says nothing about which one a stray response belongs to, and guessing
    // from a *future* call scrambles the call/result pairing.
    let mut fallback_tool_names: HashMap<String, (usize, String)> = HashMap::new();
    for (id, name) in filtered
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|content| match content {
            MessageContentBlock::ToolRequest(request) => request
                .tool_call
                .as_ref()
                .ok()
                .map(|tool_call| (request.id.as_str(), sanitize_function_name(&tool_call.name))),
            _ => None,
        })
    {
        fallback_tool_names
            .entry(id.to_string())
            .and_modify(|(count, _)| *count += 1)
            .or_insert((1, name));
    }

    // Record names as we walk the conversation so a reused tool-call id
    // resolves to the nearest preceding request, not a later overwrite.
    let mut tool_names: HashMap<String, String> = HashMap::new();

    let active_loop_start_idx = filtered
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| is_user_loop_boundary(m))
        .map(|(i, _)| i);

    // A user message mixing regular content with tool responses can't be
    // rendered faithfully as-is: the tool response must stay adjacent to the
    // model call it answers. Split it so the response renders first, then the
    // remaining content; the coalescer inserts any needed alternation bridge
    // after the response.
    let entries: Vec<(usize, std::borrow::Cow<'_, Message>)> = filtered
        .iter()
        .enumerate()
        .flat_map(|(idx, &message)| {
            let has_response = message
                .content
                .iter()
                .any(|c| matches!(c, MessageContentBlock::ToolResponse(_)));
            let has_other = message
                .content
                .iter()
                .any(|c| !matches!(c, MessageContentBlock::ToolResponse(_)));
            if message.role != Role::User || !has_response || !has_other {
                return vec![(idx, std::borrow::Cow::Borrowed(message))];
            }
            let mut response = Message::new(Role::User, message.created, Vec::new());
            let mut rest = Message::new(Role::User, message.created, Vec::new());
            response.metadata = message.metadata.clone();
            rest.metadata = message.metadata.clone();
            for block in message.content.iter().cloned() {
                match block {
                    MessageContentBlock::ToolResponse(_) => response.content.push(block),
                    _ => rest.content.push(block),
                }
            }
            vec![
                (idx, std::borrow::Cow::Owned(response)),
                (idx, std::borrow::Cow::Owned(rest)),
            ]
        })
        .collect();

    let mut raw_contents: Vec<Value> = Vec::new();
    for (idx, message) in entries {
        let role = if message.role == Role::User {
            "user"
        } else {
            "model"
        };
        // Only the model calls in the active loop carry signatures.
        let include_signature = active_loop_start_idx.is_none_or(|start_idx| idx >= start_idx);
        let mut parts = Vec::new();
        for message_content in message.content.iter() {
            match message_content {
                MessageContentBlock::Text(text) => {
                    if !text.text.is_empty() {
                        parts.push(json!({"text": text.text}));
                    }
                }
                MessageContentBlock::ToolRequest(request) => match &request.tool_call {
                    Ok(tool_call) => {
                        let name = sanitize_function_name(&tool_call.name);
                        tool_names.insert(request.id.clone(), name.clone());

                        let mut function_call_part = Map::new();
                        function_call_part.insert("id".to_string(), json!(request.id));
                        function_call_part.insert("name".to_string(), json!(name));

                        if let Some(args) = &tool_call.arguments {
                            if !args.is_empty() {
                                function_call_part.insert("args".to_string(), args.clone().into());
                            }
                        }

                        let mut part = Map::new();
                        part.insert("functionCall".to_string(), json!(function_call_part));

                        if include_signature && message.role != Role::User {
                            if let Some(signature) = get_thought_signature(&request.metadata) {
                                insert_thought_signature(&mut part, signature);
                            } else {
                                // Assigned to the first unsigned call of the
                                // *final coalesced* model turn, not of this
                                // raw message — coalescing can merge calls
                                // from several assistant messages into one turn.
                                part.insert("__needs_synthetic".to_string(), json!(true));
                            }
                        }

                        parts.push(json!(part));
                    }
                    Err(e) => {
                        parts.push(json!({"text":format!("Error: {}", e)}));
                    }
                },
                MessageContentBlock::ToolResponse(response) => match &response.tool_result {
                    Ok(result) => {
                        let mut tool_content = Vec::new();
                        let mut media = Vec::new();
                        for content in result.content.iter().cloned() {
                            let inline = match &content {
                                ContentBlock::Image(image) => {
                                    Some((image.mime_type.clone(), image.data.clone()))
                                }
                                ContentBlock::Resource(embedded) => match &embedded.resource {
                                    ResourceContents::BlobResourceContents {
                                        blob,
                                        mime_type,
                                        ..
                                    } => mime_type
                                        .clone()
                                        .filter(|m| !m.is_empty())
                                        .map(|mime| (mime, blob.clone())),
                                    _ => None,
                                },
                                _ => None,
                            };
                            match inline {
                                Some((mime, data)) if nested_function_response_media => {
                                    media.push(json!({
                                        "inlineData": {"mimeType": mime, "data": data}
                                    }));
                                }
                                Some((mime, data)) => {
                                    parts.push(json!({
                                        "inline_data": {"mime_type": mime, "data": data}
                                    }));
                                }
                                None => tool_content.push(content),
                            }
                        }
                        let mut text = tool_content
                            .iter()
                            .filter_map(|c| match c {
                                ContentBlock::Text(t) => Some(t.text.clone()),
                                ContentBlock::Resource(raw_embedded_resource) => Some(
                                    extract_text_from_resource(&raw_embedded_resource.resource),
                                ),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");

                        if text.is_empty() {
                            text = "Tool call is done.".to_string();
                        }
                        let name =
                            tool_name_for_response(&tool_names, &fallback_tool_names, &response.id);
                        let part = build_function_response_part(&response.id, name, text, media);
                        parts.push(json!(part));
                    }
                    Err(e) => {
                        let name =
                            tool_name_for_response(&tool_names, &fallback_tool_names, &response.id);
                        let part = build_function_response_part(
                            &response.id,
                            name,
                            format!("Error: {}", format_tool_result_error(e)),
                            Vec::new(),
                        );
                        parts.push(json!(part));
                    }
                },
                MessageContentBlock::Thinking(_) => {}
                MessageContentBlock::Image(image) => {
                    parts.push(json!({
                        "inline_data": {
                            "mime_type": image.mime_type,
                            "data": image.data,
                        }
                    }));
                }
                MessageContentBlock::Document(document) => {
                    if document_media_type_is_supported(&document.mime_type) {
                        parts.push(json!({
                            "inline_data": {
                                "mime_type": document.mime_type,
                                "data": document.data,
                            }
                        }));
                    } else {
                        parts.push(json!({
                                "text": unsupported_document_text(document, UNSUPPORTED_MEDIA_TYPE_REASON)
                            }));
                    }
                }

                _ => {}
            }
        }
        if !parts.is_empty() {
            raw_contents.push(json!({"role": role, "parts": parts}));
        }
    }

    let mut coalesced: Vec<Value> = Vec::new();
    for mut item in raw_contents {
        let Some(role) = item
            .get("role")
            .and_then(|r| r.as_str())
            .map(|s| s.to_string())
        else {
            continue;
        };
        let Some(parts) = item
            .get_mut("parts")
            .and_then(|p| p.as_array_mut())
            .map(std::mem::take)
        else {
            continue;
        };

        if let Some(last) = coalesced.last_mut() {
            if last.get("role").and_then(|r| r.as_str()) == Some(&role) {
                if role == "user" {
                    let last_has_fn_response = last
                        .get("parts")
                        .and_then(|p| p.as_array())
                        .map(|arr| {
                            arr.iter()
                                .any(|part| part.get("functionResponse").is_some())
                        })
                        .unwrap_or(false);
                    let item_has_fn_response = parts
                        .iter()
                        .any(|part| part.get("functionResponse").is_some());

                    if last_has_fn_response != item_has_fn_response {
                        // Google Gemini forbids mixing `functionResponse` and regular text
                        // in the same user turn, and also forbids consecutive same-role turns.
                        // Insert an intermediate model turn to bridge them and preserve strict
                        // alternation. The acknowledgment only makes sense once a response arrived;
                        // in the other direction the bridge is a placeholder.
                        let bridge = if item_has_fn_response {
                            "..."
                        } else {
                            "I have received the tool output."
                        };
                        coalesced.push(json!({
                            "role": "model",
                            "parts": [{"text": bridge}]
                        }));
                        coalesced.push(json!({"role": role, "parts": parts}));
                        continue;
                    }
                }

                if let Some(last_parts) = last.get_mut("parts").and_then(|p| p.as_array_mut()) {
                    last_parts.extend(parts);
                    continue;
                }
            }
        }

        coalesced.push(json!({"role": role, "parts": parts}));
    }

    // Synthetic signatures go on the first *unsigned* function call of each
    // *final* model turn; a signed first call still consumes the slot. Real
    // per-part signatures are preserved. Sign-off can't
    // happen during the raw pass: coalescing merges parallel calls that were
    // split across raw messages into one turn.
    for entry in &mut coalesced {
        let is_model = entry.get("role").and_then(|r| r.as_str()) == Some("model");
        let Some(parts) = entry.get_mut("parts").and_then(|p| p.as_array_mut()) else {
            continue;
        };
        let mut synthetic_available = is_model;
        for part in parts {
            let Some(obj) = part.as_object_mut() else {
                continue;
            };
            if obj.get("functionCall").is_none() {
                continue;
            }
            let had_marker = obj.remove("__needs_synthetic").is_some();
            if synthetic_available {
                synthetic_available = false;
                if had_marker && obj.get(THOUGHT_SIGNATURE_KEY).is_none() {
                    obj.insert(
                        THOUGHT_SIGNATURE_KEY.to_string(),
                        json!(SYNTHETIC_THOUGHT_SIGNATURE),
                    );
                }
            }
        }
    }

    coalesced
}

pub fn format_tools(tools: &[Tool]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut parameters = Map::new();
            parameters.insert("name".to_string(), json!(tool.name));
            parameters.insert("description".to_string(), json!(tool.description));

            // Use parametersJsonSchema which supports full JSON Schema including $ref/$defs
            if tool
                .input_schema
                .get("properties")
                .and_then(|v| v.as_object())
                .is_some_and(|p| !p.is_empty())
            {
                parameters.insert("parametersJsonSchema".to_string(), json!(tool.input_schema));
            }
            json!(parameters)
        })
        .collect()
}

fn process_response_part(
    part: &Value,
    last_signature: &mut Option<String>,
    output_token_limit_reached: bool,
) -> Option<MessageContentBlock> {
    let signature = part.get(THOUGHT_SIGNATURE_KEY).and_then(|v| v.as_str());
    let is_thought = part
        .get("thought")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);

    if let Some(sig) = signature {
        *last_signature = Some(sig.to_string());
    }

    let text_value = part.get("text");
    if let Some(text) = text_value.and_then(|v| v.as_str()) {
        if text.is_empty() {
            return None;
        }
        if is_thought {
            match signature {
                Some(sig) => Some(MessageContentBlock::thinking(
                    text.to_string(),
                    sig.to_string(),
                )),
                None => Some(MessageContentBlock::thinking(text.to_string(), "")),
            }
        } else {
            Some(MessageContentBlock::text(text.to_string()))
        }
    } else if text_value.is_some() {
        tracing::warn!(
            "Google response part has 'text' field but it's not a string: {:?}",
            text_value
        );
        None
    } else if let Some(function_call) = part.get("functionCall") {
        // Gemini signs only the first functionCall of a parallel batch.
        let thought_signature = last_signature.take();
        let id = function_call
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let name = function_call["name"].as_str().unwrap_or_default();

        if output_token_limit_reached {
            let error = output_token_limit_tool_error(name, &id);
            return Some(MessageContentBlock::tool_request(id, Err(error)));
        }

        if !is_valid_function_name(name) {
            let error = ErrorData {
                code: ErrorCode::INVALID_REQUEST,
                message: Cow::from(format!(
                    "The provided function name '{}' had invalid characters, it must match this regex [a-zA-Z0-9_-]+",
                    name
                )),
                data: None,
            };
            Some(MessageContentBlock::tool_request(id, Err(error)))
        } else {
            let arguments = function_call
                .get("args")
                .map(|params| object(params.clone()));
            let metadata = thought_signature.as_deref().map(metadata_with_signature);

            Some(MessageContentBlock::tool_request_with_metadata(
                id,
                Ok({
                    let mut params = CallToolRequestParams::new(name.to_string());
                    if let Some(args) = arguments {
                        params = params.with_arguments(args);
                    }
                    params
                }),
                metadata.as_ref(),
            ))
        }
    } else {
        None
    }
}

fn first_candidate(response: &Value) -> Option<&Value> {
    response.get("candidates")?.as_array()?.first()
}

fn finish_reason(candidate: &Value) -> Option<&str> {
    candidate.get("finishReason")?.as_str()
}

pub fn response_to_message(response: Value) -> Result<Message> {
    let candidate = first_candidate(&response);
    let reason = candidate.and_then(finish_reason);

    if let Some(reason) = reason {
        if matches!(
            reason,
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
        ) {
            return Err(ProviderError::Refusal {
                details: format!(
                    "Google Gemini blocked the response due to finish reason: {reason}"
                ),
                category: Some(reason.to_string()),
            }
            .into());
        }
    }

    let output_token_limit_reached = reason == Some(MAX_TOKENS);
    let parts = candidate
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array);

    let mut last_signature = None;
    let mut has_tool_call = false;
    let mut content: Vec<MessageContentBlock> = parts
        .into_iter()
        .flatten()
        .filter_map(|part| {
            if part.get("functionCall").is_some() {
                has_tool_call = true;
            }
            process_response_part(part, &mut last_signature, output_token_limit_reached)
        })
        .collect();

    if reason == Some("MALFORMED_FUNCTION_CALL") && !has_tool_call {
        let error = ErrorData::new(
            ErrorCode::INVALID_REQUEST,
            "The model attempted to call a function, but the call was malformed or could not be parsed by Google Gemini. Please retry the function call with valid arguments.".to_string(),
            None,
        );
        content.push(MessageContentBlock::tool_request(
            Uuid::new_v4().to_string(),
            Err(error),
        ));
    }

    let mut message = Message::new(Role::Assistant, chrono::Utc::now().timestamp(), content);
    message.metadata.output_token_limit_reached = output_token_limit_reached;
    Ok(message)
}

/// Extract usage information from Google's API response
pub fn get_usage(data: &Value) -> Result<Usage> {
    if let Some(usage_meta_data) = data.get("usageMetadata") {
        let input_tokens = usage_meta_data
            .get("promptTokenCount")
            .and_then(|v| v.as_i64());
        // `candidatesTokenCount` is the visible output; thinking models
        // (Gemini 2.5/3) report reasoning tokens separately in
        // `thoughtsTokenCount`, and per the API spec `totalTokenCount` =
        // prompt + thoughts + candidates. Fold thoughts into `output_tokens` so
        // the record reconciles (input + output == total) and cost, which
        // Google bills at the output rate, is correct -- matching the OpenAI
        // (completion_tokens includes reasoning) and Anthropic (output_tokens
        // includes thinking) adapters.
        let candidates_tokens = usage_meta_data
            .get("candidatesTokenCount")
            .and_then(|v| v.as_i64());
        let thoughts_tokens = usage_meta_data
            .get("thoughtsTokenCount")
            .and_then(|v| v.as_i64());
        let output_tokens = match (candidates_tokens, thoughts_tokens) {
            (None, None) => None,
            (candidates, thoughts) => Some(
                candidates
                    .unwrap_or(0)
                    .saturating_add(thoughts.unwrap_or(0)),
            ),
        };
        let total_tokens = usage_meta_data
            .get("totalTokenCount")
            .and_then(|v| v.as_i64());
        // promptTokenCount already includes cachedContentTokenCount
        let cached_tokens = usage_meta_data
            .get("cachedContentTokenCount")
            .and_then(|v| v.as_i64());
        Ok(Usage::new(input_tokens, output_tokens, total_tokens)
            .with_cache_tokens(cached_tokens, None))
    } else {
        tracing::debug!(
            "Failed to get usage data: {}",
            ProviderError::UsageError("No usage data found in response".to_string())
        );
        // If no usage data, return None for all values
        Ok(Usage::new(None, None, None))
    }
}

pub fn response_to_streaming_message<S>(
    mut stream: S,
) -> impl futures::Stream<Item = anyhow::Result<(Option<Message>, Option<ProviderUsage>)>> + 'static
where
    S: futures::Stream<Item = anyhow::Result<String>> + Unpin + MaybeSend + 'static,
{
    use async_stream::try_stream;
    use futures::StreamExt;

    try_stream! {
        let mut final_usage: Option<ProviderUsage> = None;
        let mut last_signature: Option<String> = None;
        let stream_id = Uuid::new_v4().to_string();
        let mut incomplete_data: Option<String> = None;
        let mut last_finish_reason: Option<String> = None;
        let mut last_response_id: Option<String> = None;
        let mut output_token_limit_reached = false;
        // The finish reason can arrive after a function call. Hold the call and the
        // following parts until then so a truncated call cannot be emitted as valid.
        let mut buffered_parts = Vec::new();
        let mut has_emitted_tool_call = false;

        let stream_error = loop {
            let line = match stream.next().await {
                Some(Ok(line)) => line,
                Some(Err(error)) => break Some(error),
                None => break None,
            };

            if line.trim().is_empty() {
                continue;
            }

            let data_part = if line.starts_with("data: ") {
                line.strip_prefix("data: ").unwrap()
            } else if line.starts_with("event:") || line.starts_with("id:") || line.starts_with("retry:") {
                continue;
            } else if incomplete_data.is_some() {
                &line
            } else {
                continue;
            };

            if data_part.trim() == "[DONE]" {
                break None;
            }

            let chunk: Value = if let Some(ref mut incomplete) = incomplete_data {
                incomplete.push_str(data_part);
                match serde_json::from_str(incomplete) {
                    Ok(v) => {
                        incomplete_data = None;
                        v
                    }
                    Err(e) => {
                        if e.is_eof() {
                            continue;
                        }
                        tracing::warn!("Failed to parse streaming chunk: {}", e);
                        incomplete_data = None;
                        continue;
                    }
                }
            } else {
                match serde_json::from_str(data_part) {
                    Ok(v) => v,
                    Err(e) => {
                        if e.is_eof() {
                            incomplete_data = Some(data_part.to_string());
                            continue;
                        }
                        tracing::warn!("Failed to parse streaming chunk: {}", e);
                        continue;
                    }
                }
            };

            if let Some(error) = chunk.get("error") {
                let message = error
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("Unknown error");
                let status = error
                    .get("status")
                    .and_then(|s| s.as_str())
                    .unwrap_or("UNKNOWN");
                break Some(ProviderError::RequestFailed(format!(
                    "Google API error ({status}): {message}"
                )).into());
            }

            if let Ok(usage) = get_usage(&chunk) {
                if usage.input_tokens.is_some() || usage.output_tokens.is_some() {
                    let model = chunk.get("modelVersion")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string();
                    final_usage = Some(ProviderUsage::new(model, usage));
                }
            }

            if let Some(response_id) = chunk.get("responseId").and_then(|v| v.as_str()) {
                last_response_id = Some(response_id.to_string());
            }

            let candidate = first_candidate(&chunk);
            if let Some(reason) = candidate.and_then(finish_reason) {
                last_finish_reason = Some(reason.to_string());
                output_token_limit_reached |= reason == MAX_TOKENS;
            }

            let parts = candidate
                .and_then(|c| c.get("content"))
                .and_then(|c| c.get("parts"))
                .and_then(|p| p.as_array());

            if let Some(parts) = parts {
                for part in parts {
                    if part.get("functionCall").is_some() {
                        has_emitted_tool_call = true;
                    }
                    if !buffered_parts.is_empty() || part.get("functionCall").is_some() {
                        buffered_parts.push(part.clone());
                    } else if let Some(content) =
                        process_response_part(part, &mut last_signature, output_token_limit_reached)
                    {
                        let message = Message::assistant().with_content(content).with_id(stream_id.clone());
                        yield (Some(message), None);
                    }
                }
            }
        };

        let is_refusal = last_finish_reason.as_deref().is_some_and(|reason| {
            matches!(
                reason,
                "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
            )
        });

        for part in buffered_parts {
            if (stream_error.is_some() || is_refusal) && part.get("functionCall").is_some() {
                continue;
            }
            if let Some(content) =
                process_response_part(&part, &mut last_signature, output_token_limit_reached)
            {
                let message = Message::assistant().with_content(content).with_id(stream_id.clone());
                yield (Some(message), None);
            }
        }

        if output_token_limit_reached {
            yield (Some(output_token_limit_marker(Some(stream_id.clone()))), None);
        }

        if let Some(error) = stream_error {
            Err::<(), _>(error)?;
        }

        if last_finish_reason.as_deref() == Some("MALFORMED_FUNCTION_CALL") && !has_emitted_tool_call {
            let error = ErrorData::new(
                ErrorCode::INVALID_REQUEST,
                "The model attempted to call a function, but the call was malformed or could not be parsed by Google Gemini. Please retry the function call with valid arguments.".to_string(),
                None,
            );
            let message = Message::new(
                Role::Assistant,
                chrono::Utc::now().timestamp(),
                vec![MessageContentBlock::tool_request(
                    Uuid::new_v4().to_string(),
                    Err(error),
                )],
            ).with_id(stream_id.clone());
            yield (Some(message), None);
        }

        if let Some(mut usage) = final_usage {
            if let Some(reason) = last_finish_reason.clone() {
                usage.finish_reasons = Some(vec![reason]);
            }
            usage.response_id = last_response_id;
            yield (None, Some(usage));
        }

        if let Some(reason) = last_finish_reason {
            if matches!(
                reason.as_str(),
                "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
            ) {
                Err(ProviderError::Refusal {
                    details: format!(
                        "Google Gemini blocked the response due to finish reason: {reason}"
                    ),
                    category: Some(reason),
                })?;
            }
        }
    }
}

#[derive(Serialize)]
struct TextPart<'a> {
    text: &'a str,
}

#[derive(Serialize)]
struct SystemInstruction<'a> {
    parts: [TextPart<'a>; 1],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ToolsWrapper {
    function_declarations: Vec<Value>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<ThinkingConfig>,
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum ThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl ThinkingLevel {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::Xhigh),
            _ => None,
        }
    }
}

/// Gemini 3 replaced `thinkingBudget` with `thinkingLevel`, and later
/// generations keep it, so any major version from 3 up takes the level path.
fn uses_thinking_level(model_name: &str) -> bool {
    let name = model_name.to_lowercase();
    let name = name.rsplit('/').next().unwrap_or(&name);
    name.strip_prefix("gemini-")
        .map(|rest| {
            rest.chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
        })
        .and_then(|major| major.parse::<u32>().ok())
        .is_some_and(|major| major >= 3)
}

/// The catalog lists each model's levels (not every Gemini 4 model has
/// `xhigh`); without a catalog entry only the levels every thinking-level
/// model accepts are assumed.
fn supports_thinking_level(model_name: &str, level: &str) -> bool {
    match crate::canonical::maybe_get_canonical_model("google", model_name)
        .and_then(|model| model.reasoning_efforts)
    {
        Some(levels) => levels.iter().any(|value| value == level),
        None if model_name.to_lowercase().starts_with("gemini-3-pro") => {
            ["low", "high"].contains(&level)
        }
        None => ["low", "medium", "high"].contains(&level),
    }
}

fn thinking_level_for_effort(model_name: &str, effort: ThinkingEffort) -> Option<ThinkingLevel> {
    let preferred: &[&str] = match effort {
        ThinkingEffort::Off => &["minimal"],
        ThinkingEffort::Low => &["low", "minimal", "medium", "high"],
        ThinkingEffort::Medium => &["medium", "low", "high"],
        ThinkingEffort::High => &["high", "medium", "xhigh", "low"],
        ThinkingEffort::Max => &["xhigh", "high", "medium", "low"],
    };
    preferred
        .iter()
        .find(|level| supports_thinking_level(model_name, level))
        .and_then(|level| ThinkingLevel::parse(level))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ThinkingConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_level: Option<ThinkingLevel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_budget: Option<i32>,
    include_thoughts: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GoogleRequest<'a> {
    system_instruction: SystemInstruction<'a>,
    contents: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<ToolsWrapper>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GenerationConfig>,
}

fn get_thinking_config(
    model_config: &ModelConfig,
    thinking_budget: Option<i32>,
) -> Option<ThinkingConfig> {
    if model_config.reasoning == Some(false)
        || model_config.thinking_effort() == Some(ThinkingEffort::Off)
    {
        if uses_thinking_level(&model_config.model_name) {
            return thinking_level_for_effort(&model_config.model_name, ThinkingEffort::Off).map(
                |level| ThinkingConfig {
                    thinking_level: Some(level),
                    thinking_budget: None,
                    include_thoughts: false,
                },
            );
        }
        // Gemini 2.5 Flash defaults to dynamic thinking; only an explicit budget
        // of 0 turns it off. Other families can't be disabled, so leave them unset.
        if model_config
            .model_name
            .to_lowercase()
            .starts_with("gemini-2.5-flash")
        {
            return Some(ThinkingConfig {
                thinking_level: None,
                thinking_budget: Some(0),
                include_thoughts: false,
            });
        }
        return None;
    }
    let is_thinking_level_model = uses_thinking_level(&model_config.model_name);
    let is_gemini_25 = model_config
        .model_name
        .to_lowercase()
        .starts_with("gemini-2.5");
    if !is_thinking_level_model && !is_gemini_25 {
        return None;
    }

    if is_thinking_level_model {
        let effort = model_config
            .thinking_effort()
            .unwrap_or(ThinkingEffort::Off);
        if effort == ThinkingEffort::Off {
            return None;
        }

        thinking_level_for_effort(&model_config.model_name, effort).map(|level| ThinkingConfig {
            thinking_level: Some(level),
            thinking_budget: None,
            include_thoughts: true,
        })
    } else {
        let thinking_budget = match model_config
            .request_param::<i32>("thinking_budget")
            .or(thinking_budget)
        {
            Some(budget) if budget >= 0 => budget,
            Some(budget) => {
                tracing::warn!(
                    "Invalid thinking budget '{}' for model '{}'. Must be >= 0. Using '{}'.",
                    budget,
                    model_config.model_name,
                    DEFAULT_THINKING_BUDGET,
                );
                DEFAULT_THINKING_BUDGET
            }
            None => DEFAULT_THINKING_BUDGET,
        };
        Some(ThinkingConfig {
            thinking_level: None,
            thinking_budget: Some(thinking_budget),
            include_thoughts: true,
        })
    }
}

pub fn create_request(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
) -> Result<Value> {
    create_request_impl(model_config, system, messages, tools, None)
}

pub fn create_request_with_thinking_budget(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
    thinking_budget: Option<i32>,
) -> Result<Value> {
    create_request_impl(model_config, system, messages, tools, thinking_budget)
}

fn create_request_impl(
    model_config: &ModelConfig,
    system: &str,
    messages: &[Message],
    tools: &[Tool],
    thinking_budget: Option<i32>,
) -> Result<Value> {
    let tools_wrapper = if tools.is_empty() {
        None
    } else {
        Some(ToolsWrapper {
            function_declarations: format_tools(tools),
        })
    };

    let thinking_config = get_thinking_config(model_config, thinking_budget);
    let temperature = (!uses_thinking_level(&model_config.model_name))
        .then(|| model_config.temperature.map(|t| t as f64))
        .flatten();

    let generation_config = Some(GenerationConfig {
        temperature,
        max_output_tokens: Some(model_config.max_output_tokens()),
        thinking_config,
    });

    let request = GoogleRequest {
        system_instruction: SystemInstruction {
            parts: [TextPart { text: system }],
        },
        contents: format_messages(messages, uses_thinking_level(&model_config.model_name)),
        tools: tools_wrapper,
        generation_config,
    };

    Ok(serde_json::to_value(request)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::message::Message;
    use rmcp::model::{CallToolRequestParams, CallToolResult};
    use rmcp::{model::ContentBlock, object};
    use serde_json::json;
    use std::collections::HashMap;

    fn set_up_text_message(text: &str, role: Role) -> Message {
        Message::new(role, 0, vec![MessageContentBlock::text(text.to_string())])
    }

    fn set_up_tool_request_message(id: &str, tool_call: CallToolRequestParams) -> Message {
        Message::new(
            Role::User,
            0,
            vec![MessageContentBlock::tool_request(
                id.to_string(),
                Ok(tool_call),
            )],
        )
    }

    fn set_up_action_required_message(id: &str, tool_call: CallToolRequestParams) -> Message {
        Message::new(
            Role::User,
            0,
            vec![MessageContentBlock::action_required(
                id.to_string(),
                tool_call.name.to_string().clone(),
                tool_call.arguments.unwrap_or_default().clone(),
                Some("goose would like to call the above tool. Allow? (y/n):".to_string()),
            )],
        )
    }

    fn set_up_tool_response_message(id: &str, tool_response: Vec<ContentBlock>) -> Message {
        Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_response(
                id.to_string(),
                Ok(CallToolResult::success(tool_response)),
            )],
        )
    }

    #[test]
    fn test_get_usage() {
        let data = json!({
            "usageMetadata": {
                "promptTokenCount": 1,
                "candidatesTokenCount": 2,
                "totalTokenCount": 3
            }
        });
        let usage = get_usage(&data).unwrap();
        assert_eq!(usage.input_tokens, Some(1));
        assert_eq!(usage.output_tokens, Some(2));
        assert_eq!(usage.total_tokens, Some(3));
        assert_eq!(usage.cache_read_input_tokens, None);
        assert_eq!(usage.cache_write_input_tokens, None);
    }

    #[test]
    fn test_get_usage_with_cached_content() {
        let data = json!({
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 20,
                "totalTokenCount": 120,
                "cachedContentTokenCount": 80
            }
        });
        let usage = get_usage(&data).unwrap();
        assert_eq!(usage.input_tokens, Some(100));
        assert_eq!(usage.output_tokens, Some(20));
        assert_eq!(usage.total_tokens, Some(120));
        assert_eq!(usage.cache_read_input_tokens, Some(80));
        assert_eq!(usage.cache_write_input_tokens, None);
    }

    #[test]
    fn test_get_usage_includes_thinking_tokens() {
        // Gemini thinking models (2.5/3, the goose defaults) report reasoning
        // tokens separately in `thoughtsTokenCount`, and per the API spec
        // `totalTokenCount` = prompt + thoughts + candidates. `output_tokens`
        // must include thoughts so the record reconciles (input + output ==
        // total) and cost, which Google bills at the output rate, is correct --
        // matching the OpenAI (completion_tokens includes reasoning) and
        // Anthropic (output_tokens includes thinking) adapters.
        let data = json!({
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 50,
                "thoughtsTokenCount": 200,
                "totalTokenCount": 350
            }
        });
        let usage = get_usage(&data).unwrap();
        assert_eq!(usage.input_tokens, Some(100));
        assert_eq!(usage.output_tokens, Some(250));
        assert_eq!(usage.total_tokens, Some(350));
        assert_eq!(
            usage.input_tokens.unwrap() + usage.output_tokens.unwrap(),
            usage.total_tokens.unwrap(),
        );
    }

    #[test]
    fn test_message_to_google_spec_text_message() {
        let messages = vec![
            set_up_text_message("Hello", Role::User),
            set_up_text_message("World", Role::Assistant),
        ];
        let payload = format_messages(&messages, false);
        assert_eq!(payload.len(), 2);
        assert_eq!(payload[0]["role"], "user");
        assert_eq!(payload[0]["parts"][0]["text"], "Hello");
        assert_eq!(payload[1]["role"], "model");
        assert_eq!(payload[1]["parts"][0]["text"], "World");
    }

    #[test]
    fn test_message_to_google_spec_image_message() {
        use rmcp::model::ImageContent;

        let image = ImageContent::new("base64encodeddata", "image/png");
        let messages = vec![Message::new(
            Role::User,
            0,
            vec![
                MessageContentBlock::text("What is in this image?".to_string()),
                MessageContentBlock::Image(image),
            ],
        )];
        let payload = format_messages(&messages, false);

        assert_eq!(payload.len(), 1);
        assert_eq!(payload[0]["role"], "user");
        assert_eq!(payload[0]["parts"][0]["text"], "What is in this image?");
        assert_eq!(
            payload[0]["parts"][1]["inline_data"]["mime_type"],
            "image/png"
        );
        assert_eq!(
            payload[0]["parts"][1]["inline_data"]["data"],
            "base64encodeddata"
        );
    }

    #[test]
    fn test_message_to_google_spec_document_only_message() {
        let messages = vec![Message::new(
            Role::User,
            0,
            vec![MessageContentBlock::document(
                "base64pdfdata".to_string(),
                "application/pdf".to_string(),
                Some("report.pdf".to_string()),
            )],
        )];
        let payload = format_messages(&messages, false);

        assert_eq!(payload.len(), 1);
        assert_eq!(payload[0]["role"], "user");
        assert_eq!(
            payload[0]["parts"][0]["inline_data"]["mime_type"],
            "application/pdf"
        );
        assert_eq!(
            payload[0]["parts"][0]["inline_data"]["data"],
            "base64pdfdata"
        );
    }

    #[test]
    fn test_message_to_google_spec_tool_request_message() {
        let arguments = json!({
            "param1": "value1"
        });
        let messages = vec![
            set_up_tool_request_message(
                "id",
                CallToolRequestParams::new("tool_name").with_arguments(object(arguments.clone())),
            ),
            set_up_action_required_message(
                "id2",
                CallToolRequestParams::new("tool_name_2").with_arguments(object(arguments.clone())),
            ),
        ];
        let payload = format_messages(&messages, false);
        assert_eq!(payload.len(), 1);
        assert_eq!(payload[0]["role"], "user");
        assert_eq!(payload[0]["parts"][0]["functionCall"]["id"], "id");
        assert_eq!(payload[0]["parts"][0]["functionCall"]["args"], arguments);
    }

    #[test]
    fn test_message_to_google_spec_tool_result_message() {
        let tool_result: Vec<ContentBlock> = vec![ContentBlock::text("Hello")];
        let messages = vec![set_up_tool_response_message("response_id", tool_result)];
        let payload = format_messages(&messages, false);
        assert_eq!(payload.len(), 1);
        assert_eq!(payload[0]["role"], "model");
        assert_eq!(
            payload[0]["parts"][0]["functionResponse"]["name"],
            "response_id"
        );
        assert_eq!(
            payload[0]["parts"][0]["functionResponse"]["id"],
            "response_id"
        );
        assert_eq!(
            payload[0]["parts"][0]["functionResponse"]["response"]["content"]["text"],
            "Hello"
        );
    }

    #[test]
    fn test_message_to_google_spec_sanitizes_resource_tool_response() {
        let messages = vec![set_up_tool_response_message(
            "response_id",
            vec![ContentBlock::embedded_text(
                "file:///result.txt",
                "visible\u{E0041}text",
            )],
        )];

        let payload = format_messages(&messages, false);

        assert_eq!(
            payload[0]["parts"][0]["functionResponse"]["response"]["content"]["text"],
            "visibletext"
        );
    }

    #[test]
    fn test_function_response_matches_function_call() {
        let messages = vec![
            set_up_tool_request_message("call_123", CallToolRequestParams::new("read_file")),
            set_up_tool_response_message("call_123", vec![ContentBlock::text("contents")]),
        ];

        let payload = format_messages(&messages, false);

        assert_eq!(
            payload[1]["parts"][0]["functionResponse"],
            json!({
                "id": "call_123",
                "name": "read_file",
                "response": {"content": {"text": "contents"}}
            })
        );
    }

    #[test]
    fn test_reused_tool_call_id_keeps_each_response_name() {
        let messages = vec![
            set_up_tool_request_message(
                "call_3407",
                CallToolRequestParams::new("download_document"),
            ),
            set_up_tool_response_message("call_3407", vec![ContentBlock::text("the document")]),
            set_up_tool_request_message("call_3407", CallToolRequestParams::new("shell")),
            set_up_tool_response_message("call_3407", vec![ContentBlock::text("shell output")]),
        ];

        let payload = format_messages(&messages, false);

        assert_eq!(
            payload[1]["parts"][0]["functionResponse"],
            json!({
                "id": "call_3407",
                "name": "download_document",
                "response": {"content": {"text": "the document"}}
            })
        );
        assert_eq!(
            payload[3]["parts"][0]["functionResponse"],
            json!({
                "id": "call_3407",
                "name": "shell",
                "response": {"content": {"text": "shell output"}}
            })
        );
    }

    #[test]
    fn test_image_tool_result_is_nested_in_function_response() {
        let messages = vec![
            set_up_tool_request_message("call_123", CallToolRequestParams::new("screenshot")),
            set_up_tool_response_message(
                "call_123",
                vec![
                    ContentBlock::text("Screenshot captured"),
                    ContentBlock::image("base64encodeddata", "image/png"),
                ],
            ),
        ];

        let payload = format_messages(&messages, true);

        assert_eq!(payload[1]["parts"].as_array().unwrap().len(), 1);
        assert_eq!(
            payload[1]["parts"][0]["functionResponse"],
            json!({
                "id": "call_123",
                "name": "screenshot",
                "response": {"content": {"text": "Screenshot captured"}},
                "parts": [{
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": "base64encodeddata"
                    }
                }]
            })
        );
    }

    #[test]
    fn test_blob_resource_tool_result_is_forwarded_as_media() {
        let blob = ContentBlock::resource(ResourceContents::BlobResourceContents {
            uri: "file:///shot.png".to_string(),
            mime_type: Some("image/png".to_string()),
            blob: "aGVsbG8=".to_string(),
            meta: None,
        });
        let messages = vec![
            set_up_tool_request_message("call_123", CallToolRequestParams::new("screenshot")),
            set_up_tool_response_message("call_123", vec![blob]),
        ];

        let payload = format_messages(&messages, true);

        assert_eq!(
            payload[1]["parts"][0]["functionResponse"]["parts"],
            json!([{"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}}])
        );
    }

    #[test]
    fn test_message_to_google_spec_tool_result_multiple_texts() {
        let tool_result: Vec<ContentBlock> = vec![
            ContentBlock::text("Hello"),
            ContentBlock::text("World"),
            ContentBlock::embedded_text("test_uri", "This is a test."),
        ];

        let messages = vec![set_up_tool_response_message("response_id", tool_result)];
        let payload = format_messages(&messages, false);

        let expected_payload = vec![json!({
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        "id": "response_id",
                        "name": "response_id",
                        "response": {
                            "content": {
                                "text": "Hello\nWorld\nThis is a test."
                            }
                        }
                    }
                }
            ]
        })];

        assert_eq!(payload, expected_payload);
    }

    #[test]
    fn test_tools_to_google_spec_with_valid_tools() {
        let params = object!({
            "properties": {
                "param1": {
                    "type": "string",
                    "description": "A parameter"
                }
            }
        });
        let tools = vec![Tool::new("tool1", "description1", params.clone())];
        let result = format_tools(&tools);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["name"], "tool1");
        assert_eq!(result[0]["description"], "description1");
        assert!(result[0].get("parametersJsonSchema").is_some());
        assert!(result[0].get("parameters").is_none());
        assert_eq!(result[0]["parametersJsonSchema"], json!(params));
    }

    #[test]
    fn test_tools_to_google_spec_with_empty_properties() {
        let tools = vec![Tool::new(
            "tool1".to_string(),
            "description1".to_string(),
            object!({
                "properties": {}
            }),
        )];
        let result = format_tools(&tools);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["name"], "tool1");
        assert_eq!(result[0]["description"], "description1");
        assert!(result[0].get("parametersJsonSchema").is_none());
    }

    #[test]
    fn test_response_to_message_with_no_candidates() {
        let response = json!({});
        let message = response_to_message(response).unwrap();
        assert_eq!(message.role, Role::Assistant);
        assert!(message.content.is_empty());
    }

    #[test]
    fn test_response_to_message_with_text_part() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "Hello, world!"
                    }]
                }
            }]
        });
        let message = response_to_message(response).unwrap();
        assert_eq!(message.role, Role::Assistant);
        assert_eq!(message.content.len(), 1);
        if let MessageContentBlock::Text(text) = &message.content[0] {
            assert_eq!(text.text, "Hello, world!");
        } else {
            panic!("Expected text content");
        }
    }

    #[test]
    fn test_response_to_message_with_max_tokens() {
        let response = json!({
            "candidates": [{
                "finishReason": "MAX_TOKENS",
                "content": {
                    "parts": [
                        {"text": "Partial answer"},
                        {"functionCall": {
                            "id": "call_123",
                            "name": "test_tool",
                            "args": {"param": "value"}
                        }}
                    ]
                }
            }]
        });

        let message = response_to_message(response).unwrap();

        assert!(message.metadata.output_token_limit_reached);
        assert_eq!(message.as_concat_text(), "Partial answer");
        let request = message.content[1].as_tool_request().unwrap();
        assert_eq!(request.id, "call_123");
        let error = request.tool_call.as_ref().unwrap_err();
        assert_eq!(error.code, ErrorCode::INVALID_PARAMS);
        assert!(error.message.contains("output token limit"));
    }

    #[test]
    fn test_response_to_message_with_only_max_tokens_finish_reason() {
        let response = json!({"candidates": [{"finishReason": "MAX_TOKENS"}]});
        let message = response_to_message(response).unwrap();

        assert!(message.content.is_empty());
        assert!(message.metadata.output_token_limit_reached);
    }

    #[test]
    fn test_response_to_message_with_invalid_function_name() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "name": "invalid name!",
                            "args": {}
                        }
                    }]
                }
            }]
        });
        let message = response_to_message(response).unwrap();
        assert_eq!(message.role, Role::Assistant);
        assert_eq!(message.content.len(), 1);
        if let Err(error) = &message.content[0].as_tool_request().unwrap().tool_call {
            assert!(matches!(
                error,
                ErrorData {
                    code: ErrorCode::INVALID_REQUEST,
                    message: _,
                    data: None,
                }
            ));
        } else {
            panic!("Expected tool request error");
        }
    }

    #[test]
    fn test_response_to_message_with_valid_function_call() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "id": "call_123",
                            "name": "valid_name",
                            "args": {
                                "param": "value"
                            }
                        }
                    }]
                }
            }]
        });
        let message = response_to_message(response).unwrap();
        assert_eq!(message.role, Role::Assistant);
        assert_eq!(message.content.len(), 1);
        assert_eq!(message.content[0].as_tool_request().unwrap().id, "call_123");
        if let Ok(tool_call) = &message.content[0].as_tool_request().unwrap().tool_call {
            assert_eq!(tool_call.name, "valid_name");
            assert_eq!(
                tool_call
                    .arguments
                    .as_ref()
                    .and_then(|args| args.get("param"))
                    .and_then(|v| v.as_str()),
                Some("value")
            );
        } else {
            panic!("Expected valid tool request");
        }
    }

    #[test]
    fn test_response_to_message_with_empty_content() {
        let tool_result: Vec<ContentBlock> = Vec::new();

        let messages = vec![set_up_tool_response_message("response_id", tool_result)];
        let payload = format_messages(&messages, false);

        let expected_payload = vec![json!({
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        "id": "response_id",
                        "name": "response_id",
                        "response": {
                            "content": {
                                "text": "Tool call is done."
                            }
                        }
                    }
                }
            ]
        })];

        assert_eq!(payload, expected_payload);
    }

    #[test]
    fn test_tools_uses_parameters_json_schema() {
        let params = object!({
            "properties": {
                "field": {
                    "type": ["string", "null"],
                    "description": "A field"
                }
            }
        });
        let tools = vec![Tool::new("test_tool", "test description", params.clone())];
        let result = format_tools(&tools);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["name"], "test_tool");
        assert!(result[0].get("parametersJsonSchema").is_some());
        assert_eq!(result[0]["parametersJsonSchema"], json!(params));
    }

    fn google_response(parts: Vec<Value>) -> Value {
        json!({"candidates": [{"content": {"role": "model", "parts": parts}}]})
    }

    fn tool_result(text: &str) -> CallToolResult {
        CallToolResult::success(vec![ContentBlock::text(text)])
    }

    #[test]
    fn test_thought_signature_roundtrip() {
        const SIG: &str = "thought_sig_abc";

        let response_with_tools = google_response(vec![
            json!({"text": "Let me think...", "thought": true, "thoughtSignature": SIG}),
            json!({"functionCall": {"name": "shell", "args": {"cmd": "ls"}}, "thoughtSignature": SIG}),
            json!({"functionCall": {"name": "read", "args": {}}}),
        ]);

        let native = response_to_message(response_with_tools).unwrap();
        assert_eq!(native.content.len(), 3, "Expected thinking + 2 tool calls");

        let thinking = native.content[0]
            .as_thinking()
            .expect("Text with function calls should be Thinking");
        assert_eq!(thinking.signature, SIG);

        let req1 = native.content[1]
            .as_tool_request()
            .expect("Second part should be ToolRequest");
        let req2 = native.content[2]
            .as_tool_request()
            .expect("Third part should be ToolRequest");
        assert_eq!(get_thought_signature(&req1.metadata), Some(SIG));
        assert_eq!(get_thought_signature(&req2.metadata), None);

        let mut tool_response = Message::user();
        tool_response.add_tool_response_with_metadata(
            req1.id.clone(),
            Ok(tool_result("output")),
            req1.metadata.as_ref(),
        );
        let user_prompt = set_up_text_message("List files", Role::User);
        let google_out = format_messages(
            &[user_prompt.clone(), native.clone(), tool_response.clone()],
            false,
        );
        assert_eq!(google_out[1]["parts"][0]["thoughtSignature"], SIG);
        assert!(google_out[1]["parts"][1].get("thoughtSignature").is_none());
        assert!(google_out[2]["parts"][0].get("thoughtSignature").is_none());

        let second_assistant = response_to_message(google_response(vec![json!({
            "functionCall": {"name": "echo", "args": {}},
            "thoughtSignature": "sig_456"
        })]))
        .unwrap();
        let google_multi = format_messages(
            &[user_prompt, native, tool_response, second_assistant],
            false,
        );
        assert_eq!(google_multi[1]["parts"][0]["thoughtSignature"], SIG);
        assert!(google_multi[2]["parts"][0]
            .get("thoughtSignature")
            .is_none());
        assert_eq!(google_multi[3]["parts"][0]["thoughtSignature"], "sig_456");

        let final_response_with_sig =
            google_response(vec![json!({"text": "Done!", "thoughtSignature": SIG})]);
        let final_native_with_sig = response_to_message(final_response_with_sig).unwrap();
        assert!(
            final_native_with_sig.content[0].as_text().is_some(),
            "Text with signature but no function calls should be regular text (final response)"
        );

        let final_response_no_sig = google_response(vec![json!({"text": "Done!"})]);
        let final_native_no_sig = response_to_message(final_response_no_sig).unwrap();
        assert!(
            final_native_no_sig.content[0].as_text().is_some(),
            "Text without signature is regular text"
        );
    }

    #[tokio::test]
    async fn test_streaming_signature_from_thought_goes_only_to_first_function_call() {
        use futures::StreamExt;

        let raw = concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "plan", "thought": true, "thoughtSignature": "sig_stream"}]}}]}"#,
            "\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"functionCall": {"name": "first", "args": {}}}, "#,
            r#"{"functionCall": {"name": "second", "args": {}}}]}}]}"#
        );
        let lines: Vec<Result<String, anyhow::Error>> =
            raw.lines().map(|l| Ok(l.to_string())).collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut signatures = Vec::new();
        while let Some(result) = message_stream.next().await {
            let (message, _usage) = result.unwrap();
            for content in message.iter().flat_map(|m| m.content.iter()) {
                if let MessageContentBlock::ToolRequest(req) = content {
                    let name = req.tool_call.as_ref().unwrap().name.to_string();
                    let signature = get_thought_signature(&req.metadata).map(str::to_string);
                    signatures.push((name, signature));
                }
            }
        }

        assert_eq!(
            signatures,
            vec![
                ("first".to_string(), Some("sig_stream".to_string())),
                ("second".to_string(), None),
            ]
        );
    }

    #[test]
    fn test_thought_without_signature_maps_to_thinking() {
        let response = google_response(vec![json!({
            "text": "Working through options...",
            "thought": true
        })]);
        let native = response_to_message(response).unwrap();
        assert_eq!(native.content.len(), 1);
        assert!(native.content[0].as_thinking().is_some());
    }

    #[test]
    fn test_format_messages_omits_messages_with_empty_parts() {
        let user_prompt = set_up_text_message("hello", Role::User);
        let thinking_only =
            Message::assistant().with_thinking("internal".to_string(), "sig_123".to_string());
        let reasoning_only = response_to_message(google_response(vec![json!({
            "text": "deliberating",
            "thought": true
        })]))
        .unwrap();

        let formatted = format_messages(&[user_prompt, thinking_only, reasoning_only], false);
        assert_eq!(formatted.len(), 1);
        assert_eq!(formatted[0]["role"], "user");
        assert_eq!(formatted[0]["parts"][0]["text"], "hello");
    }

    #[test]
    fn test_active_loop_injects_synthetic_signature_for_first_model_tool_call() {
        let user_prompt = set_up_text_message("Find a restaurant", Role::User);
        let assistant_tool = response_to_message(google_response(vec![json!({
            "functionCall": {"name": "find_restaurant", "args": {"cuisine": "italian"}}
        })]))
        .unwrap();

        let formatted = format_messages(&[user_prompt, assistant_tool], false);
        assert_eq!(
            formatted[1]["parts"][0][THOUGHT_SIGNATURE_KEY],
            SYNTHETIC_THOUGHT_SIGNATURE
        );
    }

    const GOOGLE_TEXT_STREAM: &str = concat!(
        r#"data: {"candidates": [{"content": {"role": "model", "#,
        r#""parts": [{"text": "Hello"}]}}]}"#,
        "\n",
        r#"data: {"candidates": [{"content": {"role": "model", "#,
        r#""parts": [{"text": " world"}]}}]}"#,
        "\n",
        r#"data: {"candidates": [{"content": {"role": "model", "#,
        r#""parts": [{"text": "!"}]}}], "#,
        r#""usageMetadata": {"promptTokenCount": 10, "#,
        r#""candidatesTokenCount": 3, "totalTokenCount": 13}}"#
    );

    const GOOGLE_FUNCTION_STREAM: &str = concat!(
        r#"data: {"candidates": [{"content": {"role": "model", "#,
        r#""parts": [{"functionCall": {"name": "test_tool", "#,
        r#""args": {"param": "value"}}}]}}], "#,
        r#""usageMetadata": {"promptTokenCount": 5, "#,
        r#""candidatesTokenCount": 2, "totalTokenCount": 7}}"#
    );

    #[tokio::test]
    async fn test_streaming_text_response() {
        use futures::StreamExt;

        let lines: Vec<Result<String, anyhow::Error>> = GOOGLE_TEXT_STREAM
            .lines()
            .map(|l| Ok(l.to_string()))
            .collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut text_parts = Vec::new();
        let mut message_ids: Vec<Option<String>> = Vec::new();
        let mut final_usage = None;

        while let Some(result) = message_stream.next().await {
            let (message, usage) = result.unwrap();
            if let Some(msg) = message {
                message_ids.push(msg.id.clone());
                if let Some(MessageContentBlock::Text(text)) = msg.content.first() {
                    text_parts.push(text.text.clone());
                }
            }
            if usage.is_some() {
                final_usage = usage;
            }
        }

        assert_eq!(text_parts, vec!["Hello", " world", "!"]);
        let usage = final_usage.unwrap();
        assert_eq!(usage.usage.input_tokens, Some(10));
        assert_eq!(usage.usage.output_tokens, Some(3));

        assert!(
            message_ids.iter().all(|id| id.is_some()),
            "All streaming messages should have an ID"
        );
        let first_id = message_ids.first().unwrap();
        assert!(
            message_ids.iter().all(|id| id == first_id),
            "All streaming messages should have the same ID"
        );
    }

    #[tokio::test]
    async fn test_streaming_response_metadata() {
        use futures::StreamExt;

        let lines = vec![Ok(
            r#"data: {"candidates":[{"content":{"role":"model","parts":[{"text":"done"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"totalTokenCount":3},"modelVersion":"gemini-test","responseId":"response-123"}"#
                .to_string(),
        )];
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));
        let mut final_usage = None;

        while let Some(result) = message_stream.next().await {
            let (_, usage) = result.unwrap();
            if usage.is_some() {
                final_usage = usage;
            }
        }

        let usage = final_usage.unwrap();
        assert_eq!(usage.finish_reasons, Some(vec!["STOP".to_string()]));
        assert_eq!(usage.response_id.as_deref(), Some("response-123"));
    }

    #[tokio::test]
    async fn test_streaming_function_call() {
        use futures::StreamExt;

        let lines: Vec<Result<String, anyhow::Error>> = GOOGLE_FUNCTION_STREAM
            .lines()
            .map(|l| Ok(l.to_string()))
            .collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut tool_calls = Vec::new();

        while let Some(result) = message_stream.next().await {
            let (message, _usage) = result.unwrap();
            if let Some(msg) = message {
                if let Some(MessageContentBlock::ToolRequest(req)) = msg.content.first() {
                    if let Ok(tool_call) = &req.tool_call {
                        tool_calls.push(tool_call.name.to_string());
                    }
                }
            }
        }

        assert_eq!(tool_calls, vec!["test_tool"]);
    }

    #[tokio::test]
    async fn test_streaming_max_tokens_preserves_text_without_usage() {
        use futures::StreamExt;

        let lines = [
            r#"data: {"candidates":[{"content":{"parts":[{"text":"Partial answer"}]}}]}"#,
            r#"data: {"candidates":[{"finishReason":"MAX_TOKENS"}]}"#,
        ];
        let stream = futures::stream::iter(lines.map(|line| Ok(line.to_string())));
        let mut messages = std::pin::pin!(response_to_streaming_message(stream));

        let (partial, usage) = messages.next().await.unwrap().unwrap();
        let partial = partial.unwrap();
        assert_eq!(partial.as_concat_text(), "Partial answer");
        assert!(!partial.metadata.output_token_limit_reached);
        assert!(usage.is_none());

        let (marker, usage) = messages.next().await.unwrap().unwrap();
        let marker = marker.unwrap();
        assert!(marker.content.is_empty());
        assert!(marker.metadata.output_token_limit_reached);
        assert_eq!(marker.id, partial.id);
        assert!(usage.is_none());
        assert!(messages.next().await.is_none());
    }

    #[tokio::test]
    async fn test_streaming_max_tokens_rejects_an_earlier_function_call() {
        use futures::StreamExt;

        let lines = [
            r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"call_123","name":"test_tool","args":{"param":"value"}}}]}}]}"#,
            r#"data: {"candidates":[{"content":{"parts":[{"text":"Partial answer"}]}}]}"#,
            r#"data: {"candidates":[{"finishReason":"MAX_TOKENS"}],"usageMetadata":{"candidatesTokenCount":4}}"#,
        ];
        let stream = futures::stream::iter(lines.map(|line| Ok(line.to_string())));
        let mut messages = std::pin::pin!(response_to_streaming_message(stream));

        let (tool, _) = messages.next().await.unwrap().unwrap();
        let tool = tool.unwrap();
        let request = tool.content[0].as_tool_request().unwrap();
        assert_eq!(request.id, "call_123");
        let error = request.tool_call.as_ref().unwrap_err();
        assert_eq!(error.code, ErrorCode::INVALID_PARAMS);
        assert!(error.message.contains("output token limit"));

        let (partial, _) = messages.next().await.unwrap().unwrap();
        let partial = partial.unwrap();
        assert_eq!(partial.as_concat_text(), "Partial answer");
        assert_eq!(partial.id, tool.id);

        let (marker, _) = messages.next().await.unwrap().unwrap();
        let marker = marker.unwrap();
        assert!(marker.metadata.output_token_limit_reached);
        assert_eq!(marker.id, tool.id);

        let (message, usage) = messages.next().await.unwrap().unwrap();
        assert!(message.is_none());
        let usage = usage.unwrap();
        assert_eq!(usage.finish_reasons, Some(vec!["MAX_TOKENS".to_string()]));
        assert_eq!(usage.usage.output_tokens, Some(4));
        assert!(messages.next().await.is_none());
    }

    #[tokio::test]
    async fn test_stream_error_keeps_text_buffered_after_a_function_call() {
        use futures::StreamExt;

        let lines = [
            Ok(r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"test_tool","args":{}}}]}}]}"#.to_string()),
            Ok(r#"data: {"candidates":[{"content":{"parts":[{"text":"Partial answer"}]}}]}"#.to_string()),
            Err(anyhow::anyhow!("stream disconnected")),
        ];
        let stream = futures::stream::iter(lines);
        let mut messages = std::pin::pin!(response_to_streaming_message(stream));

        let (message, _) = messages.next().await.unwrap().unwrap();
        assert_eq!(message.unwrap().as_concat_text(), "Partial answer");
        let error = messages.next().await.unwrap().unwrap_err();
        assert_eq!(error.to_string(), "stream disconnected");
        assert!(messages.next().await.is_none());
    }

    #[tokio::test]
    async fn test_streaming_with_thought_signature() {
        use futures::StreamExt;

        async fn collect_streaming_text(raw: &str) -> (String, usize) {
            let lines: Vec<Result<String, anyhow::Error>> =
                raw.lines().map(|l| Ok(l.to_string())).collect();
            let stream = Box::pin(futures::stream::iter(lines));
            let mut msg_stream = std::pin::pin!(response_to_streaming_message(stream));
            let mut text = String::new();
            let mut thinking = 0usize;
            while let Some(Ok((message, _))) = msg_stream.next().await {
                if let Some(msg) = message {
                    for c in &msg.content {
                        match c {
                            MessageContentBlock::Text(t) => text.push_str(&t.text),
                            MessageContentBlock::Thinking(_) => thinking += 1,
                            _ => {}
                        }
                    }
                }
            }
            (text, thinking)
        }

        let (text, thinking) = collect_streaming_text(concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "Hello", "thoughtSignature": "sig1"}]}}], "#,
            r#""modelVersion": "gemini-3-flash-preview"}"#,
            "\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": " world"}]}}], "modelVersion": "gemini-3-flash-preview"}"#
        ))
        .await;
        assert_eq!(thinking, 0);
        assert_eq!(text, "Hello world");

        let (text, thinking) = collect_streaming_text(concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "SECURITY.md: Project"}]}}], "#,
            r#""modelVersion": "gemini-3-flash-preview"}"#,
            "\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": " policies.\n\nRead it?", "thoughtSignature": "sig2"}]}}], "#,
            r#""modelVersion": "gemini-3-flash-preview"}"#
        ))
        .await;
        assert_eq!(thinking, 0);
        assert_eq!(text, "SECURITY.md: Project policies.\n\nRead it?");

        let (text, thinking) = collect_streaming_text(concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "one "}]}}], "modelVersion": "gemini-3-flash-preview"}"#,
            "\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "two ", "thoughtSignature": "sig3"}]}}], "modelVersion": "gemini-3-flash-preview"}"#,
            "\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "three"}]}}], "modelVersion": "gemini-3-flash-preview"}"#
        ))
        .await;
        assert_eq!(thinking, 0);
        assert_eq!(text, "one two three");

        let (text, thinking) = collect_streaming_text(concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "internal chain", "thought": true, "thoughtSignature": "sig4"}]}}]}"#,
            "\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "visible"}]}}]}"#
        ))
        .await;
        assert_eq!(thinking, 1);
        assert_eq!(text, "visible");
    }

    #[tokio::test]
    async fn test_streaming_error_response() {
        use futures::StreamExt;

        let error_stream = concat!(
            r#"data: {"error": {"code": 400, "#,
            r#""message": "Invalid request", "status": "INVALID_ARGUMENT"}}"#
        );
        let lines: Vec<Result<String, anyhow::Error>> =
            error_stream.lines().map(|l| Ok(l.to_string())).collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let result = message_stream.next().await;
        assert!(result.is_some());
        let err = result.unwrap();
        assert!(err.is_err());
        let error_msg = err.unwrap_err().to_string();
        assert!(error_msg.contains("INVALID_ARGUMENT"));
        assert!(error_msg.contains("Invalid request"));
    }

    #[tokio::test]
    async fn test_streaming_with_sse_event_lines() {
        use futures::StreamExt;

        let sse_stream = r#"event: message
data: {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}]}

event: message
data: {"candidates": [{"content": {"role": "model", "parts": [{"text": " world"}]}}]}

data: [DONE]"#;
        let lines: Vec<Result<String, anyhow::Error>> =
            sse_stream.lines().map(|l| Ok(l.to_string())).collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut text_parts = Vec::new();

        while let Some(result) = message_stream.next().await {
            let (message, _usage) = result.unwrap();
            if let Some(msg) = message {
                if let Some(MessageContentBlock::Text(text)) = msg.content.first() {
                    text_parts.push(text.text.clone());
                }
            }
        }

        assert_eq!(text_parts, vec!["Hello", " world"]);
    }

    #[tokio::test]
    async fn test_streaming_handles_done_signal() {
        use futures::StreamExt;

        let stream_with_done = concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "Complete"}]}}]}"#,
            "\n",
            "data: [DONE]\n",
            r#"data: {"candidates": [{"content": {"role": "model", "#,
            r#""parts": [{"text": "Should not appear"}]}}]}"#
        );
        let lines: Vec<Result<String, anyhow::Error>> = stream_with_done
            .lines()
            .map(|l| Ok(l.to_string()))
            .collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut text_parts = Vec::new();

        while let Some(result) = message_stream.next().await {
            let (message, _usage) = result.unwrap();
            if let Some(msg) = message {
                if let Some(MessageContentBlock::Text(text)) = msg.content.first() {
                    text_parts.push(text.text.clone());
                }
            }
        }

        assert_eq!(text_parts, vec!["Complete"]);
    }

    #[test]
    fn test_format_tools_uses_parameters_json_schema() {
        let tool = Tool::new(
            "test_tool",
            "Test tool with $ref",
            object!({
                "type": "object",
                "$defs": {
                    "MyType": { "type": "string", "description": "A custom type" }
                },
                "properties": {
                    "field": { "$ref": "#/$defs/MyType" }
                }
            }),
        );

        let result = format_tools(&[tool]);

        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["name"], "test_tool");
        assert!(result[0].get("parametersJsonSchema").is_some());
        assert!(result[0].get("parameters").is_none());

        let schema = &result[0]["parametersJsonSchema"];
        assert_eq!(schema["properties"]["field"]["$ref"], "#/$defs/MyType");
        assert!(schema.get("$defs").is_some());
    }

    #[test]
    fn test_get_thinking_config_disabled_reasoning() {
        use crate::model::ModelConfig;

        let config = ModelConfig::new("gemini-2.5-flash").with_thinking_effort(ThinkingEffort::Off);
        let thinking_config = get_thinking_config(&config, None).unwrap();
        assert_eq!(thinking_config.thinking_budget, Some(0));
        assert!(!thinking_config.include_thoughts);

        let config = ModelConfig::new("gemini-2.5-pro").with_thinking_effort(ThinkingEffort::Off);
        assert!(get_thinking_config(&config, None).is_none());

        let config =
            ModelConfig::new("gemini-3.5-flash-lite").with_thinking_effort(ThinkingEffort::Off);
        let thinking_config = get_thinking_config(&config, None).unwrap();
        assert!(matches!(
            thinking_config.thinking_level,
            Some(ThinkingLevel::Minimal)
        ));
        assert!(!thinking_config.include_thoughts);
    }

    #[test]
    fn test_get_thinking_config() {
        use crate::model::ModelConfig;

        // Test 1: Gemini 3 model with low thinking effort
        let mut params = std::collections::HashMap::new();
        params.insert("thinking_effort".to_string(), serde_json::json!("low"));
        let mut config = ModelConfig::new("gemini-3-pro");
        config.request_params = Some(params);
        let result = get_thinking_config(&config, None);
        assert!(result.is_some());
        let thinking_config = result.unwrap();
        assert!(thinking_config.thinking_level.is_some());
        assert!(thinking_config.thinking_budget.is_none());
        assert!(thinking_config.include_thoughts);

        let config =
            ModelConfig::new("gemini-3.6-flash").with_thinking_effort(ThinkingEffort::Medium);
        let thinking_config = get_thinking_config(&config, None).unwrap();
        assert!(matches!(
            thinking_config.thinking_level,
            Some(ThinkingLevel::Medium)
        ));

        let config =
            ModelConfig::new("gemini-3-pro-preview").with_thinking_effort(ThinkingEffort::Medium);
        let thinking_config = get_thinking_config(&config, None).unwrap();
        assert!(matches!(
            thinking_config.thinking_level,
            Some(ThinkingLevel::Low)
        ));

        // Test 2: Gemini 3 model with high thinking effort
        let mut params = std::collections::HashMap::new();
        params.insert("thinking_effort".to_string(), serde_json::json!("high"));
        let mut config = ModelConfig::new("Gemini-3-Flash");
        config.request_params = Some(params);
        let result = get_thinking_config(&config, None);
        assert!(result.is_some());
        let thinking_config = result.unwrap();
        assert!(matches!(
            thinking_config.thinking_level,
            Some(ThinkingLevel::High)
        ));

        let config = ModelConfig::new("gemini-2.5-flash");
        let result = get_thinking_config(&config, None);
        assert!(result.is_some());
        let thinking_config = result.unwrap();
        assert!(thinking_config.include_thoughts);
        assert!(thinking_config.thinking_level.is_none());
        assert_eq!(
            thinking_config.thinking_budget,
            Some(DEFAULT_THINKING_BUDGET)
        );

        let mut params = HashMap::new();
        params.insert("thinking_budget".to_string(), json!(4096));
        let config = ModelConfig::new("gemini-2.5-flash").with_merged_request_params(params);
        let result = get_thinking_config(&config, None);
        assert!(result.is_some());
        let thinking_config = result.unwrap();
        assert_eq!(thinking_config.thinking_budget, Some(4096));

        let mut params = HashMap::new();
        params.insert("thinking_budget".to_string(), json!(-1));
        let config = ModelConfig::new("gemini-2.5-flash").with_merged_request_params(params);
        let result = get_thinking_config(&config, None);
        assert!(result.is_some());
        let thinking_config = result.unwrap();
        assert_eq!(
            thinking_config.thinking_budget,
            Some(DEFAULT_THINKING_BUDGET)
        );

        let config = ModelConfig::new("gemini-2.0-flash");
        let result = get_thinking_config(&config, None);
        assert!(result.is_none());

        let config = ModelConfig::new("gpt-4o");
        let result = get_thinking_config(&config, None);
        assert!(result.is_none());
    }

    fn thinking_level_json(model: &str, effort: ThinkingEffort) -> Value {
        let config = ModelConfig::new(model).with_thinking_effort(effort);
        let payload = create_request(&config, "system", &[], &[]).unwrap();
        payload["generationConfig"]["thinkingConfig"]["thinkingLevel"].clone()
    }

    #[test]
    fn test_max_effort_uses_xhigh_only_where_the_catalog_lists_it() {
        assert_eq!(
            thinking_level_json("gemini-4-hydrogen", ThinkingEffort::Max),
            json!("xhigh")
        );
        assert_eq!(
            thinking_level_json("gemini-4-neon", ThinkingEffort::Max),
            json!("xhigh")
        );
        assert_eq!(
            thinking_level_json("gemini-4-argon", ThinkingEffort::Max),
            json!("high")
        );
        assert_eq!(
            thinking_level_json("gemini-4-hydrogen", ThinkingEffort::High),
            json!("high")
        );
    }

    #[test]
    fn test_gemini_3_request_omits_temperature() {
        let config = ModelConfig::new("gemini-3.6-flash").with_temperature(Some(0.2));
        let payload = create_request(&config, "system", &[], &[]).unwrap();

        assert!(payload["generationConfig"].get("temperature").is_none());
    }

    #[test]
    fn test_format_messages_coalesces_consecutive_user_messages() {
        let prompt = set_up_text_message("User prompt", Role::User);
        let turn_context = set_up_text_message("<turn-context>...</turn-context>", Role::User);
        let summary1 = set_up_text_message("A call was made to git", Role::User);
        let summary2 = set_up_text_message("A call was made to pytest", Role::User);

        let messages = vec![prompt, turn_context, summary1, summary2];
        let payload = format_messages(&messages, false);

        assert_eq!(payload.len(), 1);
        assert_eq!(payload[0]["role"], "user");
        let parts = payload[0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0]["text"], "User prompt");
        assert_eq!(parts[1]["text"], "<turn-context>...</turn-context>");
        assert_eq!(parts[2]["text"], "A call was made to git");
        assert_eq!(parts[3]["text"], "A call was made to pytest");
    }

    #[test]
    fn test_format_messages_coalesces_consecutive_model_messages() {
        let model_msg1 = set_up_text_message("First thought", Role::Assistant);
        let model_msg2 = set_up_text_message("Second thought", Role::Assistant);

        let messages = vec![
            set_up_text_message("Hello", Role::User),
            model_msg1,
            model_msg2,
        ];
        let payload = format_messages(&messages, false);

        assert_eq!(payload.len(), 2);
        assert_eq!(payload[0]["role"], "user");
        assert_eq!(payload[1]["role"], "model");
        let model_parts = payload[1]["parts"].as_array().unwrap();
        assert_eq!(model_parts.len(), 2);
        assert_eq!(model_parts[0]["text"], "First thought");
        assert_eq!(model_parts[1]["text"], "Second thought");
    }

    #[test]
    fn test_format_messages_coalescing_preserves_thought_signatures_and_tool_calls() {
        const SIG: &str = "test_signature_xyz";
        let user_prompt = set_up_text_message("Do work", Role::User);

        let mut req1 = CallToolRequestParams::new("shell");
        req1.arguments = Some(object!({"command": "ls"}));
        let sig_meta = metadata_with_signature(SIG);
        let model_tool1 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request_with_metadata(
                "call_1".to_string(),
                Ok(req1),
                Some(&sig_meta),
            )],
        );

        let mut req2 = CallToolRequestParams::new("edit");
        req2.arguments = Some(object!({"path": "foo.txt"}));
        let model_tool2 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request(
                "call_2".to_string(),
                Ok(req2),
            )],
        );

        let messages = vec![user_prompt, model_tool1, model_tool2];
        let payload = format_messages(&messages, false);

        assert_eq!(payload.len(), 2);
        assert_eq!(payload[0]["role"], "user");
        assert_eq!(payload[1]["role"], "model");

        let model_parts = payload[1]["parts"].as_array().unwrap();
        assert_eq!(model_parts.len(), 2);
        assert_eq!(model_parts[0]["functionCall"]["name"], "shell");
        assert_eq!(model_parts[0][THOUGHT_SIGNATURE_KEY], SIG);
        assert_eq!(model_parts[1]["functionCall"]["name"], "edit");
    }

    #[test]
    fn test_format_messages_strictly_alternates_roles() {
        let messages = vec![
            set_up_text_message("user 1", Role::User),
            set_up_text_message("user 2", Role::User),
            set_up_text_message("assistant 1", Role::Assistant),
            set_up_text_message("assistant 2", Role::Assistant),
            set_up_text_message("assistant 3", Role::Assistant),
            set_up_text_message("user 3", Role::User),
            set_up_text_message("user 4", Role::User),
            set_up_text_message("assistant 4", Role::Assistant),
            set_up_text_message("user 5", Role::User),
        ];

        let payload = format_messages(&messages, false);

        assert_eq!(payload.len(), 5);
        let roles: Vec<&str> = payload
            .iter()
            .map(|item| item["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, vec!["user", "model", "user", "model", "user"]);

        // Verify no consecutive identical roles
        for i in 0..payload.len() - 1 {
            assert_ne!(
                payload[i]["role"],
                payload[i + 1]["role"],
                "Adjacent turns at indices {} and {} both have role {}",
                i,
                i + 1,
                payload[i]["role"]
            );
        }
    }

    #[test]
    fn test_response_to_message_with_malformed_function_call() {
        let response = json!({
            "candidates": [{
                "finishReason": "MALFORMED_FUNCTION_CALL"
            }]
        });
        let message = response_to_message(response).unwrap();
        assert_eq!(message.role, Role::Assistant);
        assert_eq!(message.content.len(), 1);
        let tool_req = message.content[0]
            .as_tool_request()
            .expect("Expected tool request");
        match &tool_req.tool_call {
            Err(err) => {
                assert_eq!(err.code, ErrorCode::INVALID_REQUEST);
                assert!(err.message.contains("malformed"));
            }
            Ok(_) => panic!("Expected tool call Err"),
        }
    }

    #[test]
    fn test_response_to_message_with_max_tokens_text_only() {
        let response = json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": "Partial text..."
                    }]
                },
                "finishReason": "MAX_TOKENS"
            }]
        });
        let message = response_to_message(response).unwrap();
        assert!(message.metadata.output_token_limit_reached);
        assert_eq!(message.content.len(), 1);
    }

    #[test]
    fn test_response_to_message_with_safety_refusal() {
        let response = json!({
            "candidates": [{
                "finishReason": "SAFETY"
            }]
        });
        let err = response_to_message(response).unwrap_err();
        match err.downcast_ref::<ProviderError>() {
            Some(ProviderError::Refusal { details, category }) => {
                assert!(details.contains("SAFETY"));
                assert_eq!(category.as_deref(), Some("SAFETY"));
            }
            _ => panic!("Expected ProviderError::Refusal"),
        }
    }

    #[tokio::test]
    async fn test_streaming_malformed_function_call() {
        use futures::StreamExt;

        let sse = concat!(
            r#"data: {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL"}], "#,
            r#""usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}}"#
        );
        let lines: Vec<Result<String, anyhow::Error>> =
            sse.lines().map(|l| Ok(l.to_string())).collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut emitted_tool_request = false;
        while let Some(result) = message_stream.next().await {
            let (message, _) = result.unwrap();
            if let Some(msg) = message {
                if let Some(tool_req) = msg.content.first().and_then(|c| c.as_tool_request()) {
                    if let Err(err) = &tool_req.tool_call {
                        assert_eq!(err.code, ErrorCode::INVALID_REQUEST);
                        assert!(err.message.contains("malformed"));
                        emitted_tool_request = true;
                    }
                }
            }
        }
        assert!(
            emitted_tool_request,
            "Expected synthetic tool request on MALFORMED_FUNCTION_CALL"
        );
    }

    #[tokio::test]
    async fn test_streaming_max_tokens() {
        use futures::StreamExt;

        let sse = concat!(
            r#"data: {"candidates": [{"content": {"role": "model", "parts": [{"text": "Truncated"}]}}]}"#,
            "\n",
            r#"data: {"candidates": [{"finishReason": "MAX_TOKENS"}], "#,
            r#""usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4096, "totalTokenCount": 4106}}"#
        );
        let lines: Vec<Result<String, anyhow::Error>> =
            sse.lines().map(|l| Ok(l.to_string())).collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut token_limit_reached = false;
        while let Some(result) = message_stream.next().await {
            let (message, _) = result.unwrap();
            if let Some(msg) = message {
                if msg.metadata.output_token_limit_reached {
                    token_limit_reached = true;
                }
            }
        }
        assert!(
            token_limit_reached,
            "Expected output_token_limit_reached metadata flag on MAX_TOKENS"
        );
    }

    #[tokio::test]
    async fn test_streaming_safety_refusal() {
        use futures::StreamExt;

        let sse = r#"data: {"candidates": [{"finishReason": "SAFETY"}]}"#;
        let lines: Vec<Result<String, anyhow::Error>> =
            sse.lines().map(|l| Ok(l.to_string())).collect();
        let stream = Box::pin(futures::stream::iter(lines));
        let mut message_stream = std::pin::pin!(response_to_streaming_message(stream));

        let mut received_refusal = false;
        while let Some(result) = message_stream.next().await {
            if let Err(err) = result {
                if let Some(ProviderError::Refusal { details, category }) =
                    err.downcast_ref::<ProviderError>()
                {
                    assert!(details.contains("SAFETY"));
                    assert_eq!(category.as_deref(), Some("SAFETY"));
                    received_refusal = true;
                }
            }
        }
        assert!(
            received_refusal,
            "Expected Refusal error on SAFETY finishReason"
        );
    }

    #[test]
    fn test_format_messages_drops_stale_thought_signatures_before_the_active_loop() {
        const SIG1: &str = "signature_turn_1";
        const SIG2: &str = "signature_turn_2";

        let user1 = set_up_text_message("First user turn", Role::User);

        let mut req1 = CallToolRequestParams::new("shell");
        req1.arguments = Some(object!({"command": "pwd"}));
        let sig1_meta = metadata_with_signature(SIG1);
        let assistant1 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request_with_metadata(
                "call_1".to_string(),
                Ok(req1),
                Some(&sig1_meta),
            )],
        );

        let resp1 = set_up_tool_response_message("call_1", vec![ContentBlock::text("/home")]);

        let user2 = set_up_text_message("Second user turn", Role::User);

        let mut req2 = CallToolRequestParams::new("shell");
        req2.arguments = Some(object!({"command": "ls"}));
        let sig2_meta = metadata_with_signature(SIG2);
        let assistant2 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request_with_metadata(
                "call_2".to_string(),
                Ok(req2),
                Some(&sig2_meta),
            )],
        );

        let resp2 = set_up_tool_response_message("call_2", vec![ContentBlock::text("file.txt")]);

        let user3 = set_up_text_message("Third user turn", Role::User);
        let mut req3 = CallToolRequestParams::new("shell");
        req3.arguments = Some(object!({"command": "pwd"}));
        let sig3_meta = metadata_with_signature("signature_turn_3");
        let assistant3 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request_with_metadata(
                "call_3".to_string(),
                Ok(req3),
                Some(&sig3_meta),
            )],
        );

        let messages = vec![
            user1, assistant1, resp1, user2, assistant2, resp2, user3, assistant3,
        ];
        let payload = format_messages(&messages, false);

        // Historical turns (before the last user boundary) drop signatures;
        // the API only validates signatures from the active loop.
        assert_eq!(payload[1]["role"], "model");
        assert!(
            payload[1]["parts"][0].get("thoughtSignature").is_none(),
            "Historical function call must not send a stale thought signature"
        );
        assert_eq!(payload[3]["role"], "model");
        assert!(
            payload[3]["parts"][0].get("thoughtSignature").is_none(),
            "Historical function call must not send a stale thought signature"
        );

        // The assistant turn inside the active loop keeps its signature.
        assert_eq!(payload[5]["role"], "model");
        assert_eq!(
            payload[5]["parts"][0]["thoughtSignature"], "signature_turn_3",
            "Active-loop function call must preserve its thought signature"
        );
        let _ = SIG2;
    }

    #[test]
    fn test_format_messages_splits_mixed_user_message_keeping_call_response_adjacency() {
        let user1 = set_up_text_message("Do task", Role::User);

        let mut req1 = CallToolRequestParams::new("shell");
        req1.arguments = Some(object!({"command": "pwd"}));
        let sig1_meta = metadata_with_signature("sig_pwd");
        let assistant1 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request_with_metadata(
                "call_1".to_string(),
                Ok(req1),
                Some(&sig1_meta),
            )],
        );

        // A single user message mixing regular text with the tool response.
        let mixed = Message::new(
            Role::User,
            0,
            vec![
                MessageContentBlock::text("also, use zsh"),
                MessageContentBlock::tool_response(
                    "call_1".to_string(),
                    Ok(CallToolResult::success(vec![ContentBlock::text("/home")])),
                ),
            ],
        );

        let payload = format_messages(&[user1, assistant1, mixed], false);

        // The tool response must stay adjacent to the model call it answers.
        assert_eq!(payload[1]["role"], "model");
        assert!(payload[1]["parts"][0].get("functionCall").is_some());
        assert_eq!(payload[2]["role"], "user");
        assert!(payload[2]["parts"][0].get("functionResponse").is_some());
        assert_eq!(payload[2]["parts"].as_array().unwrap().len(), 1);

        // The regular text follows behind an alternation bridge.
        assert_eq!(payload[3]["role"], "model");
        assert_eq!(payload[4]["role"], "user");
        assert_eq!(payload[4]["parts"][0]["text"], "also, use zsh");

        for i in 0..payload.len() - 1 {
            assert_ne!(payload[i]["role"], payload[i + 1]["role"]);
        }
    }

    #[test]
    fn test_format_messages_two_assistant_messages_become_one_parallel_call_turn_with_one_synthetic(
    ) {
        let user1 = set_up_text_message("Do two things", Role::User);

        let mut req1 = CallToolRequestParams::new("shell");
        req1.arguments = Some(object!({"command": "pwd"}));
        let assistant1 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request(
                "call_1".to_string(),
                Ok(req1),
            )],
        );
        let mut req2 = CallToolRequestParams::new("shell");
        req2.arguments = Some(object!({"command": "ls"}));
        let assistant2 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request(
                "call_2".to_string(),
                Ok(req2),
            )],
        );

        let payload = format_messages(&[user1, assistant1, assistant2], false);

        assert_eq!(payload.len(), 2);
        assert_eq!(payload[1]["role"], "model");
        let parts = payload[1]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[0].get("thoughtSignature").and_then(|v| v.as_str()),
            Some(SYNTHETIC_THOUGHT_SIGNATURE),
            "first unsigned call in a merged turn gets the synthetic signature"
        );
        assert!(
            parts[1].get("thoughtSignature").is_none(),
            "second call in the same parallel turn gets no signature"
        );
    }

    #[test]
    fn test_format_messages_does_not_mix_function_response_and_user_text() {
        let user1 = set_up_text_message("Do task", Role::User);

        let mut req1 = CallToolRequestParams::new("shell");
        req1.arguments = Some(object!({"command": "pwd"}));
        let sig1_meta = metadata_with_signature("sig_pwd");
        let assistant1 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request_with_metadata(
                "call_1".to_string(),
                Ok(req1),
                Some(&sig1_meta),
            )],
        );

        let resp1 = Message::new(
            Role::User,
            0,
            vec![MessageContentBlock::tool_response(
                "call_1".to_string(),
                Ok(CallToolResult::success(vec![ContentBlock::text("/home")])),
            )],
        );
        let user_resume_text = set_up_text_message("continue", Role::User);
        let user_context = set_up_text_message("<turn-context>...</turn-context>", Role::User);

        let messages = vec![user1, assistant1, resp1, user_resume_text, user_context];
        let payload = format_messages(&messages, false);

        // Turn 0: user "Do task"
        assert_eq!(payload[0]["role"], "user");
        assert!(payload[0]["parts"][0].get("text").is_some());

        // Turn 1: model tool call "pwd"
        assert_eq!(payload[1]["role"], "model");
        assert!(payload[1]["parts"][0].get("functionCall").is_some());

        // Turn 2: user tool response ONLY (must NOT mix with "continue")
        assert_eq!(payload[2]["role"], "user");
        assert_eq!(payload[2]["parts"].as_array().unwrap().len(), 1);
        assert!(payload[2]["parts"][0].get("functionResponse").is_some());

        // Turn 3: synthetic model acknowledgment bridging the tool response and user text
        assert_eq!(payload[3]["role"], "model");
        assert!(payload[3]["parts"][0].get("text").is_some());

        // Turn 4: user "continue" + turn-context coalesced
        assert_eq!(payload[4]["role"], "user");
        assert_eq!(payload[4]["parts"].as_array().unwrap().len(), 2);
        assert_eq!(payload[4]["parts"][0]["text"], "continue");
        assert_eq!(
            payload[4]["parts"][1]["text"],
            "<turn-context>...</turn-context>"
        );

        // Verify strict alternation
        for i in 0..payload.len() - 1 {
            assert_ne!(payload[i]["role"], payload[i + 1]["role"]);
        }
    }

    #[test]
    fn test_format_messages_handles_reused_tool_call_ids_across_turns() {
        let user1 = set_up_text_message("Run command", Role::User);

        let mut req1 = CallToolRequestParams::new("shell");
        req1.arguments = Some(object!({"command": "pwd"}));
        let assistant1 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request(
                "call_shared_id".to_string(),
                Ok(req1),
            )],
        );

        let resp1 = Message::new(
            Role::User,
            0,
            vec![MessageContentBlock::tool_response(
                "call_shared_id".to_string(),
                Ok(CallToolResult::success(vec![ContentBlock::text("/home")])),
            )],
        );

        // Later turn reuses the exact same call_shared_id for a different tool:
        let mut req2 = CallToolRequestParams::new("todo__todo_write");
        req2.arguments = Some(object!({"content": "- [x] Done"}));
        let assistant2 = Message::new(
            Role::Assistant,
            0,
            vec![MessageContentBlock::tool_request(
                "call_shared_id".to_string(),
                Ok(req2),
            )],
        );

        let resp2 = Message::new(
            Role::User,
            0,
            vec![MessageContentBlock::tool_response(
                "call_shared_id".to_string(),
                Ok(CallToolResult::success(vec![ContentBlock::text("Updated")])),
            )],
        );

        let messages = vec![user1, assistant1, resp1, assistant2, resp2];
        let payload = format_messages(&messages, false);

        // Model turn 1
        assert_eq!(payload[1]["role"], "model");
        assert_eq!(payload[1]["parts"][0]["functionCall"]["name"], "shell");

        // User turn 1 (functionResponse) MUST match "shell", NOT be overwritten by "todo__todo_write"
        assert_eq!(payload[2]["role"], "user");
        assert_eq!(payload[2]["parts"][0]["functionResponse"]["name"], "shell");

        // Model turn 2
        assert_eq!(payload[3]["role"], "model");
        assert_eq!(
            payload[3]["parts"][0]["functionCall"]["name"],
            "todo__todo_write"
        );

        // User turn 2 (functionResponse) MUST match "todo__todo_write"
        assert_eq!(payload[4]["role"], "user");
        assert_eq!(
            payload[4]["parts"][0]["functionResponse"]["name"],
            "todo__todo_write"
        );
    }

    #[tokio::test]
    async fn test_streaming_safety_refusal_drops_buffered_function_call() {
        use futures::StreamExt;

        let lines = [
            r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"call_123","name":"test_tool","args":{"param":"value"}}}]}}]}"#,
            r#"data: {"candidates":[{"finishReason":"SAFETY"}]}"#,
        ];
        let stream = futures::stream::iter(lines.map(|line| Ok(line.to_string())));
        let mut messages = std::pin::pin!(response_to_streaming_message(stream));

        let mut saw_tool_call = false;
        let mut saw_refusal = false;
        while let Some(result) = messages.next().await {
            match result {
                Ok((Some(msg), _)) if !msg.content.is_empty() => saw_tool_call = true,
                Ok(_) => {}
                Err(err) => {
                    if matches!(
                        err.downcast_ref::<ProviderError>(),
                        Some(ProviderError::Refusal { .. })
                    ) {
                        saw_refusal = true;
                    }
                }
            }
        }
        assert!(
            !saw_tool_call,
            "refused stream must not emit buffered function calls"
        );
        assert!(saw_refusal, "expected Refusal error on SAFETY finishReason");
    }
}
