//! The OpenAI tool-call envelope must survive deserialisation.
//!
//! `ToolCall` used to be derived, which produced two stacked internally-tagged
//! enums: the outer one consumed `"type": "function"` and the inner one then
//! looked for a second `type` and found `"function"` again — not one of its
//! variants. Every response that carried tool calls failed to parse as a
//! `ChatMessage`, and the caller saw `finish_reason: "tool_calls"` with no
//! calls attached.

use serde::Deserialize;
use serde_json::json;
use vincents_llm::types::{
    ChatMessage, CodeInterpreterCall, CustomFunctionCall, FunctionCall, RetrievalCall, ToolCall,
};

fn only_call(message: ChatMessage) -> ToolCall {
    match message {
        ChatMessage::Assistant { tool_calls, .. } => {
            let mut calls = tool_calls.expect("the tool calls must survive parsing");
            assert_eq!(calls.len(), 1, "exactly one call was sent");
            calls.remove(0)
        }
        other => panic!("expected an assistant message, got {other:?}"),
    }
}

#[test]
fn an_openai_assistant_message_keeps_its_tool_calls() {
    let wire = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "done", "arguments": "{\"result\":\"READY\"}" }
        }]
    });

    let message: ChatMessage = serde_json::from_value(wire).expect("the message must parse");

    match only_call(message) {
        ToolCall::Function(FunctionCall::Custom(call)) => {
            assert_eq!(call.id.as_deref(), Some("call_1"));
            assert_eq!(call.name, "done");
            assert_eq!(call.arguments, "{\"result\":\"READY\"}");
        }
        other => panic!("expected a custom function call, got {other:?}"),
    }
}

#[test]
fn arguments_sent_as_an_object_are_stringified() {
    let wire = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "type": "function",
            "function": { "name": "done", "arguments": { "result": "READY" } }
        }]
    });

    let message: ChatMessage = serde_json::from_value(wire).expect("the message must parse");

    match only_call(message) {
        ToolCall::Function(FunctionCall::Custom(call)) => {
            assert_eq!(call.arguments, "{\"result\":\"READY\"}");
        }
        other => panic!("expected a custom function call, got {other:?}"),
    }
}

#[test]
fn an_unknown_tool_call_type_is_named_in_the_error() {
    let wire = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{ "type": "telepathy", "function": { "name": "done" } }]
    });

    let error = serde_json::from_value::<ChatMessage>(wire)
        .expect_err("an unknown tool call type must be refused, not dropped");
    let text = error.to_string();
    assert!(
        text.contains("telepathy"),
        "the error must name the type it refused, got: {text}"
    );
}

#[test]
fn a_message_without_tool_calls_is_unchanged() {
    let wire = json!({ "role": "assistant", "content": "hello" });
    let message: ChatMessage = serde_json::from_value(wire).expect("the message must parse");
    match message {
        ChatMessage::Assistant { tool_calls, .. } => assert!(tool_calls.is_none()),
        other => panic!("expected an assistant message, got {other:?}"),
    }
}

#[test]
fn a_tool_call_round_trips_through_serde() {
    let original = ChatMessage::deserialize(serde_json::json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": { "name": "done", "arguments": "{}" }
        }]
    }))
    .expect("the wire form must parse");

    let encoded = serde_json::to_value(&original).expect("it must serialize");
    println!("encoded: {encoded}");

    let decoded: ChatMessage =
        serde_json::from_value(encoded).expect("what we serialize must parse back");
    assert_eq!(decoded, original);
}

#[test]
fn the_standard_shape_round_trips_and_writes_the_openai_bytes() {
    let call = ToolCall::Function(FunctionCall::Custom(CustomFunctionCall {
        id: Some("call_1".to_string()),
        name: "file_ls".to_string(),
        arguments: "{\"path\":\".\"}".to_string(),
    }));

    let encoded = serde_json::to_string(&call).expect("a tool call must serialize");
    assert!(
        encoded.contains("\"type\":\"function\""),
        "the type tag must be `function`: {encoded}"
    );
    assert!(
        encoded.contains("\"function\":{"),
        "the payload must be nested under `function`: {encoded}"
    );
    assert!(
        !encoded.contains("\"type\":\"custom\""),
        "the legacy tag must never be written: {encoded}"
    );

    let decoded: ToolCall = serde_json::from_str(&encoded).expect("what we write must parse");
    assert_eq!(decoded, call);
}

#[test]
fn the_legacy_internal_shape_still_parses() {
    let call: ToolCall = serde_json::from_value(json!({
        "type": "custom",
        "name": "x",
        "arguments": "{}"
    }))
    .expect("the legacy flat shape must keep parsing");

    match call {
        ToolCall::Function(FunctionCall::Custom(call)) => {
            assert_eq!(call.id, None);
            assert_eq!(call.name, "x");
            assert_eq!(call.arguments, "{}");
        }
        other => panic!("expected a custom function call, got {other:?}"),
    }
}

#[test]
fn arguments_are_preserved_verbatim() {
    let arguments = "{\n  \"path\": \".\",\n  \"flag\": true\n}";
    let call: ToolCall = serde_json::from_value(json!({
        "id": "call_1",
        "type": "function",
        "function": { "name": "file_ls", "arguments": arguments }
    }))
    .expect("the standard shape must parse");

    match call {
        ToolCall::Function(FunctionCall::Custom(call)) => {
            assert_eq!(call.arguments, arguments, "arguments must not be re-encoded")
        }
        other => panic!("expected a custom function call, got {other:?}"),
    }
}

#[test]
fn a_tool_call_id_is_optional() {
    let call: ToolCall = serde_json::from_value(json!({
        "type": "function",
        "function": { "name": "x", "arguments": "{}" }
    }))
    .expect("a tool call without an id must parse");

    let encoded = serde_json::to_value(&call).expect("it must serialize");
    assert!(
        encoded.get("id").is_none(),
        "an absent id must stay absent, got: {encoded}"
    );

    let decoded: ToolCall = serde_json::from_value(encoded).expect("it must parse back");
    assert_eq!(decoded, call);
}

#[test]
fn code_and_retrieval_variants_round_trip() {
    let code = ToolCall::Function(FunctionCall::Code(CodeInterpreterCall {
        code: "print(1)".to_string(),
        stdin: Some("input".to_string()),
    }));
    let encoded = serde_json::to_value(&code).expect("code must serialize");
    assert_eq!(encoded["type"], "code_interpreter");
    let decoded: ToolCall = serde_json::from_value(encoded).expect("code must parse back");
    assert_eq!(decoded, code);

    let retrieval = ToolCall::Function(FunctionCall::Retrieval(RetrievalCall {
        query: "rust serde".to_string(),
        max_results: Some(3),
    }));
    let encoded = serde_json::to_value(&retrieval).expect("retrieval must serialize");
    assert_eq!(encoded["type"], "retrieval");
    let decoded: ToolCall = serde_json::from_value(encoded).expect("retrieval must parse back");
    assert_eq!(decoded, retrieval);
}
