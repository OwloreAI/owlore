//! Tool calls in model output: Qwen/Hermes, Mistral (both forms) and Llama 3.1 JSON.
use serde_json::{json, Value};

#[derive(Debug, PartialEq)]
pub struct Call { pub name: String, pub arguments: Value }

/// The JSON value at the start of `s` (after whitespace) and the text after it.
fn json_prefix(s: &str) -> Option<(Value, &str)> {
    let s = s.trim_start();
    let mut it = serde_json::Deserializer::from_str(s).into_iter::<Value>();
    let v = it.next()?.ok()?;
    Some((v, &s[it.byte_offset()..]))
}

fn call(v: &Value) -> Option<Call> {
    let name = v["name"].as_str().filter(|n| !n.is_empty())?.to_string();
    let arguments = match v.get("arguments").or(v.get("parameters")).cloned().unwrap_or(Value::Null) {
        Value::Null => json!({}),
        // some models write the arguments as a JSON string
        Value::String(s) => serde_json::from_str(&s).ok()?,
        a => a,
    };
    arguments.is_object().then_some(Call { name, arguments })
}

/// Every well-formed call in `text`; malformed ones are dropped, no calls means a final answer.
pub fn parse_calls(text: &str) -> Vec<Call> {
    if text.contains("<tool_call>") {
        return text.split("<tool_call>").skip(1).filter_map(|p| call(&json_prefix(p)?.0)).collect();
    }
    if let Some((_, rest)) = text.split_once("[TOOL_CALLS]") {
        if let Some((Value::Array(a), _)) = json_prefix(rest) { return a.iter().filter_map(call).collect() }
        // newer Mistral: [TOOL_CALLS]name[ARGS]{...}, repeated
        return rest.split("[TOOL_CALLS]").filter_map(|p| {
            let (name, args) = p.split_once("[ARGS]")?;
            call(&json!({"name": name.trim(), "arguments": json_prefix(args)?.0}))
        }).collect();
    }
    let t = text.trim();
    let t = t.strip_prefix("<|python_tag|>").unwrap_or(t);
    // Llama 3.1 answers with nothing but the JSON object, so prose that merely contains JSON is not a call
    match json_prefix(t) { Some((v, rest)) if rest.trim().is_empty() => call(&v).into_iter().collect(), _ => vec![] }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn names(t: &str) -> Vec<(String, Value)> { parse_calls(t).into_iter().map(|c| (c.name, c.arguments)).collect() }

    #[test]
    fn hermes_several_and_malformed() {
        let t = "ok\n<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"1+2\"}}\n</tool_call>\n<tool_call>{\"name\":\"now\",\"arguments\":\"{}\"}</tool_call>";
        assert_eq!(names(t), [("calculator".into(), json!({"expression": "1+2"})), ("now".into(), json!({}))]);
        assert_eq!(names("<tool_call>{\"name\": \"calculator\", \"arguments\": {</tool_call>"), []);
        assert_eq!(names("<tool_call>{\"arguments\": {}}</tool_call><tool_call>{\"name\":\"now\"}"), [("now".into(), json!({}))]);
        assert_eq!(names("<tool_call>{\"name\":\"x\",\"arguments\":[1]}</tool_call>"), []);
    }

    #[test]
    fn mistral_both_forms() {
        assert_eq!(names("[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}}, {\"name\": \"recall\", \"arguments\": {\"query\": \"cat\"}}]").len(), 2);
        assert_eq!(names("[TOOL_CALLS]calculator[ARGS]{\"expression\": \"2^3\"}[TOOL_CALLS]now[ARGS]{}"), [("calculator".into(), json!({"expression": "2^3"})), ("now".into(), json!({}))]);
        assert_eq!(names("[TOOL_CALLS][{\"name\": \"now\""), []);
        assert_eq!(names("[TOOL_CALLS]calculator{\"expression\": 1}"), []);
    }

    #[test]
    fn llama_json_only_when_whole_output() {
        assert_eq!(names("<|python_tag|>{\"name\": \"calculator\", \"parameters\": {\"expression\": \"3*3\"}}"), [("calculator".into(), json!({"expression": "3*3"}))]);
        assert_eq!(names(" {\"name\": \"now\", \"parameters\": {}} "), [("now".into(), json!({}))]);
        assert_eq!(names("Here: {\"name\": \"now\", \"parameters\": {}}"), []);
        assert_eq!(names("{\"name\": \"now\", \"parameters\": {}} and more"), []);
        assert_eq!(names("{\"answer\": 42}"), []);
        assert_eq!(names("The answer is 42."), []);
    }
}
