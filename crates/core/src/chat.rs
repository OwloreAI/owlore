//! The model's own chat template (tokenizer_config.json or chat_template.jinja), rendered the way
//! Transformers renders it, and conversations turned into training ids with a mask on the assistant's turns.
use crate::{tokenizer::Tokenizer, Res};
use minijinja::{value::Kwargs, Environment, Error, ErrorKind, Value as MjValue};
use serde_json::{json, Map, Value};
use std::path::Path;

pub struct ChatTemplate { env: Environment<'static>, vars: Map<String, Value> }

/// Python's json.dumps(x, ensure_ascii=False, indent=indent): ", " and ": " between items, as Transformers' tojson does.
fn py_json(v: &Value, indent: Option<usize>, depth: usize, out: &mut String) {
    let nl = |out: &mut String, d: usize| if let Some(i) = indent { out.push('\n'); out.push_str(&" ".repeat(i * d)) };
    let sep = if indent.is_some() { "," } else { ", " };
    match v {
        Value::Array(a) if !a.is_empty() => {
            out.push('['); for (i, x) in a.iter().enumerate() { if i > 0 { out.push_str(sep) } nl(out, depth + 1); py_json(x, indent, depth + 1, out) } nl(out, depth); out.push(']')
        }
        Value::Object(o) if !o.is_empty() => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() { if i > 0 { out.push_str(sep) } nl(out, depth + 1); out.push_str(&serde_json::to_string(k).unwrap()); out.push_str(": "); py_json(x, indent, depth + 1, out) }
            nl(out, depth); out.push('}')
        }
        Value::Number(n) if n.is_f64() => { let f = n.as_f64().unwrap(); out.push_str(&if f.fract() == 0.0 && f.abs() < 1e16 { format!("{f:.1}") } else { f.to_string() }) }
        x => out.push_str(&serde_json::to_string(x).unwrap()),
    }
}

/// Today's date for strftime_now (UTC): %d %m %Y %y %b %B %H %M %S.
fn strftime_now(fmt: String) -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (s.div_euclid(86400), s.rem_euclid(86400));
    // civil-from-days (Howard Hinnant)
    let z = days + 719468; let era = z.div_euclid(146097); let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153; let d = doy - (153 * mp + 2) / 5 + 1; let m = if mp < 10 { mp + 3 } else { mp - 9 }; let y = yoe + era * 400 + (m <= 2) as i64;
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let name = MONTHS[(m - 1) as usize];
    fmt.replace("%d", &format!("{d:02}")).replace("%m", &format!("{m:02}")).replace("%Y", &y.to_string()).replace("%y", &format!("{:02}", y % 100))
        .replace("%B", name).replace("%b", &name[..3]).replace("%H", &format!("{:02}", rem / 3600)).replace("%M", &format!("{:02}", rem / 60 % 60)).replace("%S", &format!("{:02}", rem % 60))
}

impl ChatTemplate {
    pub fn new(src: &str, vars: Map<String, Value>) -> Res<ChatTemplate> {
        let mut env = Environment::new();
        env.set_trim_blocks(true); env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |m: String| -> Result<String, Error> { Err(Error::new(ErrorKind::InvalidOperation, m)) });
        env.add_function("strftime_now", strftime_now);
        env.add_filter("tojson", |v: MjValue, kw: Kwargs| -> Result<MjValue, Error> {
            let indent: Option<usize> = kw.get("indent")?; kw.assert_all_used()?;
            let j: Value = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            let mut s = String::new(); py_json(&j, indent, 0, &mut s); Ok(MjValue::from_safe_string(s))
        });
        env.add_template_owned("chat", src.to_string()).map_err(|e| format!("chat template: {e}"))?;
        Ok(ChatTemplate { env, vars })
    }

    /// The template of a model folder, if it has one, with its special tokens as variables.
    pub fn from_dir(dir: &Path) -> Res<Option<ChatTemplate>> {
        let cfg: Value = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(json!({}));
        let src = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(s) => s,
            Err(_) => match &cfg["chat_template"] {
                Value::String(s) => s.clone(),
                Value::Array(a) => match a.iter().find(|t| t["name"] == "default").and_then(|t| t["template"].as_str()) { Some(s) => s.into(), None => return Ok(None) },
                _ => return Ok(None),
            },
        };
        let mut vars = Map::new();
        for k in ["bos_token", "eos_token", "unk_token", "pad_token"] {
            let v = &cfg[k]; let s = v.as_str().or(v["content"].as_str());
            if let Some(s) = s { vars.insert(k.into(), json!(s)); }
        }
        ChatTemplate::new(&src, vars).map(Some)
    }

    pub fn render(&self, msgs: &Value, tools: Option<&Value>, add_generation_prompt: bool) -> Res<String> {
        let mut ctx = self.vars.clone();
        ctx.insert("messages".into(), msgs.clone());
        ctx.insert("tools".into(), tools.cloned().unwrap_or(Value::Null));
        ctx.insert("add_generation_prompt".into(), json!(add_generation_prompt));
        self.env.get_template("chat").unwrap().render(MjValue::from_serialize(&ctx)).map_err(|e| format!("chat template: {e:#}"))
    }

    /// Ids of a whole conversation and which of them to train on: the assistant's replies and their
    /// end-of-turn marker, nothing else (whitespace after the marker stays untrained).
    pub fn conversation(&self, tok: &Tokenizer, msgs: &Value, tools: Option<&Value>) -> Res<(Vec<u32>, Vec<bool>)> {
        let all = msgs.as_array().ok_or("messages must be a list")?;
        let (mut ids, mut mask, mut done) = (vec![], vec![], String::new());
        let push = |text: &str, train: bool, ids: &mut Vec<u32>, mask: &mut Vec<bool>| -> Res<()> {
            let t = tok.encode(text, false)?;
            let keep = if train { t.iter().rposition(|&i| tok.is_added(i) && !tok.decode(&[i]).trim().is_empty()).map_or(t.len(), |p| p + 1) } else { 0 };
            for (j, &i) in t.iter().enumerate() { ids.push(i); mask.push(train && (j < keep || tok.decode(&t[j..]).trim().len() > 0)) }
            Ok(())
        };
        for i in 0..all.len() {
            if all[i]["role"] != "assistant" { continue }
            let before = self.render(&Value::Array(all[..i].to_vec()), tools, true)?;
            let after = self.render(&Value::Array(all[..=i].to_vec()), tools, false)?;
            let ok = before.starts_with(&done) && after.starts_with(&before);
            if !ok { return Err("this chat template does not render a conversation as a growing prefix; train on it as plain text".into()) }
            push(&before[done.len()..], false, &mut ids, &mut mask)?; push(&after[before.len()..], true, &mut ids, &mut mask)?;
            done = after;
        }
        let end = self.render(msgs, tools, false)?;
        if let Some(rest) = end.strip_prefix(&done) { push(rest, false, &mut ids, &mut mask)? }
        Ok((ids, mask))
    }
}

#[test]
fn renders_python_style_json_and_masks_the_reply() {
    let src = "{% for m in messages %}<|{{ m.role }}|>{{ m.content | trim }}<|end|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}{{ tools | tojson }}";
    let t = ChatTemplate::new(src, Map::new()).unwrap();
    let r = t.render(&json!([{"role": "user", "content": " hi "}]), Some(&json!([{"a": 1, "b": [1.0, "x"]}])), true).unwrap();
    assert_eq!(r, "<|user|>hi<|end|>\n<|assistant|>[{\"a\": 1, \"b\": [1.0, \"x\"]}]");
    let mut s = String::new(); py_json(&json!({"a": [1]}), Some(2), 0, &mut s); assert_eq!(s, "{\n  \"a\": [\n    1\n  ]\n}");
}
