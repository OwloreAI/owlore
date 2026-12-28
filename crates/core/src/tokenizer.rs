//! BPE tokenizers from `tokenizer.json`: byte-level (GPT-2, Llama 3, Qwen2, SmolLM) and
//! SentencePiece-style with byte fallback (Gemma 3, Llama 2, Mistral).
use crate::Res;
use fancy_regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

#[derive(Clone, Copy, PartialEq)]
enum Join { Isolated, Removed, WithPrevious, WithNext }
enum Pre { Split(Regex, Join), ByteLevel { prefix: bool, regex: bool }, Metaspace { rep: char, prepend: Prepend, split: bool } }
#[derive(PartialEq)]
enum Prepend { Always, First, Never }
enum Norm { Nfc, Replace(String, String), Prepend(String) }

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    pub(crate) inv: Vec<String>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    added: Vec<(String, u32)>,
    pub(crate) special: std::collections::HashSet<u32>,
    /// merges in file order, and the llama.cpp name of the pre-tokenizer (for GGUF)
    pub(crate) merge_list: Vec<String>,
    pub(crate) pre_kind: &'static str,
    /// SentencePiece style: does the text get a leading space marker
    pub(crate) prepend: bool,
    by_byte: HashMap<u8, Vec<usize>>,
    norm: Vec<Norm>,
    pre: Vec<Pre>,
    pub(crate) byte_level: bool,
    byte_fallback: bool,
    ignore_merges: bool,
    pub(crate) unk: Option<u32>,
    pub(crate) bos: Vec<u32>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    /// SentencePiece decoding: the space marker, and how many leading spaces to drop
    strip: usize,
}

/// GPT-2's map from bytes to printable characters.
fn bytes_to_unicode() -> [char; 256] {
    let mut out = ['\0'; 256]; let mut n = 0;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = char::from_u32(if printable { b } else { n += 1; 255 + n }).unwrap();
    }
    out
}

fn split(s: &str, re: &Regex, how: Join) -> Res<Vec<String>> {
    let mut parts: Vec<(String, bool)> = vec![]; let mut at = 0;
    for m in re.find_iter(s) {
        let m = m.map_err(|e| format!("pre-tokenizer regex: {e}"))?;
        if m.start() > at { parts.push((s[at..m.start()].into(), false)) }
        if m.end() > m.start() { parts.push((m.as_str().into(), true)) }
        at = m.end();
    }
    if at < s.len() { parts.push((s[at..].into(), false)) }
    let mut out: Vec<String> = vec![]; let mut carry = String::new();
    for (p, is_match) in parts {
        match (how, is_match) {
            (Join::Removed, true) => {}
            (Join::WithPrevious, true) if !out.is_empty() => out.last_mut().unwrap().push_str(&p),
            (Join::WithNext, true) => carry.push_str(&p),
            _ => { out.push(carry.clone() + &p); carry.clear() }
        }
    }
    if !carry.is_empty() { out.push(carry) }
    Ok(out)
}

fn pattern(p: &Value) -> Res<Regex> {
    let s = p["Regex"].as_str().map(String::from).or(p["String"].as_str().map(fancy_regex::escape).map(|c| c.into_owned())).ok_or("Split: no pattern")?;
    Regex::new(&s).map_err(|e| format!("pre-tokenizer regex: {e}"))
}

fn read_pre(p: &Value, out: &mut Vec<Pre>) -> Res<()> {
    match p["type"].as_str() {
        None => {}
        Some("Sequence") => for x in p["pretokenizers"].as_array().ok_or("bad Sequence")? { read_pre(x, out)? },
        Some("Split") => {
            if p["invert"].as_bool().unwrap_or(false) { return Err("Split with invert not supported".into()) }
            let how = match p["behavior"].as_str() { Some("Isolated") => Join::Isolated, Some("Removed") => Join::Removed, Some("MergedWithPrevious") => Join::WithPrevious, Some("MergedWithNext") => Join::WithNext, b => return Err(format!("Split behavior {b:?} not supported")) };
            out.push(Pre::Split(pattern(&p["pattern"])?, how))
        }
        Some("Digits") => out.push(Pre::Split(Regex::new(if p["individual_digits"].as_bool().unwrap_or(false) { r"\p{N}" } else { r"\p{N}+" }).unwrap(), Join::Isolated)),
        Some("ByteLevel") => out.push(Pre::ByteLevel { prefix: p["add_prefix_space"].as_bool().unwrap_or(false), regex: p["use_regex"].as_bool().unwrap_or(true) }),
        Some("Metaspace") => out.push(Pre::Metaspace {
            rep: p["replacement"].as_str().and_then(|s| s.chars().next()).unwrap_or('▁'),
            prepend: match p["prepend_scheme"].as_str() { Some("never") => Prepend::Never, Some("first") => Prepend::First, _ if p["add_prefix_space"].as_bool() == Some(false) => Prepend::Never, _ => Prepend::Always },
            split: p["split"].as_bool().unwrap_or(true),
        }),
        Some(t) => return Err(format!("pre-tokenizer {t} not supported")),
    }
    Ok(())
}

fn read_norm(n: &Value, out: &mut Vec<Norm>) -> Res<()> {
    match n["type"].as_str() {
        None => {}
        Some("Sequence") => for x in n["normalizers"].as_array().ok_or("bad Sequence")? { read_norm(x, out)? },
        Some("NFC") => out.push(Norm::Nfc),
        Some("Prepend") => out.push(Norm::Prepend(n["prepend"].as_str().unwrap_or("").into())),
        Some("Replace") => out.push(Norm::Replace(n["pattern"]["String"].as_str().ok_or("Replace: only String patterns are supported")?.into(), n["content"].as_str().unwrap_or("").into())),
        Some(t) => return Err(format!("normalizer {t} not supported")),
    }
    Ok(())
}

impl Tokenizer {
    pub fn from_json(s: &str) -> Res<Tokenizer> {
        let v: Value = serde_json::from_str(s).map_err(|e| format!("tokenizer.json: {e}"))?;
        let m = &v["model"];
        if m["type"].as_str() != Some("BPE") { return Err(format!("tokenizer model {} not supported (BPE only)", m["type"])) }
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (k, id) in m["vocab"].as_object().ok_or("tokenizer: no vocab")? { vocab.insert(k.clone(), id.as_u64().ok_or("bad vocab id")? as u32); }
        let mut added = vec![]; let mut special = std::collections::HashSet::new();
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            let (c, id) = (t["content"].as_str().unwrap_or("").to_string(), t["id"].as_u64().ok_or("bad added token id")? as u32);
            if t["special"].as_bool() == Some(true) { special.insert(id); }
            if !c.is_empty() { vocab.entry(c.clone()).or_insert(id); added.push((c, id)) }
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut by_byte: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, a) in added.iter().enumerate() { by_byte.entry(a.0.as_bytes()[0]).or_default().push(i) }
        let mut inv = vec![String::new(); vocab.values().max().map_or(0, |x| *x as usize + 1)];
        for (k, &id) in &vocab { inv[id as usize] = k.clone() }
        let mut merges = HashMap::new(); let mut merge_list = vec![];
        for (rank, mg) in m["merges"].as_array().ok_or("tokenizer: no merges")?.iter().enumerate() {
            let (a, b) = match mg {
                Value::String(s) => s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).ok_or("bad merge")?,
                Value::Array(p) => (p[0].as_str().unwrap_or("").into(), p[1].as_str().unwrap_or("").into()),
                _ => return Err("bad merge".into()),
            };
            if let (Some(&x), Some(&y), Some(&z)) = (vocab.get(&a), vocab.get(&b), vocab.get(&(a.clone() + &b))) { merges.entry((x, y)).or_insert((rank as u32, z)); }
            merge_list.push(format!("{a} {b}"));
        }
        let mut pre = vec![]; read_pre(&v["pre_tokenizer"], &mut pre)?;
        let mut norm = vec![]; read_norm(&v["normalizer"], &mut norm)?;
        let byte_level = pre.iter().any(|p| matches!(p, Pre::ByteLevel { .. }));
        let pats = v["pre_tokenizer"].to_string();
        let pre_kind = if pats.contains("\\\\p{N}{1,3}") { "llama-bpe" } else if pats.contains("\\\\p{N}|") { "qwen2" } else if pats.contains("\"Digits\"") { "smollm" } else { "gpt-2" };
        let prepend = norm.iter().any(|n| matches!(n, Norm::Prepend(_))) || pre.iter().any(|p| matches!(p, Pre::Metaspace { prepend, .. } if *prepend != Prepend::Never));
        // BOS from the post-processor's template (Llama 3, Gemma)
        let pp = &v["post_processor"];
        let tp = if pp["type"] == "Sequence" { pp["processors"].as_array().and_then(|a| a.iter().find(|x| x["type"] == "TemplateProcessing")).cloned() } else if pp["type"] == "TemplateProcessing" { Some(pp.clone()) } else { None };
        let bos = tp.map(|tp| tp["single"].as_array().into_iter().flatten().take_while(|x| x.get("Sequence").is_none()).filter_map(|x| x["SpecialToken"]["id"].as_str().and_then(|n| vocab.get(n).cloned())).collect()).unwrap_or_default();
        let dec = &v["decoder"];
        let decs: Vec<Value> = if dec["type"] == "Sequence" { dec["decoders"].as_array().cloned().unwrap_or_default() } else { vec![dec.clone()] };
        let strip = decs.iter().find_map(|d| match d["type"].as_str() {
            Some("Strip") => d["start"].as_u64().map(|x| x as usize),
            Some("Metaspace") => Some(if d["prepend_scheme"] == "never" || d["add_prefix_space"] == false { 0 } else { 1 }),
            _ => None,
        }).unwrap_or(0);
        let b2u = bytes_to_unicode();
        Ok(Tokenizer {
            unk: m["unk_token"].as_str().and_then(|u| vocab.get(u).cloned()),
            vocab, inv, merges, added, by_byte, norm, pre, byte_level, special, merge_list, pre_kind, prepend,
            byte_fallback: m["byte_fallback"].as_bool().unwrap_or(false), ignore_merges: m["ignore_merges"].as_bool().unwrap_or(false),
            bos, u2b: b2u.iter().enumerate().map(|(i, c)| (*c, i as u8)).collect(), b2u, strip,
        })
    }

    pub fn vocab_size(&self) -> usize { self.inv.len() }
    pub fn token_id(&self, s: &str) -> Option<u32> { self.vocab.get(s).cloned() }
    /// An added token: a chat marker or other special token, matched whole before tokenizing.
    pub fn is_added(&self, id: u32) -> bool { self.added.iter().any(|a| a.1 == id) }
    pub fn token(&self, id: u32) -> Option<&str> { self.inv.get(id as usize).map(|s| s.as_str()) }

    /// shortcut: merges by rescanning (quadratic in the piece length); a whole SentencePiece paragraph is one piece, so use a heap if long texts get slow
    fn bpe(&self, w: &str, out: &mut Vec<u32>) {
        if self.ignore_merges { if let Some(&id) = self.vocab.get(w) { out.push(id); return } }
        let mut ids: Vec<u32> = vec![]; let mut buf = [0u8; 4];
        for c in w.chars() {
            let s = c.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(&*s) { ids.push(id); continue }
            let bytes: Option<Vec<u32>> = if self.byte_fallback { s.bytes().map(|b| self.vocab.get(&format!("<0x{b:02X}>")).cloned()).collect() } else { None };
            match (bytes, self.unk) { (Some(b), _) => ids.extend(b), (None, Some(u)) => if ids.last() != Some(&u) { ids.push(u) }, (None, None) => {} }
        }
        loop {
            let best = (0..ids.len().saturating_sub(1)).filter_map(|i| self.merges.get(&(ids[i], ids[i + 1])).map(|&(r, z)| (r, i, z))).min();
            match best { Some((_, i, z)) => { ids[i] = z; ids.remove(i + 1); } None => break }
        }
        out.extend(ids);
    }

    fn encode_plain(&self, text: &str, at_start: bool, out: &mut Vec<u32>) -> Res<()> {
        let mut s = text.to_string();
        for n in &self.norm {
            s = match n { Norm::Nfc => s.nfc().collect(), Norm::Replace(a, b) => s.replace(a.as_str(), b), Norm::Prepend(p) => if s.is_empty() { s } else { p.clone() + &s } };
        }
        let mut pieces = vec![s];
        for p in &self.pre {
            let mut next = vec![];
            for (i, piece) in pieces.iter().enumerate() {
                match p {
                    Pre::Split(re, how) => next.extend(split(piece, re, *how)?),
                    Pre::ByteLevel { prefix, regex } => {
                        let piece = if *prefix && !piece.starts_with(' ') { format!(" {piece}") } else { piece.clone() };
                        if *regex { next.extend(split(&piece, &Regex::new(GPT2).unwrap(), Join::Isolated)?) } else { next.push(piece) }
                    }
                    Pre::Metaspace { rep, prepend, split: sp } => {
                        let mut t = piece.replace(' ', &rep.to_string());
                        if (*prepend == Prepend::Always || (*prepend == Prepend::First && at_start && i == 0)) && !t.starts_with(*rep) { t.insert(0, *rep) }
                        if *sp { next.extend(split(&t, &Regex::new(&fancy_regex::escape(&rep.to_string())).unwrap(), Join::WithNext)?) } else { next.push(t) }
                    }
                }
            }
            pieces = next;
        }
        for piece in pieces.iter().filter(|p| !p.is_empty()) {
            if self.byte_level { self.bpe(&piece.bytes().map(|b| self.b2u[b as usize]).collect::<String>(), out) } else { self.bpe(piece, out) }
        }
        Ok(())
    }

    /// Text to ids; `special` adds what the post-processor adds (a BOS for Llama 3 and Gemma).
    pub fn encode(&self, text: &str, special: bool) -> Res<Vec<u32>> {
        let mut out = if special { self.bos.clone() } else { vec![] };
        // added tokens (chat markers, specials) are matched first, longest first; the text between them is tokenized normally
        let (b, mut from, mut i) = (text.as_bytes(), 0, 0);
        while i < b.len() {
            let hit = self.by_byte.get(&b[i]).and_then(|c| c.iter().map(|&k| &self.added[k]).find(|a| b[i..].starts_with(a.0.as_bytes())));
            match hit {
                Some((c, id)) => { if i > from { self.encode_plain(&text[from..i], from == 0, &mut out)? } out.push(*id); i += c.len(); from = i }
                None => i += 1,
            }
        }
        if from < b.len() { self.encode_plain(&text[from..], from == 0, &mut out)? }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = vec![];
        for &id in ids {
            let t = self.inv.get(id as usize).map_or("", |s| s.as_str());
            if self.byte_level {
                for c in t.chars() { match self.u2b.get(&c) { Some(b) => bytes.push(*b), None => bytes.extend(c.to_string().bytes()) } }
            } else if let Some(b) = t.strip_prefix("<0x").and_then(|x| x.strip_suffix('>')).filter(|x| x.len() == 2).and_then(|x| u8::from_str_radix(x, 16).ok()) {
                bytes.push(b)
            } else { bytes.extend(t.replace('▁', " ").bytes()) }
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        let n = s.chars().take(self.strip).take_while(|c| *c == ' ').count();
        s[n..].to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_level_merges_by_rank_and_round_trips() {
        let t = Tokenizer::from_json(r#"{"model":{"type":"BPE","vocab":{"h":0,"i":1,"Ġ":2,"hi":3,"Ġh":4,"Ġhi":5,"!":6},"merges":["Ġ h","Ġh i","h i"]},
            "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},"decoder":{"type":"ByteLevel"},
            "added_tokens":[{"id":7,"content":"<|end|>","special":true}]}"#).unwrap();
        let ids = t.encode("hi hi<|end|>!", false).unwrap();
        assert_eq!(ids, [3, 5, 7, 6]); assert_eq!(t.decode(&ids), "hi hi<|end|>!");
    }
    #[test]
    fn sentencepiece_byte_fallback() {
        let t = Tokenizer::from_json(r#"{"model":{"type":"BPE","byte_fallback":true,"vocab":{"▁":0,"a":1,"▁a":2,"<0xC3>":3,"<0xA9>":4},"merges":[["▁","a"]]},
            "normalizer":{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]},
            "decoder":{"type":"Sequence","decoders":[{"type":"Replace"},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}}"#).unwrap();
        let ids = t.encode("a é", false).unwrap();
        assert_eq!(ids, [2, 0, 3, 4]); assert_eq!(t.decode(&ids), "a é");
    }
}
