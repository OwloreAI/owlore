//! Long-term memory: a JSONL file of {"kind": "rule"|"verdict"|"note", "text", "time"}. Rules always go into
//! the prompt; verdicts and notes come back when a new question shares their words.
use serde_json::{json, Value};
use std::{collections::HashSet, io::Write, path::PathBuf};

pub struct Entry { pub kind: String, pub text: String, pub time: String }
pub struct Memory { path: Option<PathBuf>, pub entries: Vec<Entry> }
pub const KINDS: [&str; 3] = ["rule", "verdict", "note"];

/// Words that match almost any note don't count: short ones (a, is, of) and a few common English ones.
const COMMON: [&str; 16] = ["the", "and", "for", "are", "was", "what", "when", "who", "how", "does", "with", "this", "that", "you", "your", "have"];
fn words(s: &str) -> HashSet<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 3 && !COMMON.contains(w)).map(str::to_string).collect()
}

impl Memory {
    /// A missing file is an empty memory; a broken line is an error rather than lost data.
    pub fn open(path: impl Into<PathBuf>) -> Result<Memory, String> {
        let path = path.into();
        let src = match std::fs::read_to_string(&path) { Ok(s) => s, Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(), Err(e) => return Err(format!("{}: {e}", path.display())) };
        let mut entries = vec![];
        for (i, l) in src.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(l).map_err(|e| format!("{} line {}: {e}", path.display(), i + 1))?;
            let s = |k: &str| v[k].as_str().unwrap_or("").to_string();
            entries.push(Entry { kind: s("kind"), text: s("text"), time: s("time") });
        }
        Ok(Memory { path: Some(path), entries })
    }

    pub fn in_memory() -> Memory { Memory { path: None, entries: vec![] } }

    pub fn add(&mut self, kind: &str, text: &str) -> Result<(), String> {
        if !KINDS.contains(&kind) { return Err(format!("unknown memory kind '{kind}' (rule, verdict or note)")) }
        let e = Entry { kind: kind.into(), text: text.trim().into(), time: crate::tools::now() };
        if e.text.is_empty() { return Err("nothing to remember".into()) }
        if let Some(p) = &self.path {
            let line = json!({"kind": e.kind, "text": e.text, "time": e.time}).to_string() + "\n";
            std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(line.as_bytes())).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        self.entries.push(e);
        Ok(())
    }

    pub fn rules(&self) -> Vec<&str> { self.entries.iter().filter(|e| e.kind == "rule").map(|e| e.text.as_str()).collect() }

    /// Verdicts and notes sharing the most words with `query`, newest first among ties; those sharing none are left out.
    pub fn recall(&self, query: &str, k: usize) -> Vec<&str> {
        let q = words(query);
        let mut hits: Vec<(usize, usize, &str)> = self.entries.iter().enumerate().filter(|(_, e)| e.kind != "rule")
            .map(|(i, e)| (words(&e.text).intersection(&q).count(), i, e.text.as_str())).filter(|h| h.0 > 0).collect();
        hits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        hits.into_iter().take(k).map(|h| h.2).collect()
    }
}

#[test]
fn recall_ranks_by_shared_words() {
    let mut m = Memory::in_memory();
    for t in ["My cat is named Mochi", "The office wifi password is in the drawer", "Mochi the cat likes tuna", "Dentist on Friday", "cat food brand: Whiskas"] { m.add("note", t).unwrap() }
    m.add("rule", "Answer in Spanish").unwrap();
    assert_eq!(m.recall("What does my cat Mochi like?", 3), ["Mochi the cat likes tuna", "My cat is named Mochi", "cat food brand: Whiskas"]);
    assert_eq!(m.recall("when is the dentist", 3), ["Dentist on Friday"]);
    assert!(m.recall("quantum physics", 3).is_empty());
    assert_eq!(m.rules(), ["Answer in Spanish"]);
    assert!(m.add("note", "  ").is_err() && m.add("fact", "x").is_err());
    m.add("verdict", "MOCHI token passed: the deployer pulled liquidity").unwrap();
    assert_eq!(m.recall("did the deployer pull liquidity", 3), ["MOCHI token passed: the deployer pulled liquidity"]);
}
