//! Training data: plain text, JSONL {"prompt","completion"}, JSONL {"messages", "tools"?} or {"text"}.
use crate::{chat::ChatTemplate, train::Ex, xarchive, Res, Tokenizer};
use serde_json::Value;
use std::path::Path;

/// Examples of at most `seq` tokens, each with the mask of the tokens to learn.
/// Plain text: documents split at blank lines (or one per line with `per_line`), all tokens learned.
pub fn examples(path: &Path, tok: &Tokenizer, tmpl: Option<&ChatTemplate>, eos: Option<u32>, per_line: bool, seq: usize) -> Res<Vec<Ex>> {
    let text = |t: &str| -> Res<Ex> { let mut ids = tok.encode(t, true)?; ids.extend(eos); let n = ids.len(); Ok((ids, vec![true; n])) };
    let mut docs: Vec<Ex> = vec![];
    // the archive X gives you: your own posts, one per document
    if path.extension().is_some_and(|e| e == "zip") {
        for p in xarchive::posts(&xarchive::read_zip(path)?)? { docs.push(text(&p)?) }
        return Ok(windows(docs, vec![], seq));
    }
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    from_text(&s, &path.display().to_string(), path.extension().is_some_and(|e| e == "jsonl"), tok, tmpl, eos, per_line, seq)
}

/// `examples` from text already in memory; `jsonl` says whether it is JSON lines, `name` goes in errors.
#[allow(clippy::too_many_arguments)]
pub fn from_text(s: &str, name: &str, jsonl: bool, tok: &Tokenizer, tmpl: Option<&ChatTemplate>, eos: Option<u32>, per_line: bool, seq: usize) -> Res<Vec<Ex>> {
    let text = |t: &str| -> Res<Ex> { let mut ids = tok.encode(t, true)?; ids.extend(eos); let n = ids.len(); Ok((ids, vec![true; n])) };
    let mut docs: Vec<Ex> = vec![]; let mut chats: Vec<Ex> = vec![];
    struct P<'a>(&'a str); impl P<'_> { fn display(&self) -> &str { self.0 } } let path = P(name);
    if xarchive::is_posts_js(s) {
        for p in xarchive::posts(&[s.to_string()])? { docs.push(text(&p)?) }
    } else if jsonl {
        for (i, line) in s.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
            let at = |e: String| format!("{}:{}: {e}", path.display(), i + 1);
            if v.get("messages").is_some() {
                chats.push(tmpl.ok_or_else(|| at("conversations need a model with a chat template".into()))?.conversation(tok, &v["messages"], v.get("tools").filter(|t| !t.is_null())).map_err(at)?); continue
            }
            docs.push(if let (Some(p), Some(c)) = (v["prompt"].as_str(), v["completion"].as_str()) {
                let mut ids = tok.encode(p, true).map_err(at)?; let n = ids.len();
                ids.extend(tok.encode(c, false).map_err(at)?); ids.extend(eos);
                let mask = (0..ids.len()).map(|j| j >= n).collect(); (ids, mask)
            } else if let Some(t) = v["text"].as_str() { text(t).map_err(at)? } else { return Err(at("expected \"messages\", \"prompt\" + \"completion\", or \"text\"".into())) });
        }
    } else {
        let parts: Vec<&str> = if per_line { s.lines().collect() } else { s.split("\n\n").collect() };
        for p in parts.iter().map(|p| p.trim()).filter(|p| !p.is_empty()) { docs.push(text(p)?) }
    }
    Ok(windows(docs, chats, seq))
}

/// Documents cut into windows of at most `seq` tokens. A conversation's windows each end just after an
/// assistant turn and reach back toward its start as far as `seq` allows, so answers train with their question;
/// a turn longer than `seq` is cut like plain text.
fn windows(docs: Vec<Ex>, chats: Vec<Ex>, seq: usize) -> Vec<Ex> {
    let seq = seq.max(2); let mut out = vec![]; let mut cold = docs;
    for (ids, mask) in chats {
        let mut segs: Vec<(usize, usize)> = vec![]; // runs of trained tokens
        for (i, &m) in mask.iter().enumerate() { if m { match segs.last_mut() { Some(s) if s.1 == i => s.1 = i + 1, _ => segs.push((i, i + 1)) } } }
        let mut i = 0;
        while i < segs.len() {
            if segs[i].1 - segs[i].0 + 1 > seq { cold.push((ids[segs[i].0 - 1..segs[i].1].to_vec(), mask[segs[i].0 - 1..segs[i].1].to_vec())); i += 1; continue }
            let mut j = i; while j + 1 < segs.len() && segs[j + 1].1.saturating_sub(seq) < segs[i].0 { j += 1 }
            let (end, from) = (segs[j].1, segs[j].1.saturating_sub(seq).min(segs[i].0 - 1));
            let m: Vec<bool> = (from..end).map(|p| p >= segs[i].0 && mask[p]).collect();
            out.push((ids[from..end].to_vec(), m)); i = j + 1;
        }
    }
    for (ids, mask) in cold {
        let mut at = 0;
        while at + 1 < ids.len() {
            let end = (at + seq.max(2)).min(ids.len());
            if mask[at + 1..end].iter().any(|&m| m) { let mut m = mask[at..end].to_vec(); m[0] = false; out.push((ids[at..end].to_vec(), m)) }
            at = end - 1; // the next window predicts from the last token of this one
        }
    }
    out
}

#[test]
fn conversation_windows_reach_back_and_train_each_answer_once() {
    // q a a q a a q a a: trained runs at 1..3, 4..6, 7..9
    let ids: Vec<u32> = (0..9).collect(); let mask: Vec<bool> = (0..9).map(|i| i % 3 != 0).collect();
    let w = windows(vec![], vec![(ids.clone(), mask.clone())], 6);
    let mut seen = vec![0; 9];
    for (x, m) in &w { assert!(x.len() <= 6); for (k, &t) in m.iter().enumerate() { if t { seen[x[k] as usize] += 1 } } assert!(!m[0]) }
    assert_eq!(seen, mask.iter().map(|&t| t as i32).collect::<Vec<_>>());
    assert_eq!(w[0].0, ids[0..6]); assert_eq!(w[1].0, ids[3..9]); // the second window starts with its question
    assert_eq!(windows(vec![], vec![(ids.clone(), mask.clone())], 64), vec![(ids, mask.iter().enumerate().map(|(i, &m)| m && i > 0).collect())]);
}

#[test]
fn windows_cover_every_target_once() {
    let tok = Tokenizer::from_json(r#"{"model":{"type":"BPE","vocab":{"a":0,"b":1,"Ġ":2},"merges":[]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}}"#).unwrap();
    let p = std::env::temp_dir().join("owlore_data_test.txt"); std::fs::write(&p, "abababab\n\nba").unwrap();
    let ex = examples(&p, &tok, None, None, false, 3).unwrap();
    let learned: usize = ex.iter().map(|(_, m)| m.iter().filter(|x| **x).count()).sum();
    assert_eq!(learned, 7 + 1); // every token after the first of each document, once
    assert!(ex.iter().all(|(i, _)| i.len() <= 3));
}
