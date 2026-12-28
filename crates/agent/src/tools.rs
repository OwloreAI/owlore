//! The agent's tools: deterministic Rust functions, no file, network or shell access. The research tools
//! take JSON and return JSON, so the same data always gives the same flags and every number can be checked.
use crate::memory::Memory;
use owlore_core::Res;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Tool definitions in the OpenAI function schema, as chat templates expect them: the research tools first.
pub fn definitions() -> Value {
    let f = |name: &str, desc: &str, params: Value| json!({"type": "function", "function": {"name": name, "description": desc, "parameters": params}});
    let p = |props: Value, req: &[&str]| json!({"type": "object", "properties": props, "required": req});
    json!([
        f("holder_map", "Concentration of a token's holders: share of the top wallets, the largest single wallet, and clusters of wallets funded by the same source.", holder_params()),
        f("liquidity_check", "Liquidity of a token's pools against its market cap, how much of it is locked, and when the first lock ends.", liquidity_params()),
        f("deployer_trace", "Track record of the wallet that deployed a token: how many tokens it launched and how many lost their liquidity or most of their value.", deployer_params()),
        f("flow_scan", "Net token flows of watched wallets over a time window, and the largest single moves.", flow_params()),
        f("calculator", "Evaluate an arithmetic expression with + - * / ^ and parentheses, e.g. (2+3)*4.5", p(json!({"expression": {"type": "string", "description": "The expression"}}), &["expression"])),
        f("now", "The current date and time (UTC)", p(json!({}), &[])),
        f("remember", "Save a note to long-term memory", p(json!({"text": {"type": "string", "description": "What to remember"}}), &["text"])),
        f("recall", "Search long-term memory for notes and past verdicts about a topic", p(json!({"query": {"type": "string", "description": "Words to look for"}}), &["query"])),
    ])
}

/// One research tool on its arguments; None when `name` is not one.
pub fn research(name: &str, a: &Value) -> Option<Res<Value>> {
    Some(match name { "holder_map" => holder_map(a), "liquidity_check" => liquidity_check(a), "deployer_trace" => deployer_trace(a), "flow_scan" => flow_scan(a), _ => return None })
}

/// A research tool on JSON text, for the command line: the same function the agent calls. A whole data file
/// (tool name to arguments, as `--data` takes it) works too: the tool's own entry is used.
pub fn run_tool(name: &str, args_json: &str) -> Res<String> {
    let v: Value = serde_json::from_str(args_json).map_err(|e| format!("arguments: {e}"))?;
    let a = v.get(name).filter(|x| x.is_object()).unwrap_or(&v);
    let r = research(name, a).ok_or_else(|| format!("unknown tool {name}"))??;
    Ok(serde_json::to_string_pretty(&r).unwrap())
}

/// Run one tool; problems come back as text for the model to read (`{"error": ..}` for the research tools).
pub fn call(name: &str, args: &Value, mem: &mut Memory) -> String {
    if let Some(r) = research(name, args) { return r.unwrap_or_else(|e| json!({"error": e})).to_string() }
    let arg = |k: &str| args[k].as_str().map(str::to_string).ok_or(format!("error: missing string argument '{k}'"));
    let r = match name {
        "calculator" => arg("expression").and_then(|e| calculate(&e).map(fmt).map_err(|e| format!("error: {e}"))),
        "now" => Ok(now()),
        "remember" => arg("text").and_then(|t| mem.add("note", &t).map(|_| "saved".to_string()).map_err(|e| format!("error: {e}"))),
        "recall" => arg("query").map(|q| { let n = mem.recall(&q, 3); if n.is_empty() { "nothing found".into() } else { n.join("\n") } }),
        _ => Err(format!("error: unknown tool '{name}'")),
    };
    r.unwrap_or_else(|e| e)
}

/// Current UTC time, through the chat template's strftime_now so the calendar code lives in one place.
pub fn now() -> String {
    owlore_core::chat::ChatTemplate::new("{{ strftime_now('%Y-%m-%d %H:%M:%S') }} UTC", Default::default()).and_then(|t| t.render(&json!([]), None, false)).unwrap_or_default()
}

fn fmt(v: f64) -> String { if v.fract() == 0.0 && v.abs() < 1e15 { format!("{}", v as i64) } else { v.to_string() } }

/// + - * / ^ and parentheses with the usual precedence; ^ is right-associative and binds tighter than unary minus.
pub fn calculate(e: &str) -> Result<f64, String> {
    let mut p = P { s: e.as_bytes(), i: 0 };
    let v = p.sum()?;
    p.ws();
    if p.i < p.s.len() { return Err(format!("unexpected '{}' at position {}", e[p.i..].chars().next().unwrap(), p.i + 1)) }
    if !v.is_finite() { return Err("the result is not a finite number".into()) }
    Ok(v)
}

struct P<'a> { s: &'a [u8], i: usize }
impl P<'_> {
    fn ws(&mut self) { while self.s.get(self.i).is_some_and(|c| c.is_ascii_whitespace()) { self.i += 1 } }
    fn eat(&mut self, c: u8) -> bool { self.ws(); let hit = self.s.get(self.i) == Some(&c); if hit { self.i += 1 } hit }
    fn sum(&mut self) -> Result<f64, String> {
        let mut v = self.product()?;
        loop { if self.eat(b'+') { v += self.product()? } else if self.eat(b'-') { v -= self.product()? } else { return Ok(v) } }
    }
    fn product(&mut self) -> Result<f64, String> {
        let mut v = self.unary()?;
        loop {
            if self.eat(b'*') { v *= self.unary()? } else if self.eat(b'/') { let d = self.unary()?; if d == 0.0 { return Err("division by zero".into()) } v /= d } else { return Ok(v) }
        }
    }
    fn unary(&mut self) -> Result<f64, String> { if self.eat(b'-') { Ok(-self.unary()?) } else if self.eat(b'+') { self.unary() } else { self.power() } }
    fn power(&mut self) -> Result<f64, String> { let b = self.atom()?; if self.eat(b'^') { Ok(b.powf(self.unary()?)) } else { Ok(b) } }
    fn atom(&mut self) -> Result<f64, String> {
        if self.eat(b'(') { let v = self.sum()?; return if self.eat(b')') { Ok(v) } else { Err("missing ')'".into()) } }
        let start = self.i;
        while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit() || *c == b'.') { self.i += 1 }
        let t = std::str::from_utf8(&self.s[start..self.i]).unwrap();
        if t.is_empty() { return Err(if start < self.s.len() { format!("expected a number at position {}", start + 1) } else { "unexpected end of expression".into() }) }
        t.parse().map_err(|_| format!("bad number '{t}'"))
    }
}

// ---------- research tools: helpers ----------

fn num(v: &Value) -> Option<f64> { v.as_f64().or_else(|| v.as_str().and_then(|s| s.replace('_', "").parse().ok())) }
fn field<'a>(a: &'a Value, k: &str) -> Res<&'a Value> { a.get(k).filter(|v| !v.is_null()).ok_or_else(|| format!("missing \"{k}\"")) }
fn list<'a>(a: &'a Value, k: &str) -> Res<&'a Vec<Value>> { field(a, k)?.as_array().ok_or_else(|| format!("\"{k}\" must be a list")) }
fn round(x: f64, d: i32) -> f64 { let p = 10f64.powi(d); (x * p).round() / p }
/// A threshold the user set under "rules" in the data, or the default.
fn rule(a: &Value, k: &str, d: f64) -> f64 { a.get("rules").and_then(|r| r.get(k)).and_then(num).unwrap_or(d) }
fn by_desc(x: f64, y: f64) -> std::cmp::Ordering { y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal) }

// ---------- holder_map ----------

fn holder_params() -> Value {
    json!({"type": "object", "properties": {
        "supply": {"type": "number", "description": "Total supply, in the same units as the balances"},
        "holders": {"type": "array", "description": "Wallets with their balance and, when known, the wallet that first funded them", "items": {"type": "object", "properties": {"address": {"type": "string"}, "balance": {"type": "number"}, "funded_by": {"type": "string"}, "label": {"type": "string", "description": "pool, burn, exchange or team, when known"}}, "required": ["address", "balance"]}},
        "top": {"type": "integer", "description": "How many of the largest wallets to sum", "default": 10},
        "rules": {"type": "object", "description": "Thresholds in percent: max_wallet (default 5), max_cluster (20), max_top (30)"}
    }, "required": ["supply", "holders"]})
}

pub fn holder_map(a: &Value) -> Res<Value> {
    let supply = num(field(a, "supply")?).filter(|s| *s > 0.0).ok_or("\"supply\" must be a positive number")?;
    let top = a.get("top").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
    // pools, burn addresses and exchanges hold tokens for everyone: they are reported, not counted as owners
    let mut owners: Vec<(String, f64, Option<String>)> = vec![]; let mut excluded = Map::new();
    for h in list(a, "holders")? {
        let addr = h["address"].as_str().ok_or("a holder has no address")?.to_string();
        let bal = num(&h["balance"]).ok_or_else(|| format!("{addr}: balance is not a number"))?;
        match h["label"].as_str() {
            Some(l @ ("pool" | "burn" | "exchange")) => { excluded.insert(addr, json!({"label": l, "pct": round(100.0 * bal / supply, 2)})); }
            _ => owners.push((addr, bal, h["funded_by"].as_str().map(str::to_string))),
        }
    }
    owners.sort_by(|x, y| by_desc(x.1, y.1));
    let pct = |b: f64| round(100.0 * b / supply, 2);
    let top_sum: f64 = owners.iter().take(top).map(|o| o.1).sum();
    let hhi: f64 = owners.iter().map(|o| (100.0 * o.1 / supply).powi(2)).sum();
    // wallets funded by the same source act as one holder
    let mut groups: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    for (addr, bal, f) in &owners { if let Some(f) = f { groups.entry(f.clone()).or_default().push((addr.clone(), *bal)) } }
    let mut clusters: Vec<Value> = groups.into_iter().filter(|(_, w)| w.len() >= 2).map(|(f, w)| {
        let s: f64 = w.iter().map(|x| x.1).sum(); json!({"funded_by": f, "wallets": w.len(), "pct": pct(s), "addresses": w.iter().map(|x| x.0.clone()).collect::<Vec<_>>()})
    }).collect();
    clusters.sort_by(|x, y| by_desc(x["pct"].as_f64().unwrap_or(0.0), y["pct"].as_f64().unwrap_or(0.0)));
    let largest = owners.first().map(|o| json!({"address": o.0, "pct": pct(o.1)})).unwrap_or(Value::Null);
    let mut flags = vec![];
    let (mw, mc, mt) = (rule(a, "max_wallet", 5.0), rule(a, "max_cluster", 20.0), rule(a, "max_top", 30.0));
    if let Some(p) = largest["pct"].as_f64() { if p > mw { flags.push(format!("one wallet holds {p}%, above the {mw}% rule")) } }
    if let Some(c) = clusters.first() { let p = c["pct"].as_f64().unwrap_or(0.0); if p > mc { flags.push(format!("{} wallets funded by {} hold {p}%, above the {mc}% rule", c["wallets"], c["funded_by"].as_str().unwrap_or("?"))) } }
    if pct(top_sum) > mt { flags.push(format!("the top {top} hold {}%, above the {mt}% rule", pct(top_sum))) }
    Ok(json!({"holders_counted": owners.len(), "top": top, "top_pct": pct(top_sum), "largest": largest, "hhi": round(hhi, 1),
              "clusters": clusters, "excluded": excluded, "flags": flags, "pass": flags.is_empty()}))
}

// ---------- liquidity_check ----------

fn liquidity_params() -> Value {
    json!({"type": "object", "properties": {
        "market_cap_usd": {"type": "number"},
        "pools": {"type": "array", "items": {"type": "object", "properties": {"dex": {"type": "string"}, "liquidity_usd": {"type": "number"}, "locked_pct": {"type": "number", "description": "Share of the pool's LP tokens that are locked or burnt"}, "unlock_at": {"type": "integer", "description": "Unix time the lock ends; absent if burnt"}}, "required": ["liquidity_usd"]}},
        "now": {"type": "integer", "description": "Unix time to measure the lock from"},
        "rules": {"type": "object", "description": "min_ratio in percent of market cap (default 5), min_locked percent (80), min_lock_days (30)"}
    }, "required": ["market_cap_usd", "pools"]})
}

pub fn liquidity_check(a: &Value) -> Res<Value> {
    let mcap = num(field(a, "market_cap_usd")?).filter(|m| *m > 0.0).ok_or("\"market_cap_usd\" must be a positive number")?;
    let now = a.get("now").and_then(|v| v.as_i64());
    let (mut total, mut locked, mut first_unlock) = (0.0, 0.0, None::<i64>);
    let mut pools = vec![];
    for p in list(a, "pools")? {
        let liq = num(&p["liquidity_usd"]).ok_or("a pool has no liquidity_usd")?; let lp = num(&p["locked_pct"]).unwrap_or(0.0).clamp(0.0, 100.0);
        total += liq; locked += liq * lp / 100.0;
        if lp > 0.0 { if let Some(u) = p["unlock_at"].as_i64() { first_unlock = Some(first_unlock.map_or(u, |f| f.min(u))) } }
        pools.push(json!({"dex": p["dex"], "liquidity_usd": liq, "locked_pct": lp}));
    }
    let ratio = 100.0 * total / mcap; let locked_pct = if total > 0.0 { 100.0 * locked / total } else { 0.0 };
    let days = match (first_unlock, now) { (Some(u), Some(n)) => Some(round((u - n) as f64 / 86400.0, 1)), _ => None };
    let (mr, ml, md) = (rule(a, "min_ratio", 5.0), rule(a, "min_locked", 80.0), rule(a, "min_lock_days", 30.0));
    let mut flags = vec![];
    if ratio < mr { flags.push(format!("liquidity is {}% of market cap, under the {mr}% rule", round(ratio, 2))) }
    if locked_pct < ml { flags.push(format!("only {}% of the liquidity is locked, under the {ml}% rule", round(locked_pct, 1))) }
    if let Some(d) = days { if d < md { flags.push(if d <= 0.0 { "the liquidity lock has already ended".to_string() } else { format!("the first lock ends in {d} days, under the {md}-day rule") }) } }
    Ok(json!({"liquidity_usd": round(total, 2), "ratio_to_mcap_pct": round(ratio, 2), "locked_pct": round(locked_pct, 1), "first_unlock_in_days": days, "pools": pools, "flags": flags, "pass": flags.is_empty()}))
}

// ---------- deployer_trace ----------

fn deployer_params() -> Value {
    json!({"type": "object", "properties": {
        "deployer": {"type": "string"},
        "launches": {"type": "array", "description": "Earlier tokens from the same wallet", "items": {"type": "object", "properties": {"token": {"type": "string"}, "launched_at": {"type": "integer"}, "peak_mcap_usd": {"type": "number"}, "current_mcap_usd": {"type": "number"}, "liquidity_removed": {"type": "boolean"}}, "required": ["token"]}},
        "rules": {"type": "object", "description": "max_launches (default 5), dead_below_pct of peak (5)"}
    }, "required": ["deployer", "launches"]})
}

pub fn deployer_trace(a: &Value) -> Res<Value> {
    let dep = field(a, "deployer")?.as_str().ok_or("\"deployer\" must be text")?;
    let dead_below = rule(a, "dead_below_pct", 5.0); let ls = list(a, "launches")?;
    let (mut pulled, mut dead, mut alive) = (vec![], vec![], vec![]);
    for l in ls {
        let t = l["token"].as_str().unwrap_or("?").to_string();
        if l["liquidity_removed"].as_bool() == Some(true) { pulled.push(t); continue }
        match (num(&l["peak_mcap_usd"]), num(&l["current_mcap_usd"])) {
            (Some(p), Some(c)) if p > 0.0 && 100.0 * c / p < dead_below => dead.push(t),
            _ => alive.push(t),
        }
    }
    let mut flags = vec![];
    if !pulled.is_empty() { flags.push(format!("{} earlier token(s) had their liquidity pulled", pulled.len())) }
    if ls.len() as f64 > rule(a, "max_launches", 5.0) { flags.push(format!("serial launcher: {} earlier tokens", ls.len())) }
    if !dead.is_empty() && dead.len() * 2 >= ls.len() { flags.push(format!("{} of {} earlier tokens lost more than {}% from their peak", dead.len(), ls.len(), 100.0 - dead_below)) }
    Ok(json!({"deployer": dep, "launches": ls.len(), "liquidity_pulled": pulled, "collapsed": dead, "still_alive": alive, "flags": flags, "pass": flags.is_empty()}))
}

// ---------- flow_scan ----------

fn flow_params() -> Value {
    json!({"type": "object", "properties": {
        "transfers": {"type": "array", "items": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "amount": {"type": "number"}, "ts": {"type": "integer"}}, "required": ["from", "to", "amount"]}},
        "watch": {"type": "array", "items": {"type": "string"}, "description": "Wallets to follow; all of them when absent"},
        "since": {"type": "integer"}, "until": {"type": "integer"},
        "pools": {"type": "array", "items": {"type": "string"}, "description": "Pool addresses: a transfer into a pool is a sell, out of it a buy"}
    }, "required": ["transfers"]})
}

pub fn flow_scan(a: &Value) -> Res<Value> {
    let since = a.get("since").and_then(|v| v.as_i64()).unwrap_or(i64::MIN); let until = a.get("until").and_then(|v| v.as_i64()).unwrap_or(i64::MAX);
    let strs = |k: &str| a.get(k).and_then(|w| w.as_array()).map(|w| w.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>());
    let (watch, pools) = (strs("watch"), strs("pools").unwrap_or_default());
    let watched = |w: &str| watch.as_ref().map_or(!pools.iter().any(|p| p == w), |v| v.iter().any(|x| x == w));
    let mut net: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new(); // received, sent, sold into pools
    let mut moves = vec![];
    for t in list(a, "transfers")? {
        let ts = t["ts"].as_i64().unwrap_or(0); if ts < since || ts > until { continue }
        let (f, to) = (t["from"].as_str().unwrap_or(""), t["to"].as_str().unwrap_or("")); let amt = num(&t["amount"]).ok_or("a transfer has no amount")?;
        if watched(to) { net.entry(to.into()).or_default().0 += amt }
        if watched(f) { let e = net.entry(f.into()).or_default(); e.1 += amt; if pools.iter().any(|p| p == to) { e.2 += amt } }
        if watched(f) || watched(to) { moves.push((amt, json!({"from": f, "to": to, "amount": amt, "ts": ts}))) }
    }
    moves.sort_by(|x, y| by_desc(x.0, y.0));
    let mut wallets: Vec<Value> = net.into_iter().map(|(w, (r, s, sold))| json!({"wallet": w, "received": r, "sent": s, "net": r - s, "sold_to_pools": sold})).collect();
    wallets.sort_by(|x, y| by_desc(y["net"].as_f64().unwrap_or(0.0), x["net"].as_f64().unwrap_or(0.0)));
    let sellers: Vec<Value> = wallets.iter().filter(|w| w["sold_to_pools"].as_f64().unwrap_or(0.0) > 0.0).map(|w| w["wallet"].clone()).collect();
    Ok(json!({"wallets": wallets, "largest_moves": moves.into_iter().take(5).map(|m| m.1).collect::<Vec<_>>(), "selling": sellers}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calculator_precedence_and_errors() {
        for (e, v) in [("37*91+12", 3379.0), ("1+2*3", 7.0), ("(1+2)*3", 9.0), ("2^3^2", 512.0), ("-2^2", -4.0), ("2^-1", 0.5), ("10-4-3", 3.0), ("8/4/2", 1.0), (" 1.5 * -2 ", -3.0), ("2*(3+(4-1))^2", 72.0), ("--3", 3.0)] {
            assert_eq!(calculate(e), Ok(v), "{e}");
        }
        for e in ["1/0", "1+", "(1+2", "2 3", "abc", "", "1..2", "10^400"] { assert!(calculate(e).is_err(), "{e}") }
        assert_eq!(fmt(3379.0), "3379"); assert_eq!(fmt(0.5), "0.5");
        let mut m = Memory::in_memory();
        assert_eq!(call("calculator", &json!({"expression": "1/0"}), &mut m), "error: division by zero");
        assert_eq!(call("calculator", &json!({}), &mut m), "error: missing string argument 'expression'");
        assert!(now().ends_with(" UTC") && now().len() == 23);
    }
}
