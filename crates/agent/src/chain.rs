//! A token of Ink, read from the public node of the chain, and checked against the
//! user's rules. Every number comes from the chain and carries the address it was read from; nothing here
//! guesses, and what could not be read is said to be unknown.
//!
//! The launch of a token made on Hookit is read in full: who launched it, who bought in the first seconds,
//! what the pool holds, whether anybody can take it out, and who holds the token.
use crate::{judge::{verdict, Rules}, tools};
pub use crate::judge::{find_address, is_address};
use owlore_core::Res;
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet};

/// What a report is read from. The node is enough; an explorer adds where the ether of a wallet came from.
pub trait Net {
    fn rpc(&self, method: &str, params: J) -> Res<J>;
    fn many(&self, list: Vec<(&'static str, J)>) -> Vec<Res<J>> { list.into_iter().map(|(m, p)| self.rpc(m, p)).collect() }
    /// Dollars for one ether, 0 when nobody knows.
    fn ether(&self) -> Res<f64>;
    /// Is there an explorer? Then `api` asks it, from the path after /api/v2.
    fn more(&self) -> bool { false }
    fn api(&self, _path: &str) -> Res<J> { Err("no explorer".into()) }
}

// events, by the hash of their signature
const LAUNCHED: &str = "0x26633ab9dab6121f715c8424a6748db67d0f0ef6454f2efac0cdf2571e4f3693"; // TokenLaunched(id, token, creator, pool, hook, hookId, markets, config)
const LAUNCHED_OLD: &str = "0x8f24f35f942374b51fbf3f59c02f60582a39d7754248887424b770d0113ce716"; // TokenLaunched(id, token, creator, pool, hook, …), the factories before the third
const LAUNCHED_CURVE: &str = "0x97594ef5a8d12cb83cb0eac6982834dbb6247609abd0efbb557b5545ccc03310"; // TokenLaunched(id, token, creator, quote, goal), the Classic ones
const GRADUATED: &str = "0xf9484756d6ba7813b42c469578b978794bd590882fff73780235943811c429a2"; // Graduated(id, pool, …): a Classic token left its curve
const POOL: &str = "0xdd466e674ea557f56295e2d0218a125ea4b4f0f6f3307b95f85e6110838d6438"; // Uniswap V4 Initialize(id, currency0, currency1, fee, spacing, hook, sqrtPrice, tick)
const LIQUIDITY: &str = "0xf208f4912782fd25c7f114ca3723a2d5dd6f3bcc3ac8db5af63baa85f711d5ec"; // ModifyLiquidity(id, sender, tickLower, tickUpper, delta, salt)
/// Most blocks asked for in one call, and calls sent in one request.
const SPAN: u64 = 50_000;
const BATCH: u64 = 50;
/// Blocks after the launch that count as its first seconds: one block a second.
const FIRST: u64 = 10;
/// A wallet that has sent this many transactions is an exchange, a bridge or a relayer: sharing it links nobody.
const SERVICE: f64 = 5000.0;
const TRANSFER: &str = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"; // Transfer(from, to, value)
/// Hookit on Ink: only its own factories and hooks count, anybody can copy an event. https://www.hookit.fun/docs/integrations
const FACTORIES: [&str; 5] = ["0x8098ed381d8145682618eb2de779db0d06d4050a", "0xa770fdc230ac498563279d00d0519ece7b04f109", "0xd05462d4824a7dc6c7a31f13d6babe84687461ce", "0xbab638339a6793f8f7183bd70f7ab02ce825c01a", "0x30889b9cfd9adcdd1af95eba34efce855ed55a97"];
const CURVE: &str = "0x34bd9dec982167036a12ddf6ed2e7d71d5113dd6";
const OLDER: [&str; 8] = ["0xbc12e28d34e9d7da1a11f10ba98090fcfe7bd00f", "0x4c19f35350bea820837f16a0fc6c595905582d9f", "0x670415f86826912e1dd167a41650da1a02aae7d6", "0x145c3f3560c23fda93ea79f2efeb7f33d8a9ff3e", "0x99c6f8921858660881186296c39a07d1b30dc039", "0x2851cb70a6784ae69b45e6b7065908a00176322f", "0xab6eae3092ae574bef0a16505fdf137072dcafdd", CURVE];
const HOOKS: [&str; 16] = ["0xcc3481b6dbae518fb710447f8b0c6e67302f3fff", "0x86e981ace694567eddf6ea362fc826f0752dffff", "0xe6486ee5c2004d070443b29b5cf4672133523fff", "0x3a1a3782808868ff2228b7a0248be416e19fbfff", "0x8c7bcd647cc0a0fc98bee8574d602be5bc9b7fff", "0x8a29b2c508007707bbff1814386aa968bbecbfff", "0x4b533c432516fc1be4b0baefe6bff0942ad87fff",
    "0x1eee7628d070280da1b676c04d358d68b36f3fff", "0xdbbad8a4c59c2866036852a2763b792b2bc8bfff", "0x4de033ab877c170c8a526f5a530f454990ff3fff", "0xbd7e7815c640a67cabd9a93a15d1f250aaeeaac8", "0x7c629422e9ac982ce72323d48ead94fcc092aac8", "0x33200d9521ed99afbda8575f05348a583c7aaac8", "0xaac738f140d529bc0662bddd812964d843362088", "0xa506ed2d09a164e5d12993b34f4eb1d01ad46ac8", "0x1d721a40b28bb4b01f6a327ba698ca247e902ac8"];
fn hookit(a: &str) -> bool { FACTORIES.contains(&a) || OLDER.contains(&a) || HOOKS.contains(&a) }
/// The first block with a launch of these factories in it, rounded down.
const SINCE: u64 = 64_031_000;
const SINCE_OLD: u64 = 56_517_000;
/// Hookit's own token, which most of its tokens trade against, and its pool against ether.
const HKT: &str = "0xcf010ba185fd6ee6027b141e2c32614d673f8258";
const HKT_POOL: &str = "0xdc2f8c6d0a436fd2fb35c1003caf4acb25da7b58bd1475c7039917a30cb3ad59";
/// The Uniswap V4 pools, all in one contract.
const POOLS: &str = "0x360e68faccca8ca495c1b759fd9eee466db9fb32";
/// Requests spent on the transfers of one token before giving up.
const PAGES: usize = 400;
/// Transfers added up before giving up: a token this busy needs an explorer.
const MOST: usize = 300_000;
const DEAD: &str = "00000000000000000000000000000000dead";
const SWAP: &str = "0x40e9cecb9f5f1f1c5b9c97dec2917b7ee92e57ba5563708daca94dd84ad7112f"; // Swap(id, sender, amount0, amount1, sqrtPrice, liquidity, tick, fee)
const ZERO: &str = "0x0000000000000000000000000000000000000000";

/// `ok`: within the rules, outside them, or (None) not something that could be read.
#[derive(Clone, Debug)]
pub struct Check { pub id: &'static str, pub ok: Option<bool>, pub title: String, pub text: String, pub who: Vec<String> }
#[derive(Clone, Debug)]
pub struct Report { pub address: String, pub name: String, pub symbol: String, pub facts: J, pub checks: Vec<Check>, /** arguments for the tools of the agent, tool by tool */ pub data: serde_json::Map<String, J> }
impl Check {
    /// "ok", "flag", "note" for what no rule is about, "unknown" for what could not be read.
    pub fn state(&self) -> &'static str { match self.ok { Some(true) => "ok", Some(false) => "flag", None if self.id == "deployer" => "note", None => "unknown" } }
}
impl Report {
    pub fn flags(&self) -> usize { self.checks.iter().filter(|c| c.ok == Some(false)).count() }
    /// One line, in words that never promise: a clean token can still go to zero.
    pub fn verdict(&self) -> String {
        verdict(self.flags(), self.checks.iter().filter(|c| c.state() == "unknown").count())
    }
    /// The report as plain lines: what the model reads, and what a lesson is written on.
    pub fn text(&self) -> String {
        let mut s = format!("Token {} ({}) on Ink, {}\n", self.name, self.symbol, self.address);
        for c in &self.checks { s.push_str(&format!("[{}] {}: {}\n", c.state(), c.title, c.text)) } s
    }
    pub fn to_json(&self) -> J { json!({"address": self.address, "name": self.name, "symbol": self.symbol, "facts": self.facts, "verdict": self.verdict(), "flags": self.flags(), "text": self.text(), "checks": self.checks.iter().map(|c| json!({"id": c.id, "state": c.state(), "title": c.title, "text": c.text, "who": c.who})).collect::<Vec<_>>()}) }
}

// ---------- small readers ----------
pub fn short(a: &str) -> String { if a.len() == 42 { format!("{}…{}", &a[..6], &a[38..]) } else { a.into() } }
fn low(v: &J) -> String { v.as_str().unwrap_or("").to_lowercase() }
fn f(v: &J) -> f64 { v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(0.0) }
fn hex(s: &str) -> f64 { s.trim_start_matches("0x").chars().fold(0.0, |a, c| a * 16.0 + c.to_digit(16).unwrap_or(0) as f64) }
fn block(v: &J) -> u64 { u64::from_str_radix(v.as_str().unwrap_or("0x0").trim_start_matches("0x"), 16).unwrap_or(0) }
fn topic(l: &J, i: usize) -> String { low(&l["topics"][i]) }
fn who(t: &str) -> String { if t.len() == 66 { format!("0x{}", &t[26..]) } else { String::new() } }
fn pad(a: &str) -> String { format!("0x{:0>64}", a.trim_start_matches("0x").to_lowercase()) }
fn word(l: &J, i: usize) -> f64 { let d = l["data"].as_str().unwrap_or("0x"); d.get(2 + i * 64..2 + (i + 1) * 64).map_or(0.0, hex) }
fn pct(x: f64) -> String { if x >= 10.0 { format!("{x:.1}%") } else if x >= 0.095 { format!("{x:.2}%") } else if x > 0.0 { "under 0.1%".into() } else { "0%".into() } }
pub fn usd(x: f64) -> String { if x >= 1e6 { format!("${:.2}M", x / 1e6) } else if x >= 1000.0 { format!("${:.1}K", x / 1e3) } else { format!("${x:.0}") } }
fn many(n: usize, s: &str) -> String { format!("{n} {s}{}", if n == 1 { "" } else { "s" }) }
/// "2026-12-25T00:00:00.000000Z" in seconds.
fn when(s: &str) -> Option<i64> {
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok(); let (y, m, d) = (n(0, 4)?, n(5, 7)?, n(8, 10)?); let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let (era, yoe) = (y2.div_euclid(400), y2.rem_euclid(400)); let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * m2 + 2) / 5 + d - 1; Some((era * 146097 + doe - 719468) * 86400 + n(11, 13)? * 3600 + n(14, 16)? * 60 + n(17, 19)?)
}
fn keccak(b: &[u8]) -> [u8; 32] { use sha3::Digest; sha3::Keccak256::digest(b).into() }
fn tohex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

/// Logs over any stretch, many calls to a request. A node may allow fewer blocks a call than SPAN: then ask for less.
fn logs(net: &dyn Net, addr: J, topics: J, from: u64, to: u64) -> Res<Vec<J>> {
    let (mut v, mut a, mut step) = (vec![], from, SPAN);
    while a <= to {
        let n = BATCH.min((to - a) / step + 1); let part = |i: u64| ("eth_getLogs", json!([{"address": addr, "topics": topics, "fromBlock": format!("0x{:x}", a + i * step), "toBlock": format!("0x{:x}", (a + (i + 1) * step - 1).min(to))}]));
        let all: Res<Vec<J>> = net.many((0..n).map(part).collect()).into_iter().collect();
        match all { Ok(l) => { for r in l { v.extend(r.as_array().cloned().unwrap_or_default()) } a += n * step } Err(e) if step > 1 && heavy(&e) => step = (step / 10).max(1), Err(e) => return Err(e) }
    } Ok(v)
}
fn heavy(e: &str) -> bool { ["allowed", "limit", "range", "too ", "spans", "exceed", "timeout"].iter().any(|w| e.contains(w)) }
/// The launches of Hookit between two blocks: all, those of a token, or those of a wallet.
fn launched(net: &dyn Net, token: Option<&str>, by: Option<&str>, from: u64, to: u64) -> Res<Vec<J>> {
    let t = |a: Option<&str>| a.map_or(J::Null, |a| json!(pad(a))); let mut v = logs(net, json!(FACTORIES), json!([[LAUNCHED], J::Null, t(token), t(by)]), from.max(SINCE), to)?;
    if token.is_none() || v.is_empty() { let mut old = logs(net, json!(OLDER), json!([[LAUNCHED_OLD, LAUNCHED_CURVE], J::Null, t(token), t(by)]), from.max(SINCE_OLD), to)?; old.append(&mut v); v = old } Ok(v)
}
/// A number of a log that can be below zero.
fn signed(l: &J, i: usize) -> f64 { l["data"].as_str().and_then(|d| d.get(2 + i * 64 + 32..2 + (i + 1) * 64)).and_then(|h| u128::from_str_radix(h, 16).ok()).map_or(0.0, |x| x as i128 as f64) }
/// Uniswap V4 keeps every pool in one contract: the price and the depth are read from its storage.
fn pool_state(net: &dyn Net, manager: &str, id: &str) -> Res<(f64, f64)> {
    let raw: Vec<u8> = (2..66).step_by(2).filter_map(|i| u8::from_str_radix(id.get(i..i + 2)?, 16).ok()).collect(); if raw.len() != 32 { return Err("bad pool id".into()) }
    let mut k = raw; k.extend([0u8; 31]); k.push(6); let slot = keccak(&k); let mut s3 = slot; let mut c = 3u16; for i in (0..32).rev() { let t = s3[i] as u16 + c; s3[i] = t as u8; c = t >> 8; if c == 0 { break } }
    let load = |s: &[u8]| net.rpc("eth_call", json!([{"to": manager, "data": format!("0x1e2eaeaf{}", tohex(s))}, "latest"])).map(|r| r.as_str().unwrap_or("0x").to_string());
    let (a, l) = (load(&slot)?, load(&s3)?); Ok((a.get(26..66).map_or(0.0, hex) / 2f64.powi(96), l.get(34..66).map_or(0.0, hex)))
}

/// What stands at an address, from its code alone: contracts of the chain that are known, a pool that says so, a wallet.
fn kinds(net: &dyn Net, list: &[String]) -> BTreeMap<String, &'static str> {
    let mut out: BTreeMap<String, &'static str> = BTreeMap::new(); let known = |a: &str| if a == ZERO || a.ends_with(DEAD) { Some("burn") } else if a == POOLS || hookit(a) { Some("pool") } else { None };
    let ask: Vec<&String> = list.iter().filter(|a| match known(a) { Some(k) => { out.insert(a.to_string(), k); false } None => true }).collect(); let mut deep = vec![];
    for (a, c) in ask.iter().zip(net.many(ask.iter().map(|a| ("eth_getCode", json!([a, "latest"]))).collect())) { let c = c.ok().and_then(|c| c.as_str().map(String::from)).unwrap_or_default(); if c.len() > 2 && !c.starts_with("0xef0100") { deep.push(a.to_string()); out.insert(a.to_string(), "contract"); } else { out.insert(a.to_string(), "wallet"); } }
    // a pair of Uniswap V2 or V3 answers token0()
    for (a, r) in deep.iter().zip(net.many(deep.iter().map(|a| ("eth_call", json!([{"to": a, "data": "0x0dfe1681"}, "latest"]))).collect())) { if r.ok().and_then(|r| r.as_str().map(|s| s.len() == 66 && s != format!("0x{}", "0".repeat(64)))).unwrap_or(false) { out.insert(a.clone(), "pool"); } } out
}
fn amount(l: &J) -> i128 { l["data"].as_str().and_then(|d| d.get(34..66)).and_then(|h| u128::from_str_radix(h, 16).ok()).map_or(0, |x| x.min(i128::MAX as u128 / 4) as i128) }
/// Who came out of the first seconds with tokens from the pool, transaction by transaction: routers pass them on, and drop out.
fn first_buys(net: &dyn Net, token: &str, start: u64, to: u64) -> Res<BTreeMap<String, f64>> {
    let mut txs: BTreeMap<String, BTreeMap<String, i128>> = BTreeMap::new(); for l in logs(net, json!(token), json!([TRANSFER]), start, to)? { let t = txs.entry(low(&l["transactionHash"])).or_default(); let x = amount(&l); *t.entry(who(&topic(&l, 1))).or_default() -= x; *t.entry(who(&topic(&l, 2))).or_default() += x }
    let mut out: BTreeMap<String, f64> = BTreeMap::new(); for t in txs.values() { if [POOLS, CURVE].iter().any(|p| t.get(*p).map_or(false, |x| *x != 0)) { for (a, x) in t { if *x > 0 && a != ZERO && a != POOLS && !a.ends_with(DEAD) && !hookit(a) { *out.entry(a.clone()).or_default() += *x as f64 } } } } Ok(out)
}
/// What a pool holds at a price, position by position: (token 0, token 1, the part of it that Hookit's own contracts put there).
fn reserves(list: &[J], sqrt: f64) -> (f64, f64, f64) {
    let mut at: BTreeMap<(String, i64, i64, String), f64> = BTreeMap::new(); for l in list { let salt = l["data"].as_str().and_then(|d| d.get(194..258)).unwrap_or("").to_string(); *at.entry((who(&topic(l, 2)), signed(l, 0) as i64, signed(l, 1) as i64, salt)).or_default() += signed(l, 2) }
    let (mut r0, mut r1, mut own) = (0.0, 0.0, 0.0); let root = |t: i64| 1.0001f64.powf(t as f64 / 2.0); if sqrt <= 0.0 { return (0.0, 0.0, 0.0) }
    for ((by, lo, hi, _), l) in &at { if *l <= 0.0 { continue } let (a, b) = (root(*lo), root(*hi)); let p = sqrt.clamp(a, b); let (x, y) = (l * (1.0 / p - 1.0 / b), l * (p - a)); r0 += x; r1 += y; if hookit(by) { own += x * sqrt * sqrt + y } }
    let all = r0 * sqrt * sqrt + r1; (r0, r1, if all > 0.0 { own / all } else { 0.0 })
}
/// Every transfer of a token, added up: what each address holds, and who gave to whom.
struct Moves { held: BTreeMap<String, i128>, given: BTreeMap<(String, String), i128>, n: usize }
fn moves(net: &dyn Net, token: &str, from: u64, to: u64, on: &mut dyn FnMut(&str)) -> Res<Option<Moves>> {
    let (mut m, mut a, mut step, mut pages, mut quiet) = (Moves { held: BTreeMap::new(), given: BTreeMap::new(), n: 0 }, from, SPAN, 0, false);
    while a <= to {
        // a quiet token is read many stretches at a time, a busy one stretch by stretch
        let n = if quiet { 16.min((to - a) / step + 1) } else { 1 }; pages += n as usize; if pages > PAGES || m.n > MOST { return Ok(None) } let part = |i: u64| ("eth_getLogs", json!([{"address": token, "topics": [TRANSFER], "fromBlock": format!("0x{:x}", a + i * step), "toBlock": format!("0x{:x}", (a + (i + 1) * step - 1).min(to))}]));
        let all: Res<Vec<J>> = net.many((0..n).map(part).collect()).into_iter().collect(); let v: Vec<J> = match all { Ok(l) => l.into_iter().flat_map(|r| r.as_array().cloned().unwrap_or_default()).collect(), Err(_) if quiet => { quiet = false; continue } Err(e) if heavy(&e) => { if step < 2 { return Ok(None) } step /= 2; continue } Err(e) => return Err(e) };
        for l in &v { let (f, t) = (who(&topic(l, 1)), who(&topic(l, 2))); let x = amount(l); if f.is_empty() || t.is_empty() { continue } *m.held.entry(f.clone()).or_default() -= x; *m.held.entry(t.clone()).or_default() += x; if f != ZERO { *m.given.entry((f, t)).or_default() += x } }
        m.n += v.len(); a += n * step; quiet = v.len() < 1000; if quiet { step = (step * 2).min(SPAN) } if a <= to && m.n > 0 { on(&format!("its transfers, {} so far", m.n)) }
    }
    Ok(Some(m))
}
/// The words a contract gives for its name: control characters are dropped, a name must not write on the terminal.
fn words(r: &Res<J>) -> String {
    let s = r.as_ref().ok().and_then(|r| r.as_str()).unwrap_or("0x"); let b: Vec<u8> = (2..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect();
    let t = if b.len() >= 96 { let n = b[56..64].iter().fold(0usize, |a, x| (a << 8) | *x as usize); &b[64..(64 + n.min(200)).min(b.len())] } else { &b[..] }; let t: String = String::from_utf8_lossy(t).chars().filter(|c| !c.is_control() && *c != '\u{fffd}').take(48).collect(); if t.trim().is_empty() { "?".into() } else { t.trim().into() }
}
/// Wallets that belong together, and why.
#[derive(Default)]
struct Links { up: BTreeMap<String, String>, why: Vec<(String, &'static str)> }
impl Links {
    fn root(&self, a: &str) -> String { let mut a = a.to_string(); while let Some(b) = self.up.get(&a) { if *b == a { break } a = b.clone() } a }
    fn join(&mut self, a: &str, b: &str, why: &'static str) { let (x, y) = (self.root(a), self.root(b)); self.up.entry(a.into()).or_insert_with(|| a.into()); self.up.entry(b.into()).or_insert_with(|| b.into()); if x != y { self.up.insert(y, x); } self.why.push((a.into(), why)) }
    fn group(&self, a: &str) -> Vec<String> { if !self.up.contains_key(a) { return vec![] } let r = self.root(a); self.up.keys().filter(|k| self.root(k) == r).cloned().collect() }
    fn reasons(&self, a: &str) -> String { let r = self.root(a); let mut v: Vec<&str> = vec![]; for (x, w) in &self.why { if self.root(x) == r && !v.contains(w) { v.push(w) } } v.join(", ") }
}

/// The price and the depth of a pool after its last trade up to a block, found by looking back further and further.
fn last_trade(net: &dyn Net, pool: &str, from: u64, to: u64) -> Res<Option<(f64, f64)>> {
    let (mut b, mut step) = (to, 2_000u64); while b >= from { let a = b.saturating_sub(step - 1).max(from); match logs(net, json!(POOLS), json!([SWAP, pool]), a, b) { Ok(v) => { if let Some(l) = v.last() { return Ok(Some((word(l, 2) / 2f64.powi(96), word(l, 3)))) } if a <= from { break } b = a - 1; step = (step * 8).min(SPAN) } Err(e) if e.contains("limit") && step > 1 => step = (step / 8).max(1), Err(e) => return Err(e) } } Ok(None)
}
/// How the price of a token moved since a report, in the money of its pool: 1 is unchanged, 0.05 lost 95%.
pub fn since(net: &dyn Net, facts: &J) -> Res<Option<f64>> {
    let (Some(pool), Some(then), first) = (facts["pool"].as_str().filter(|p| !p.is_empty()), facts["sqrt"].as_f64().filter(|s| *s > 0.0), facts["token_first"].as_bool() == Some(true)) else { return Ok(None) };
    let s = pool_state(net, POOLS, pool)?.0; Ok((s > 0.0).then(|| if first { (s / then).powi(2) } else { (then / s).powi(2) }))
}
/// Every token launched on Hookit with a pool between two blocks: its address, the block, the pool.
pub fn launches(net: &dyn Net, from: u64, to: u64) -> Res<Vec<(String, u64, String)>> { Ok(launched(net, None, None, from, to)?.iter().filter(|l| topic(l, 0) != LAUNCHED_CURVE).map(|l| (who(&topic(l, 2)), block(&l["blockNumber"]), l["data"].as_str().and_then(|d| d.get(..66)).unwrap_or("").to_string())).collect()) }
/// How often each of these was traded in the blocks after its launch.
pub fn trades(net: &dyn Net, list: &[(String, u64, String)], blocks: u64) -> Vec<usize> { let mut v = vec![]; for c in list.chunks(BATCH as usize) { v.extend(net.many(c.iter().map(|(_, b, p)| ("eth_getLogs", json!([{"address": POOLS, "topics": [SWAP, p], "fromBlock": format!("0x{b:x}"), "toBlock": format!("0x{:x}", b + blocks)}]))).collect()).into_iter().map(|r| r.ok().and_then(|r| r.as_array().map(|v| v.len())).unwrap_or(0))) } v }
/// How much of a token of 18 decimals a wallet holds.
pub fn held(net: &dyn Net, token: &str, wallet: &str) -> Res<f64> {
    if !is_address(wallet) { return Err("This is not a wallet address: it starts with 0x and has 42 characters".into()) }
    let r = net.rpc("eth_call", json!([{"to": token, "data": format!("0x70a08231{:0>64}", wallet[2..].to_lowercase())}, "latest"]))?; let s = r.as_str().unwrap_or(""); if s.len() < 66 { return Err("The chain did not say what this wallet holds".into()) } Ok(hex(&s[2..66]) / 1e18)
}
/// The last block of the chain.
pub fn now(net: &dyn Net) -> Res<u64> { Ok(block(&net.rpc("eth_blockNumber", json!([]))?)) }

/// Read a token and check it. `on` hears what is being read.
pub fn check(net: &dyn Net, token: &str, rules: &Rules, on: &mut dyn FnMut(&str)) -> Res<Report> { check_at(net, token, rules, None, on) }
/// The same, as the chain stood after a block: everything comes from what was written down up to there, so
/// anybody who reads the same block gets the same report.
pub fn check_at(net: &dyn Net, token: &str, rules: &Rules, at: Option<u64>, on: &mut dyn FnMut(&str)) -> Res<Report> {
    let token = find_address(token).ok_or("Paste the token's contract: 0x and 40 characters")?; let mut checks: Vec<Check> = vec![]; let mut add = |id: &'static str, ok: Option<bool>, title: &str, text: String, who: Vec<String>| checks.push(Check { id, ok, title: title.into(), text, who });
    on("the token"); let top = now(net)?; let head = at.unwrap_or(top).min(top); let ask = |to: &str, d: &str| ("eth_call", json!([{"to": to, "data": d}, "latest"]));
    let m = net.many(vec![("eth_getCode", json!([token, "latest"])), ask(&token, "0x06fdde03"), ask(&token, "0x95d89b41"), ask(&token, "0x313ce567"), ask(&token, "0x18160ddd")]); let num = |r: &Res<J>| r.as_ref().ok().and_then(|r| r.as_str()).filter(|s| s.len() > 2).map(hex);
    if m[0].as_ref().map_err(|e| e.clone())?.as_str().unwrap_or("0x").len() <= 2 { return Err("There is no token at this address on Ink".into()) }
    let (Some(places), Some(total)) = (num(&m[3]), num(&m[4])) else { return Err("This address is not a token (ERC-20) on Ink".into()) }; let dec = 10f64.powf(places); let mut supply = total / dec; if supply <= 0.0 || places > 36.0 { return Err("This token has no supply".into()) }
    let (name, symbol) = (words(&m[1]), words(&m[2]));

    // the launch: Hookit tells who launched what, in its own events
    on("how it was launched"); let launch: Option<J> = launched(net, Some(&token), None, 0, head)?.into_iter().next(); let known = launch.is_some(); let curve = launch.as_ref().map_or(false, |l| topic(l, 0) == LAUNCHED_CURVE);
    let mut start = launch.as_ref().map_or(0, |l| block(&l["blockNumber"])); let mut deployer = launch.as_ref().map(|l| who(&topic(l, 3))).unwrap_or_default(); let early: BTreeMap<String, f64> = if known { first_buys(net, &token, start, (start + FIRST).min(head))?.into_iter().map(|(a, x)| (a, x / dec)).collect() } else { BTreeMap::new() };
    if !known && net.more() { let i = net.api(&format!("/addresses/{token}"))?; let t = i["creation_transaction_hash"].as_str().or(i["creation_tx_hash"].as_str()).unwrap_or("").to_string(); if !t.is_empty() { let r = net.rpc("eth_getTransactionReceipt", json!([t]))?; deployer = low(&r["from"]); start = block(&r["blockNumber"]) } }
    let born = if start > 0 { net.rpc("eth_getBlockByNumber", json!([format!("0x{start:x}"), false])).ok().map(|b| block(&b["timestamp"]) as i64) } else { None };

    // who holds it: every transfer since the launch, added up
    on("its transfers"); let mv = moves(net, &token, start, head, on)?; let mut held: BTreeMap<String, f64> = BTreeMap::new(); let mut count = 0usize;
    if let Some(m) = &mv { for (a, x) in &m.held { if *x > 0 && a != ZERO { count += 1; held.insert(a.clone(), *x as f64 / dec); } } } else if net.more() { let h = net.api(&format!("/tokens/{token}/holders"))?; for h in h["items"].as_array().into_iter().flatten() { held.insert(low(&h["address"]["hash"]), f(&h["value"]) / dec); } count = f(&net.api(&format!("/tokens/{token}"))?["holders_count"]) as usize }
    if let Some(z) = mv.as_ref().and_then(|m| m.held.get(ZERO)).filter(|z| **z < 0) { supply = -*z as f64 / dec } let share = |x: f64| 100.0 * x / supply; // what was made, less what was unmade, up to that block
    let read = !held.is_empty(); on("who holds it"); let mut big: Vec<(String, f64)> = held.iter().map(|(a, x)| (a.clone(), *x)).collect(); big.sort_by(|a, b| b.1.total_cmp(&a.1)); big.truncate(50); let kd = kinds(net, &big.iter().map(|h| h.0.clone()).collect::<Vec<_>>());
    let holders: Vec<(String, f64, &'static str)> = big.iter().map(|h| (h.0.clone(), h.1, kd[&h.0])).collect(); let burned: f64 = held.iter().filter(|h| h.0.ends_with(DEAD)).map(|h| h.1).sum();
    let owners: Vec<&(String, f64, &'static str)> = holders.iter().filter(|h| matches!(h.2, "wallet" | "contract")).collect();

    // wallets that belong together
    on("which wallets belong together"); let mut links = Links::default();
    let mut look: Vec<String> = vec![]; for w in std::iter::once(&deployer).chain(early.iter().filter(|e| share(*e.1) >= 0.05).map(|e| e.0)).chain(owners.iter().filter(|o| share(o.1) >= 0.5 && o.2 == "wallet").take(20).map(|o| &o.0)) { if !look.contains(w) && !w.is_empty() { look.push(w.clone()) } } look.truncate(32);
    if let Some(m) = &mv {
        // the token itself, handed from one to the other: a giver with many receivers is a service, not a friend
        let least = supply * dec * 0.0005; let mut from: BTreeMap<&String, Vec<&String>> = BTreeMap::new(); let mut wide: BTreeMap<&String, usize> = BTreeMap::new(); for ((a, b), x) in &m.given { *wide.entry(a).or_default() += 1; if look.contains(b) && a != b && *x as f64 >= least { from.entry(a).or_default().push(b) } }
        let givers: Vec<String> = from.iter().filter(|(a, v)| wide[*a] <= 100 && (look.contains(a) || v.len() > 1)).map(|x| x.0.to_string()).take(40).collect(); let gk = kinds(net, &givers); for g in &givers { if gk[g] == "wallet" { for b in &from[g] { links.join(g, b, "the token was sent from one to the other") } } }
    }
    let mut unread = 0; if net.more() {
        // and the first ether they ever received, which only an explorer can find
        on("where the money of the holders came from"); let mut first: BTreeMap<String, (String, i64)> = BTreeMap::new();
        for w in &look { match net.api(&format!("/addresses/{w}/transactions?sort=block_number&order=asc")) { Ok(r) => if let Some(x) = r["items"].as_array().and_then(|v| v.iter().find(|x| low(&x["to"]["hash"]) == *w && low(&x["from"]["hash"]) != *w && f(&x["value"]) > 0.0)) { if let Some(ts) = x["timestamp"].as_str().and_then(when) { first.insert(w.clone(), (low(&x["from"]["hash"]), ts)); } }, Err(e) => { if unread == 0 && *w == look[0] { return Err(e) } unread += 1 } } }
        let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new(); for (w, (s, _)) in &first { by.entry(s.clone()).or_default().push(w.clone()) }
        for (s, ws) in by { if ws.len() < 2 && !look.contains(&s) { continue } let n = net.api(&format!("/addresses/{s}/counters")).map(|c| f(&c["transactions_count"])).unwrap_or(f64::MAX); if n < SERVICE { for w in ws { links.join(&s, &w, "their first money came from the same wallet") } } }
        if let Some((_, t0)) = first.get(&deployer).cloned() { for (w, (_, t)) in &first { if *w != deployer && (t - t0).abs() <= 3 { links.join(&deployer, w, "first funded in the same seconds") } } }
    }
    let team: BTreeSet<String> = links.group(&deployer).into_iter().filter(|w| *w != deployer).collect(); let hold = |w: &str| held.get(w).cloned().unwrap_or(0.0); let (now_dep, now_team) = (hold(&deployer), team.iter().map(|w| hold(w)).sum::<f64>());

    // the liquidity
    on("the liquidity"); let (mut liq, mut mcap, mut price, mut locked, mut pool, mut pools) = (None, None, None, None, String::new(), 0); let mut sqrt = (0.0, false);
    // the other side of the pool: what one of it is worth, and its decimals
    let quote = |p: &str| -> Res<(f64, f64, String)> { if p == ZERO { return Ok((net.ether()?, 1e18, "ETH".into())) } if p == HKT { let s = pool_state(net, POOLS, HKT_POOL)?.0; return Ok((if s > 0.0 { net.ether()? / (s * s) } else { 0.0 }, 1e18, "HKT".into())) } let r = net.many(vec![ask(p, "0x95d89b41"), ask(p, "0x313ce567")]); let d = 10f64.powf(num(&r[1]).unwrap_or(18.0)); let sym = words(&r[0]); Ok((match sym.to_uppercase().as_str() { "WETH" => net.ether()?, u if u.starts_with("USD") => 1.0, _ => 0.0 }, d, sym)) }; let mut other: Option<(f64, String)> = None;
    // the transaction that opened the pool: the launch, or for a Classic token the one that filled its curve
    let opened = match &launch { Some(l) if curve => logs(net, json!(CURVE), json!([GRADUATED, topic(l, 1)]), start, head)?.into_iter().next().map(|g| (topic(&g, 2), g)), Some(l) => Some((l["data"].as_str().and_then(|d| d.get(..66)).unwrap_or("").to_string(), l.clone())), None => None };
    if let Some((id, l)) = opened {
        let r = net.rpc("eth_getTransactionReceipt", json!([l["transactionHash"]]))?; let ls: Vec<J> = r["logs"].as_array().cloned().unwrap_or_default().into_iter().filter(|l| topic(l, 0) == POOL && low(&l["address"]) == POOLS).collect(); pools = ls.len();
        if let Some(p) = ls.iter().find(|l| topic(l, 1) == id) {
            pool = id; let first_is_token = who(&topic(p, 2)) == token; let (rate, qd, sym) = quote(&who(&topic(p, if first_is_token { 3 } else { 2 })))?;
            let s = if at.is_none() { pool_state(net, POOLS, &pool)?.0 } else { last_trade(net, &pool, start, head)?.map_or(word(p, 3) / 2f64.powi(96), |x| x.0) }; sqrt = (s, first_is_token);
            let (r0, r1, own) = reserves(&logs(net, json!(POOLS), json!([LIQUIDITY, pool]), block(&l["blockNumber"]), head)?, s);
            // counted as twice the money side: a new pool holds only the token itself, which is no money to sell into
            if s > 0.0 && r0 + r1 > 0.0 { let q = if first_is_token { r1 } else { r0 }; let p1 = if first_is_token { s * s } else { 1.0 / (s * s) } * dec / qd; locked = Some(100.0 * own); let cap = p1 * (supply - burned); other = Some((200.0 * q / qd / cap, sym)); if rate > 0.0 { liq = Some(2.0 * q / qd * rate); price = Some(p1 * rate); mcap = Some(cap * rate) } }
        }
    }

    // what the same wallet launched before
    let mut past: Vec<(String, u64)> = vec![];
    if known { on("what the deployer launched before"); for l in launched(net, None, Some(&deployer), 0, head)? { let a = who(&topic(&l, 2)); if a != token { past.push((a, block(&l["blockNumber"]))) } } }

    // ---------- the checks ----------
    let mut vals = serde_json::Map::new(); macro_rules! val { ($k:expr, $v:expr) => { { vals.insert($k.to_string(), json!($v)); } } }
    let label = |k: &str| match k { "pool" => "pool", "burn" => "burn", "locked" => "exchange", _ => "" }; let far = "it moved too many times to be added up from the public node";
    let hargs = json!({"supply": supply, "top": 10, "holders": holders.iter().map(|h| { let mut o = json!({"address": h.0, "balance": h.1}); if !label(h.2).is_empty() { o["label"] = json!(label(h.2)) } if links.group(&h.0).len() > 1 { o["funded_by"] = json!(links.root(&h.0)) } o }).collect::<Vec<_>>(), "rules": {"max_wallet": rules.max_wallet, "max_cluster": rules.max_linked, "max_top": rules.max_top}});
    if read {
        let hm = tools::holder_map(&hargs)?; let most = f(&hm["largest"]["pct"]); let bw = low(&hm["largest"]["address"]); val!("wallet", most);
        add("wallet", Some(most <= rules.max_wallet), "Largest wallet", if bw.is_empty() { "no wallet holds it".into() } else { format!("{} holds {}{}", short(&bw), pct(most), if bw == deployer { ", and it is the deployer" } else if team.contains(&bw) { ", and it is linked to the deployer" } else if kd.get(&bw) == Some(&"contract") { ", and it is a contract" } else { "" }) }, vec![bw]);
        let top = f(&hm["top_pct"]); val!("top", top); add("top", Some(top <= rules.max_top), "Top 10 wallets", format!("{} together, out of {}", pct(top), many(count, "holder")), vec![]);
        let groups: Vec<J> = hm["clusters"].as_array().cloned().unwrap_or_default(); let lp = groups.first().map_or(0.0, |c| f(&c["pct"])); let seen = unread <= look.len() / 3; if seen { val!("linked", lp) }
        add("linked", if seen { Some(lp <= rules.max_linked) } else { None }, "Linked wallets", if lp > 0.0 { let c = &groups[0]; let a = c["funded_by"].as_str().unwrap_or(""); format!("{} hold {}: {}", many(f(&c["wallets"]) as usize, "wallet"), pct(lp), links.reasons(a)) } else { format!("none seen among the {} looked at{}", many(look.len(), "wallet"), if net.more() { "" } else { ", from the launch and the transfers alone" }) }, groups.first().and_then(|c| c["addresses"].as_array()).into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect());
    } else { for (id, t) in [("wallet", "Largest wallet"), ("top", "Top 10 wallets"), ("linked", "Linked wallets")] { add(id, None, t, far.into(), vec![]) } }
    if known {
        let dep_buy = early.get(&deployer).cloned().unwrap_or(0.0); let team_buy: f64 = team.iter().filter_map(|w| early.get(w)).sum(); let all = share(dep_buy + team_buy); let ok = if all > rules.max_launch { Some(false) } else { read.then_some(true) }; if ok.is_some() { val!("launch", all) } let mut s = vec![if dep_buy > 0.0 { format!("the deployer bought {}", pct(share(dep_buy))) } else { "the deployer did not buy".into() }];
        if team_buy > 0.0 { let n = team.iter().filter(|w| early.contains_key(*w)).count(); let gone = team.iter().filter(|w| early.contains_key(*w)).map(|w| (early[w] - hold(w)).max(0.0)).sum::<f64>(); s.push(format!("{} linked to it bought {} in the first seconds{}", many(n, "wallet"), pct(share(team_buy)), if !read { String::new() } else if gone > 0.99 * team_buy { format!(", and {} none of it left", if n == 1 { "has" } else { "have" }) } else if gone > 0.05 * team_buy { format!(", and {} of that is gone", pct(100.0 * gone / team_buy)) } else { String::new() })) }
        if !team.is_empty() && links.why.iter().any(|w| w.1.starts_with("first funded")) { s.push("some of them got their first money in the same seconds as the deployer".into()) }
        if !read { s.push("the wallets linked to it could not be looked for".into()) }
        add("launch", ok, "The launch", s.join("; "), std::iter::once(deployer.clone()).chain(team.iter().cloned()).collect());
    } else { add("launch", None, "The launch", "this token was not launched on Hookit, so the first buys were not read".into(), vec![deployer.clone()]) }
    if !deployer.is_empty() && read { add("deployer", None, "The deployer now", format!("{} holds {}{}", short(&deployer), pct(share(now_dep)), if team.is_empty() { String::new() } else { format!(", the wallets linked to it {}", pct(share(now_team))) }), vec![deployer.clone()]) }
    let mut largs = J::Null;
    match (liq, mcap) {
        (Some(l), Some(m)) => { largs = json!({"market_cap_usd": m, "pools": [{"dex": "Uniswap V4", "liquidity_usd": l, "locked_pct": locked.unwrap_or(0.0)}], "rules": {"min_ratio": rules.min_ratio, "min_locked": rules.min_locked}}); let r = other.as_ref().map_or(100.0 * l / m, |o| o.0); val!("liquidity", r); /* not through the dollar, which moves */ add("liquidity", Some(r >= rules.min_ratio), "Liquidity", format!("{}, {} of a {} market cap{}", usd(l), pct(r), usd(m), if pools > 1 { format!(", in the first of its {pools} pools") } else { String::new() }), vec![]) }
        // the other side of the pool has no price in dollars here: the share is the same in any money
        _ if other.is_some() => { let (r, sym) = other.clone().unwrap(); val!("liquidity", r); add("liquidity", Some(r >= rules.min_ratio), "Liquidity", format!("{} of its market cap, in a pool with {sym}", pct(r)), vec![]) }
        _ => add("liquidity", None, "Liquidity", if curve { "still on its launch curve" } else { "this pool was not read" }.into(), vec![]),
    }
    if let Some(l) = locked { val!("locked", l) } if known { val!("launches", past.len()) }
    match locked { Some(l) => add("locked", Some(l >= rules.min_locked), "Liquidity lock", if l > 99.9 { "all of it was put there by Hookit's own contracts, not by a wallet".into() } else { format!("Hookit's contracts put {} of it there, others can take out the rest", pct(l)) }, vec![]), None => add("locked", None, "Liquidity lock", if curve { "it has no pool yet".into() } else { "not read".into() }, vec![]) }
    if known { add("launches", Some(past.len() as f64 <= rules.max_launches), "Earlier tokens", if past.is_empty() { "the first token this wallet launched on Hookit".into() } else { format!("this wallet launched {} on Hookit", many(past.len(), "other token")) }, past.iter().rev().take(10).map(|p| p.0.clone()).collect()) } else { add("launches", None, "Earlier tokens", "not read for a token launched elsewhere".into(), vec![]) }
    // a hook runs inside every trade: one that is not Hookit's own can do anything there
    let hook = launch.as_ref().filter(|_| !curve).and_then(|l| l["data"].as_str()).and_then(|d| d.get(90..130)).map(|a| format!("0x{}", a.to_lowercase())); let foreign = hook.as_ref().map_or(false, |h| !HOOKS.contains(&h.as_str()));
    let open = if known { Some(!foreign) } else if net.more() { net.api(&format!("/addresses/{token}")).ok().map(|i| i["is_verified"].as_bool() == Some(true)) } else { None };
    add("contract", open, "Contract", match open { Some(true) if known => "made by Hookit's factory. Its hook takes 1% of each trade, and up to 10% if the creator chose so: look it up before you buy".into(), Some(true) => "its source is verified".into(), Some(false) if known => "a hook that is not one of Hookit's runs inside each of its trades".into(), Some(false) => "the source is not verified: nobody can read what it does".into(), None => "not made by Hookit, and its source was not looked up".into() }, hook.filter(|_| foreign).into_iter().collect());

    let mut data = serde_json::Map::new(); data.insert("holder_map".into(), hargs); if !largs.is_null() { data.insert("liquidity_check".into(), largs); } data.insert("deployer_trace".into(), json!({"deployer": deployer, "launches": past.iter().map(|p| json!({"token": p.0})).collect::<Vec<_>>(), "rules": {"max_launches": rules.max_launches}}));
    let facts = json!({"values": vals, "supply": supply, "burned_pct": share(burned), "holders": if read { json!(count) } else { J::Null }, "transfers": mv.as_ref().map(|m| m.n), "price_usd": price, "market_cap_usd": mcap, "liquidity_usd": liq, "locked_pct": locked, "pool": pool, "sqrt": sqrt.0, "token_first": sqrt.1, "pair": other.as_ref().map(|o| o.1.clone()), "deployer": deployer, "launched_at": born, "block": head, "on_hookit": known, "linked": team, "first_buys": early.iter().map(|(w, b)| json!({"wallet": w, "pct": share(*b)})).collect::<Vec<_>>(), "past": past.len(),
        "map": holders.iter().take(40).map(|h| json!({"address": h.0, "pct": share(h.1), "kind": if h.0 == deployer { "deployer" } else if team.contains(&h.0) { "linked" } else { h.2 }})).collect::<Vec<_>>()});
    Ok(Report { address: token, name, symbol, facts, checks, data })
}

/// The public node of the chain, politely: it waits when asked to. An explorer is only used when the user gives one:
/// Blockscout's API with their own free key (OWLORE_EXPLORER_KEY, or `key`), or an instance of their own (OWLORE_EXPLORER).
#[cfg(feature = "net")]
pub struct Http { pub node: String, explorer: Option<(String, String)>, http: ureq::Agent, /** OWLORE_RECORD=file keeps every answer, one per line, so that a wrong report can be looked into */ record: Option<std::path::PathBuf> }
#[cfg(feature = "net")]
impl Http {
    pub fn new(key: &str) -> Http {
        let v = |k: &str| std::env::var(k).ok().filter(|s| !s.trim().is_empty()); let key = v("OWLORE_EXPLORER_KEY").unwrap_or_else(|| key.trim().into());
        Http { node: v("OWLORE_RPC").unwrap_or_else(|| "https://ink-rpc.publicnode.com".into()), explorer: v("OWLORE_EXPLORER").map(|e| (format!("{e}/api/v2"), key.clone())).or_else(|| (!key.is_empty()).then(|| ("https://api.blockscout.com/57073/api/v2".into(), key.clone()))),
            http: ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(30)).user_agent(concat!("Owlore/", env!("CARGO_PKG_VERSION"))).build(), record: v("OWLORE_RECORD").map(Into::into) }
    }
    fn keep(&self, q: String, a: &J) { use std::io::Write; if let Some(p) = &self.record { let s = a.to_string(); let a = if s.len() > 300_000 { json!({"entries": a.as_array().map(|v| v.len()), "bytes": s.len()}) } else { a.clone() }; if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) { writeln!(f, "{}", json!({"q": q, "a": a})).ok(); } } }
    fn wait(n: u32) { std::thread::sleep(std::time::Duration::from_millis((700u64 << n).min(20_000))) }
    /// One request to the node, tried again when it is busy. No address of the caller, no key, nothing about the user.
    fn node(&self, body: &J) -> Res<J> {
        let b = body.to_string();
        for n in 0..9 {
            match self.http.post(&self.node).set("Content-Type", "application/json").send_string(&b) {
                Ok(r) | Err(ureq::Error::Status(400 | 403 | 413, r)) => { use std::io::Read; let mut s = String::new(); if r.into_reader().take(80_000_000).read_to_string(&mut s).is_err() && n < 8 { Self::wait(n); continue } return serde_json::from_str(&s).map_err(|_| "The node sent something that is not JSON".into()) }
                Err(ureq::Error::Status(c, _)) if n == 8 || (c < 500 && c != 429) => return Err(if c == 429 { "The public node of Ink is busy. Try again in a minute".into() } else { format!("The node of Ink answered {c}") }), Err(_) if n >= 4 => return Err("The node of Ink could not be reached. Check your connection".into()), Err(_) => Self::wait(n),
            }
        }
        Err("The node of Ink does not answer".into())
    }
}
#[cfg(feature = "net")]
fn answer(v: &J, m: &str) -> Res<J> { if v["error"].is_null() { Ok(v["result"].clone()) } else { Err(format!("{m}: {}", v["error"]["message"].as_str().unwrap_or("refused"))) } }
#[cfg(feature = "net")]
impl Net for Http {
    fn more(&self) -> bool { self.explorer.is_some() }
    fn api(&self, path: &str) -> Res<J> {
        let Some((base, key)) = &self.explorer else { return Err("no explorer".into()) }; let url = if key.is_empty() { format!("{base}{path}") } else { format!("{base}{path}{}apikey={key}", if path.contains('?') { "&" } else { "?" }) };
        for n in 0..5 {
            // the address holds the key: it is never part of a message
            match self.http.get(&url).call() {
                Ok(r) => { let j: J = r.into_string().ok().and_then(|s| serde_json::from_str(&s).ok()).ok_or("The explorer sent something that is not JSON")?; self.keep(format!("api {path}"), &j); return Ok(j) }
                Err(ureq::Error::Status(401 | 403, _)) => return Err("The explorer refused the key. Check it, or take it out to go without".into()), Err(ureq::Error::Status(c, _)) if n == 4 || (c < 500 && c != 429) => return Err(format!("The explorer answered {c}")), Err(_) if n == 4 => return Err("The explorer could not be reached".into()), Err(_) => Self::wait(n),
            }
        }
        Err("The explorer does not answer".into())
    }
    fn rpc(&self, method: &str, params: J) -> Res<J> { let v = self.node(&json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": &params}))?; let r = answer(&v, method); self.keep(format!("rpc {method} {params}"), r.as_ref().unwrap_or(&v["error"])); r }
    fn many(&self, list: Vec<(&'static str, J)>) -> Vec<Res<J>> {
        if list.is_empty() { return vec![] } let body = J::Array(list.iter().enumerate().map(|(i, (m, p))| json!({"jsonrpc": "2.0", "id": i, "method": m, "params": p})).collect());
        match self.node(&body) { Err(e) => list.iter().map(|_| Err(e.clone())).collect(), Ok(v) => list.iter().enumerate().map(|(i, (m, p))| { let x = v.as_array().and_then(|v| v.iter().find(|x| x["id"] == json!(i))).cloned().unwrap_or(json!({"error": {"message": "no answer"}})); let r = answer(&x, m); self.keep(format!("rpc {m} {p}"), r.as_ref().unwrap_or(&x["error"])); r }).collect() }
    }
    /// Dollars for one ether, from the public price of an exchange.
    fn ether(&self) -> Res<f64> {
        if let Ok(p) = std::env::var("OWLORE_ETH_USD") { if let Ok(p) = p.parse() { return Ok(p) } } let get = |u: &str| -> Option<J> { serde_json::from_str(&self.http.get(u).call().ok()?.into_string().ok()?).ok() };
        let p = get("https://api.coinbase.com/v2/prices/ETH-USD/spot").map(|j| f(&j["data"]["amount"])).filter(|p| *p > 0.0).or_else(|| get("https://api.kraken.com/0/public/Ticker?pair=ETHUSD").and_then(|j| j["result"].as_object().and_then(|o| o.values().next().map(|v| f(&v["c"][0]))))).unwrap_or(0.0); self.keep("ether".into(), &json!(p)); Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const T: &str = "0x7070707070707070707070707070707070707070"; const D: &str = "0xd1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1d1"; const A: &str = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"; const B: &str = "0x1111111111111111111111111111111111111111"; const C: &str = "0x2222222222222222222222222222222222222222"; const E: &str = "0x5555555555555555555555555555555555555555";
    const SMALL: &str = "0x3333333333333333333333333333333333333333"; const BUSY: &str = "0x4444444444444444444444444444444444444444"; const BURN: &str = "0x000000000000000000000000000000000000dead";
    /// A chain of a few answers, in the shape the real ones have: a supply of a billion, of which E gave a part to C.
    struct Fake { curve: bool, more: bool, most: usize }
    fn int(x: i128) -> String { format!("{}{:032x}", if x < 0 { "f".repeat(32) } else { "0".repeat(32) }, x as u128) }
    fn w(x: f64) -> String { format!("{:064x}", x as u128) }
    fn text(s: &str) -> String { format!("0x{}{}{:0<64}", w(32.0), w(s.len() as f64), tohex(s.as_bytes())) }
    impl Net for Fake {
        fn ether(&self) -> Res<f64> { Ok(2000.0) }
        fn more(&self) -> bool { self.more }
        fn api(&self, p: &str) -> Res<J> {
            assert!(self.more); Ok(if p.ends_with("/counters") { json!({"transactions_count": if p.contains(BUSY) { "900000" } else { "12" }}) }
            else if p.contains("/transactions?") { let a = &p[11..53]; let (from, t) = match a { D | A => (BUSY, "2026-01-02T03:04:05.000000Z"), _ => (SMALL, "2026-01-01T10:00:00.000000Z") }; json!({"items": [{"from": {"hash": from}, "to": {"hash": a}, "value": "60000000000000000", "timestamp": t}]}) }
            else { return Err(format!("no {p}")) })
        }
        fn rpc(&self, m: &str, p: J) -> Res<J> {
            let n = |i: u64| json!(format!("0x{i:x}")); let at = SINCE + 100; let l = |a: &str, t: Vec<String>, d: String, i: u64| json!({"address": a, "topics": t, "data": format!("0x{d}"), "blockNumber": n(at + i), "transactionHash": if i == 0 { "0xlaunch".into() } else { format!("0x{i}") }}); let id = format!("0x{:064x}", 7);
            Ok(match m {
                "eth_blockNumber" => n(SINCE + 1000), "eth_getBlockByNumber" => json!({"timestamp": "0x6b000000"}),
                "eth_getCode" => { let a = low(&p[0]); json!(if [T, POOLS].contains(&a.as_str()) { "0x6080604052" } else if a == B { "0xef01001234" } else { "0x" }) }
                "eth_getTransactionReceipt" => json!({"logs": [l(POOLS, vec![POOL.into(), id, pad(ZERO), pad(T)], w(0.0) + &w(0.0) + &pad(HOOKS[0])[2..] + &w(18_000f64 * 2f64.powi(96)) + &w(0.0), 0)]}),
                "eth_getLogs" => { let t0 = &p[0]["topics"][0]; let t0 = t0[0].as_str().or(t0.as_str()).unwrap(); let own = |a: &str| low(&p[0]["address"]) == a || low(&p[0]["address"][0]) == a; match t0 {
                    LAUNCHED if own(FACTORIES[0]) && !self.curve => json!([l(FACTORIES[0], vec![LAUNCHED.into(), pad("0x1"), pad(T), pad(D)], id[2..].to_string() + &pad(HOOKS[0])[2..] + &w(0.0), 0)]),
                    LAUNCHED_OLD if own(OLDER[0]) && self.curve && block(&p[0]["toBlock"]) >= at => json!([l(CURVE, vec![LAUNCHED_CURVE.into(), pad("0x1"), pad(T), pad(D)], w(0.0) + &w(4.2e18), 0)]),
                    // from tick -887220 to 196000, all of it above the price at the launch
                    LIQUIDITY if own(POOLS) => json!([l(POOLS, vec![LIQUIDITY.into(), id, pad(FACTORIES[0])], int(-887220) + &int(196_000) + &int(100_000_000_000_000_000_000_000) + &w(0.0), 0)]),
                    TRANSFER if own(T) => { // one block each, the launch first; the node refuses to send more than `most` at once
                        let mv = |f: &str, t: &str, x: f64, i: u64| l(T, vec![TRANSFER.into(), pad(f), pad(t)], format!("{:064x}", x as u128 * 10u128.pow(18)), i); let all = [mv(ZERO, FACTORIES[0], 1e9, 0), mv(FACTORIES[0], POOLS, 1e9, 0), mv(POOLS, D, 1.1e7, 0), mv(POOLS, A, 6e7, 1), mv(D, A, 1e6, 2), mv(A, POOLS, 6.1e7, 3), mv(POOLS, B, 7e7, 4), mv(POOLS, E, 8e7, 5), mv(E, C, 5e7, 6), mv(D, BURN, 1e7, 7), mv(E, POOLS, 3e7, 11)];
                        let (a, b) = (block(&p[0]["fromBlock"]), block(&p[0]["toBlock"])); let v: Vec<J> = all.into_iter().filter(|l| (a..=b).contains(&block(&l["blockNumber"]))).collect(); if v.len() > self.most && b > at + 10 { return Err("exceed maximum block range: 50000".into()) } json!(v) }
                    _ => json!([]) } }
                "eth_call" => match p[0]["data"].as_str().unwrap() { "0x06fdde03" => json!(text("Te\u{1b}[31mst")), "0x95d89b41" => json!(text("TST")), "0x313ce567" => json!(format!("0x{}", w(18.0))), "0x18160ddd" => json!(format!("0x{}", w(1e27))), "0x0dfe1681" => return Err("execution reverted".into()),
                    d => { let mut k = vec![0u8; 31]; k.push(7); k.extend([0u8; 31]); k.push(6); json!(format!("0x{}", w(if d.ends_with(&tohex(&keccak(&k))) { 10_000f64 * 2f64.powi(96) } else { 4e22 }))) } }, // the slot, then the depth three further
                _ => return Err(m.into()),
            })
        }
    }
    #[test]
    fn the_node_alone_is_enough() {
        for most in [100, 3] { // whole, then in pieces
            let r = check(&Fake { curve: false, more: false, most }, &format!("look https://x.y/token/{T}?a=1"), &Rules::default(), &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone(); println!("{}{}", r.text(), r.verdict());
            assert_eq!((r.name.as_str(), r.symbol.as_str()), ("Te[31mst", "TST")); // a name cannot write on the terminal
            assert_eq!(c("wallet").ok, Some(false)); assert!(c("wallet").text.contains("7.00%")); // the pool and the burnt tokens are not wallets
            assert_eq!(c("linked").ok, Some(true)); assert!(c("linked").text.contains("none seen among") && c("linked").text.contains("transfers alone"), "{}", c("linked").text); // E gave to C, and holds nothing any more
            assert_eq!(c("launch").ok, Some(false)); assert!(c("launch").text.contains("deployer bought 1.10%") && c("launch").text.contains("bought 6.00%") && c("launch").text.contains("none of it left"), "{}", c("launch").text);
            assert_eq!(c("locked").ok, Some(true)); assert_eq!(c("launches").ok, Some(true)); assert_eq!(c("contract").ok, Some(true)); assert_eq!((r.facts["holders"].as_u64(), r.facts["transfers"].as_u64()), (Some(4), Some(11))); // C, B, the burn, the pool
            // 1e23 x (1/10,000 - 1/18,025) = 4.452 ether in the pool, 1e8 tokens to the ether
            assert!((r.facts["liquidity_usd"].as_f64().unwrap() - 17_808.5).abs() < 0.5 && (r.facts["market_cap_usd"].as_f64().unwrap() - 19800.0).abs() < 5.0, "{}", r.facts); assert_eq!(r.facts["linked"], json!([A]));
        }
    }
    #[test]
    fn a_pool_is_counted_position_by_position() {
        let l = |by: &str, lo: i128, hi: i128, x: i128| json!({"topics": [LIQUIDITY, "0x7", pad(by)], "data": format!("0x{}{}{}{}", int(lo), int(hi), int(x), w(0.0))}); let own = l(HOOKS[0], -200, 200, 1_000_000);
        let (a, b, k) = reserves(&[own.clone(), l(A, -200, 200, 1_000_000)], 1.0); assert!((a - b).abs() < 1.0 && (a - 19_900.0).abs() < 10.0 && (k - 0.5).abs() < 1e-9, "{a} {b} {k}"); // half of it can leave
        assert_eq!(reserves(&[own.clone(), l(A, -200, 200, 1_000_000), l(A, -200, 200, -1_000_000)], 1.0).2, 1.0); let (a, b, _) = reserves(&[own], 2.0); assert!(a == 0.0 && b > 0.0); // taken out again; and past the range only one side is left
    }
    #[test]
    fn an_explorer_adds_where_the_money_came_from_and_busy_wallets_link_nobody() {
        let r = check(&Fake { curve: false, more: true, most: 100 }, T, &Rules::default(), &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone();
        assert_eq!(c("linked").ok, Some(false)); assert!(c("linked").text.contains("2 wallets hold 12.0%") && c("linked").text.contains("the same wallet"), "{}", c("linked").text); // B and C, funded by the same small wallet
        assert!(c("launch").text.contains("same seconds"), "{}", c("launch").text); assert_eq!(r.facts["linked"], json!([A])); // D and A share a busy wallet: that links nobody, the token one sent the other does
    }
    #[test]
    fn on_the_curve_nothing_is_guessed() {
        let fake = |most| Fake { curve: true, more: false, most }; let mut rules = Rules::default(); rules.set("wallet", 8.0).unwrap(); let r = check(&fake(100), T, &rules, &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone();
        assert_eq!(c("wallet").ok, Some(true)); assert_eq!(c("liquidity").ok, None); assert!(c("liquidity").text.contains("still on its launch curve")); assert_eq!(c("locked").ok, None); assert!(r.verdict().contains("could not be checked")); assert_eq!(c("deployer").state(), "note");
        assert_eq!(Rules::from_json(&rules.to_json()), rules); assert!(check(&fake(100), "hello", &rules, &mut |_| {}).is_err()); assert_eq!(when("2026-12-25T00:00:00.000000Z"), Some(1798156800));
        let r = check(&fake(0), T, &rules, &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone(); assert_eq!((c("wallet").ok, c("top").ok, c("linked").ok, c("launch").ok), (None, None, None, None)); assert!(r.facts["holders"].is_null() && r.facts["values"]["wallet"].is_null()); // too many transfers: said, not guessed
    }
}
