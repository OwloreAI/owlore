//! `owlore serve`: an OpenAI-compatible HTTP server (chat completions, completions, models) and a small chat page.
//! std's TcpListener with a thread for each request; the model answers one at a time. `Connection: close` after each response.
use crate::engine::Engine;
use crate::{has, opt, studio::{self, Studio}};
use owlore_core::{generate::Sampler, Res};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::{atomic::{AtomicUsize, Ordering::SeqCst}, Arc, Mutex};
use crate::pay::{lock, No, Pay};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_BODY: usize = 1 << 20;
const MAX_TOKENS: f64 = 8192.0;
/// Requests open at once; the next one is told to come back.
const MAX_OPEN: usize = 64;
const PAGE: &str = include_str!("page.html");

struct Server { e: Engine, key: Option<String>, cors: bool, pay: Option<Arc<Mutex<Pay>>>, web: Option<Studio>, port: u16 }
struct Req { method: String, path: String, auth: Option<String>, via: String, host: String, origin: Option<String>, body: Vec<u8> }
type Fail = (u16, String);

pub fn main(a: &[String]) -> Res<()> {
    let dir = &crate::cmds::resolve(a.first().filter(|d| !d.starts_with("--")).ok_or("usage: owlore serve <model dir> [--port 8080] [--host 127.0.0.1] [--api-key KEY] [--cors] [--site DIR] [--adapter DIR] [--gpu [--weights f16|q8|q4|f32]] [--price 10 --pay-to 0xWALLET --token 0xTOKEN [--rpc URL] [--chain-id N] [--ledger FILE]]")?)?;
    let host = opt(a, "--host").unwrap_or("127.0.0.1");
    let port: u16 = opt(a, "--port").unwrap_or("8080").parse().map_err(|_| "--port must be a number")?;
    let key = opt(a, "--api-key").map(str::to_string);
    // paid answers: each buyer's key is its own lock, so a priced server may be opened without --api-key
    let pay = match opt(a, "--price") { None => None, Some(price) => {
        let to = opt(a, "--pay-to").ok_or("--price needs --pay-to 0xYOUR_WALLET, where the payments arrive")?;
        let token = opt(a, "--token").ok_or("--price needs --token 0xCONTRACT, the token you are paid in")?;
        let chain = Arc::new(crate::pay::Rpc::new(opt(a, "--rpc").unwrap_or(crate::pay::RPC)));
        Some(Arc::new(Mutex::new(Pay::open(chain, crate::num(a, "--chain-id", crate::pay::CHAIN)?, token, to, price, opt(a, "--ledger").unwrap_or("owlore-earnings.json").into())?)))
    } };
    if !["127.0.0.1", "localhost", "::1"].contains(&host) && key.is_none() && pay.is_none() { return Err(format!("refusing to listen on {host} without --api-key")) }
    // the pages may train and write files, so they are for this computer alone
    let site = opt(a, "--site"); if site.is_some() && (host != "127.0.0.1" && host != "localhost" || key.is_some() || pay.is_some() || has(a, "--cors") || crate::gpu_fmt(a)?.is_some()) { return Err("--site is for this computer alone, on the processor: leave out --host, --api-key, --price, --cors and --gpu".into()) }
    let adapter = opt(a, "--adapter"); let e = Engine::load(dir.as_path(), adapter.filter(|_| site.is_none()).map(std::path::Path::new), crate::gpu_fmt(a)?)?;
    let web = site.map(|s| Studio::open(s, dir, adapter, &e)).transpose()?;
    let srv = Arc::new(Server { e, key, cors: has(a, "--cors"), pay, web, port });
    if let Some(p) = srv.pay.clone() { eprintln!("owlore: {} per answer, paid to {}", lock(&p).price_text(), opt(a, "--pay-to").unwrap_or("")); std::thread::spawn(move || crate::pay::watch(&p)); }
    let l = TcpListener::bind((host, port)).map_err(|e| format!("{host}:{port}: {e}"))?;
    eprintln!("owlore: serving {} on http://{host}:{port}/ (OpenAI API at /v1)", srv.e.name);
    let open = Arc::new(AtomicUsize::new(0));
    for mut s in l.incoming().flatten() {
        if open.fetch_add(1, SeqCst) >= MAX_OPEN { open.fetch_sub(1, SeqCst); s.set_write_timeout(Some(Duration::from_secs(1))).ok(); srv.send_json(&mut s, 503, &err_json(503, "too many requests at once; try again")).ok(); continue }
        let (srv, open) = (srv.clone(), open.clone());
        std::thread::spawn(move || {
            struct Gone(Arc<AtomicUsize>); impl Drop for Gone { fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); } } let _gone = Gone(open);
            if let Err(e) = srv.handle(s) { eprintln!("request: {e}") }
        });
    }
    Ok(())
}

fn read_req(s: &mut TcpStream) -> Result<Req, Fail> {
    let mut r = BufReader::new(s);
    let bad = |m: &str| (400, m.to_string());
    let mut line = String::new();
    r.read_line(&mut line).map_err(|_| bad("could not read the request"))?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().ok_or(bad("empty request"))?.to_string(), parts.next().ok_or(bad("no path"))?.to_string());
    let (mut len, mut auth, mut size, mut via, mut host, mut origin) = (0, None, 0, String::new(), String::new(), None);
    loop {
        line.clear();
        size += r.read_line(&mut line).map_err(|_| bad("could not read the headers"))?;
        if size > 64 << 10 { return Err((431, "headers too large".into())) }
        let l = line.trim_end();
        if l.is_empty() { break }
        let Some((k, v)) = l.split_once(':') else { return Err(bad("bad header")) };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "content-length" => len = v.parse().map_err(|_| bad("bad Content-Length"))?,
            "transfer-encoding" => return Err((411, "send a Content-Length body".into())),
            "authorization" => auth = Some(v.to_string()),
            "host" => host = v.to_string(),
            "origin" => origin = Some(v.to_string()),
            "x-forwarded-for" => via = v.to_string(),
            _ => {}
        }
    }
    if len > MAX_BODY { return Err((413, format!("body larger than {MAX_BODY} bytes"))) }
    let mut body = vec![0; len];
    r.read_exact(&mut body).map_err(|_| bad("body shorter than Content-Length"))?;
    Ok(Req { method, path, auth, via, host, origin, body })
}

fn reason(code: u16) -> &'static str {
    match code { 200 => "OK", 204 => "No Content", 400 => "Bad Request", 401 => "Unauthorized", 402 => "Payment Required", 404 => "Not Found", 403 => "Forbidden", 405 => "Method Not Allowed", 409 => "Conflict", 411 => "Length Required", 413 => "Payload Too Large", 429 => "Too Many Requests", 431 => "Request Header Fields Too Large", 503 => "Service Unavailable", _ => "Internal Server Error" }
}

fn err_json(code: u16, msg: &str) -> Value {
    let kind = match code { 401 => "authentication_error", 404 => "not_found_error", 500.. => "server_error", _ => "invalid_request_error" };
    json!({"error": {"message": msg, "type": kind, "param": null, "code": null}})
}

/// Comparing every byte keeps the time from telling how much of a guessed key was right.
fn same(a: &str, b: &str) -> bool { a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0 }

/// Who is asking, to count invoices. Behind a tunnel or a proxy on this machine every request comes
/// from here, so the address it adds last is used. Empty when there is no telling. An IPv6 visitor owns a /64.
fn client(peer: Option<IpAddr>, via: &str) -> String {
    let ip = match peer { Some(i) if !i.to_canonical().is_loopback() => Some(i), _ => via.rsplit(',').next().and_then(|x| x.trim().parse().ok()) };
    match ip.map(|i| i.to_canonical()) { Some(IpAddr::V6(i)) => i.segments()[..4].iter().map(|x| format!("{x:x}:")).collect(), Some(i) => i.to_string(), None => String::new() }
}

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

impl Server {
    fn head(&self, s: &mut TcpStream, code: u16, ctype: &str, len: Option<usize>) -> std::io::Result<()> {
        let mut h = format!("HTTP/1.1 {code} {}\r\nConnection: close\r\n", reason(code));
        if !ctype.is_empty() { h += &format!("Content-Type: {ctype}\r\n") }
        if let Some(n) = len { h += &format!("Content-Length: {n}\r\n") } else { h += "Cache-Control: no-cache\r\n" }
        if self.cors { h += "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n" }
        s.write_all((h + "\r\n").as_bytes())
    }
    fn send(&self, s: &mut TcpStream, code: u16, ctype: &str, body: &str) -> std::io::Result<()> { self.head(s, code, ctype, Some(body.len()))?; s.write_all(body.as_bytes()) }
    fn send_json(&self, s: &mut TcpStream, code: u16, v: &Value) -> std::io::Result<()> { self.send(s, code, "application/json", &v.to_string()) }

    fn handle(self: &Arc<Self>, mut s: TcpStream) -> std::io::Result<()> {
        s.set_read_timeout(Some(Duration::from_secs(30)))?; s.set_write_timeout(Some(Duration::from_secs(30)))?;
        let req = match read_req(&mut s) { Ok(r) => r, Err((c, m)) => return self.send_json(&mut s, c, &err_json(c, &m)) };
        let path = req.path.split('?').next().unwrap_or("");
        if let Some(w) = &self.web {
            if !studio::ours(&req.host, req.origin.as_deref(), self.port) { return self.send_json(&mut s, 403, &err_json(403, "open this address on the computer that runs it")) }
            if path.starts_with("/api/") {
                let go = |kind: &'static str, b: Value| { let srv = self.clone(); std::thread::spawn(move || if let Some(w) = &srv.web { w.work(&srv.e, kind, &b) }); };
                return match w.api(&self.e, &req.method, path, req.path.split_once('?').map_or("", |q| q.1), &req.body, go) { Ok(v) => self.send_json(&mut s, 200, &v), Err((c, m)) => self.send_json(&mut s, c, &err_json(c, &m)) }
            }
            if req.method == "GET" && path == "/chat" { return self.send(&mut s, 200, "text/html; charset=utf-8", PAGE) }
            if req.method == "GET" && !path.starts_with("/v1/") { if let Some((t, b)) = w.page(path) { self.head(&mut s, 200, t, Some(b.len()))?; return s.write_all(&b) } }
            if req.method == "POST" && w.busy() { return self.send_json(&mut s, 503, &err_json(503, "the model is busy learning; ask again when it is done")) }
        }
        let known = ["/v1/models", "/v1/chat/completions", "/v1/completions"];
        let authed = self.key.as_ref().is_none_or(|k| req.auth.as_deref().and_then(|a| a.strip_prefix("Bearer ")).is_some_and(|a| same(a.trim(), k)));
        let bearer = req.auth.as_deref().and_then(|a| a.strip_prefix("Bearer ")).unwrap_or("").trim();
        let fail = |s: &mut TcpStream, c: u16, m: &str| self.send_json(s, c, &err_json(c, m));
        // paid answers: the author's own --api-key is free, everyone else needs a key with answers on it
        let mut buyer = None;
        if let Some(p) = self.pay.as_ref().filter(|_| !authed || self.key.is_none()) {
            match (req.method.as_str(), path) {
                ("GET", "/v1/pay") => { let t = lock(p).terms(); return self.send_json(&mut s, 200, &t) }
                ("POST", "/v1/pay") => {
                    let n = serde_json::from_slice::<Value>(&req.body).ok().and_then(|v| v["answers"].as_u64()).unwrap_or(0);
                    let who = client(s.peer_addr().ok().map(|a| a.ip()), &req.via); let r = lock(p).invoice(n, &who);
                    return match r { Ok(v) => self.send_json(&mut s, 200, &v), Err(No::Bad(e)) => fail(&mut s, 400, &e), Err(No::Many(e)) => fail(&mut s, 429, &e), Err(No::Down(e)) => fail(&mut s, 503, &e) }
                }
                ("GET", "/v1/pay/status") => { let r = lock(p).status(bearer); return match r {
                    Ok(Some((paid, left))) => self.send_json(&mut s, 200, &json!({"paid": paid, "answers_left": left})), Ok(None) => fail(&mut s, 404, "unknown key"),
                    Err(_) => fail(&mut s, 503, "the chain cannot be read right now; your payment is safe, try again") } }
                ("POST", "/v1/chat/completions" | "/v1/completions") => { let (r, price, terms) = { let p = lock(p); (p.status(bearer), p.price_text(), p.terms()) }; match r {
                    Ok(Some((true, n))) if n > 0 => buyer = Some(bearer),
                    Err(_) => return fail(&mut s, 503, "the chain cannot be read right now; try again"),
                    r => { let why = match r { Ok(Some((false, _))) => "this key is not paid yet", Ok(Some(_)) => "no answers left on this key", _ => "each answer is paid" };
                        return self.send_json(&mut s, 402, &json!({"error": {"message": format!("{why}: POST /v1/pay with {{\"answers\": 10}} for a key and the amount to send ({price} each)"), "type": "payment_required"}, "pay": terms})) }
                } }
                _ => {}
            }
        }
        let authed = authed || buyer.is_some() || (self.pay.is_some() && path == "/v1/models");
        let r = match (req.method.as_str(), path) {
            ("OPTIONS", _) if self.cors => return self.send(&mut s, 204, "", ""),
            ("GET", "/") => return self.send(&mut s, 200, "text/html; charset=utf-8", PAGE),
            _ if !authed => Err((401, "invalid or missing API key (Authorization: Bearer KEY)".into())),
            ("GET", "/v1/models") => Ok(json!({"object": "list", "data": [{"id": self.e.name, "object": "model", "created": 0, "owned_by": "owlore"}]})),
            ("POST", "/v1/chat/completions") => return self.complete(&mut s, &req.body, true, buyer),
            ("POST", "/v1/completions") => return self.complete(&mut s, &req.body, false, buyer),
            (m, p) if p == "/" || known.contains(&p) => Err((405, format!("{m} is not allowed on {p}"))),
            (_, p) => Err((404, format!("unknown route {p}"))),
        };
        match r { Ok(v) => self.send_json(&mut s, 200, &v), Err((c, m)) => self.send_json(&mut s, c, &err_json(c, &m)) }
    }

    fn complete(&self, s: &mut TcpStream, body: &[u8], chat: bool, buyer: Option<&str>) -> std::io::Result<()> {
        let p = match self.prepare(body, chat) { Ok(p) => p, Err(m) => return self.send_json(s, 400, &err_json(400, &m)) };
        // charged once the request is known to be good, before the model starts
        if let (Some(pay), Some(k)) = (&self.pay, buyer) { if let Err(m) = lock(pay).take(k) { return self.send_json(s, 402, &err_json(402, &m)) } }
        let (id, created) = (format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, now()), now());
        let obj = match (chat, p.stream) { (true, true) => "chat.completion.chunk", (true, false) => "chat.completion", _ => "text_completion" };
        let envelope = |choice: Value| json!({"id": id, "object": obj, "created": created, "model": self.e.name, "choices": [choice]});
        let piece = |text: Option<&str>, finish: Value| match (chat, p.stream) {
            (true, true) => json!({"index": 0, "delta": text.map_or(json!({}), |t| json!({"content": t})), "finish_reason": finish}),
            (true, false) => json!({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}),
            _ => json!({"index": 0, "text": text.unwrap_or(""), "logprobs": null, "finish_reason": finish}),
        };
        let usage = |o: &crate::engine::Out| json!({"prompt_tokens": p.ids.len(), "completion_tokens": o.tokens, "total_tokens": p.ids.len() + o.tokens, "prompt_tokens_details": {"cached_tokens": o.cached}, "read_ms": (o.read * 1e3).round(), "write_ms": (o.write * 1e3).round()});
        if !p.stream {
            let o = self.e.run(&p.ids, p.max, &p.sampler, p.seed, &p.stop, |_| true);
            let mut v = envelope(piece(Some(&o.text), json!(o.finish)));
            v["usage"] = usage(&o);
            return self.send_json(s, 200, &v);
        }
        self.head(s, 200, "text/event-stream", None)?;
        let sse = |s: &mut TcpStream, v: &Value| s.write_all(format!("data: {v}\n\n").as_bytes()).and_then(|_| s.flush());
        if chat { let mut first = envelope(piece(Some(""), Value::Null)); first["choices"][0]["delta"]["role"] = json!("assistant"); sse(s, &first)? }
        let o = self.e.run(&p.ids, p.max, &p.sampler, p.seed, &p.stop, |t| sse(s, &envelope(piece(Some(t), Value::Null))).is_ok());
        let mut last = envelope(piece(None, json!(o.finish)));
        last["usage"] = usage(&o);
        sse(s, &last)?;
        s.write_all(b"data: [DONE]\n\n")
    }

    fn prepare(&self, body: &[u8], chat: bool) -> Result<Params, String> {
        let b: Value = serde_json::from_slice(body).map_err(|e| format!("body is not valid JSON: {e}"))?;
        if !b.is_object() { return Err("body must be a JSON object".into()) }
        let num = |k: &str, lo: f64, hi: f64| match b.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_f64().filter(|x| (lo..=hi).contains(x)).map(Some).ok_or(format!("'{k}' must be a number from {lo} to {hi}")),
        };
        if num("n", 1.0, 1.0)?.is_some_and(|n| n != 1.0) { return Err("only n=1 is supported".into()) }
        let temp = num("temperature", 0.0, 2.0)?.unwrap_or(1.0) as f32;
        let top_p = num("top_p", 0.0, 1.0)?.unwrap_or(1.0) as f32;
        let max = num("max_tokens", 1.0, MAX_TOKENS)?.or(num("max_completion_tokens", 1.0, MAX_TOKENS)?).unwrap_or(256.0) as usize;
        let seed = num("seed", 0.0, u64::MAX as f64)?.map_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64), |x| x as u64);
        let stop: Vec<String> = match b.get("stop") {
            None | Some(Value::Null) => vec![],
            Some(Value::String(x)) => vec![x.clone()],
            Some(Value::Array(a)) if a.len() <= 4 && a.iter().all(Value::is_string) => a.iter().map(|x| x.as_str().unwrap().to_string()).collect(),
            _ => return Err("'stop' must be a string or a list of up to 4 strings".into()),
        };
        let stream = match b.get("stream") { None | Some(Value::Null) => false, Some(Value::Bool(x)) => *x, _ => return Err("'stream' must be true or false".into()) };
        let ids = if chat {
            let msgs = b.get("messages").and_then(Value::as_array).filter(|m| !m.is_empty()).ok_or("'messages' must be a non-empty list")?;
            for m in msgs {
                if !m["role"].is_string() { return Err("each message needs a string 'role'".into()) }
                if !(m["content"].is_string() || m["content"].is_null()) { return Err("message 'content' must be a string (text only)".into()) }
            }
            self.e.chat_ids(&b["messages"], b.get("tools").filter(|t| t.is_array()))?
        } else {
            let prompt = b.get("prompt").and_then(Value::as_str).ok_or("'prompt' must be a string")?;
            self.e.tok.encode(prompt, true)?
        };
        let sampler = if temp == 0.0 { Sampler::greedy() } else { Sampler { temperature: temp, top_k: 0, top_p, repeat_penalty: 1.0 } };
        Ok(Params { ids, max, sampler, seed, stop: stop.into_iter().filter(|s| !s.is_empty()).collect(), stream })
    }
}

struct Params { ids: Vec<u32>, max: usize, sampler: Sampler, seed: u64, stop: Vec<String>, stream: bool }
