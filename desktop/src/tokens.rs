//! Checking a token: the chain is read by owlore-agent, the rules and the user's calls live in Owlore's folder,
//! the same one the terminal uses. Only reads public chain data.
use crate::{blocking, home, Res};
use owlore_agent::{chain, judge::Desk};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};

pub(crate) fn desk() -> Desk { Desk::open(&home()) }
fn view(d: &Desk, a: &str) -> Res<Value> { d.view(a).ok_or_else(|| "This token was not checked yet.".into()) }

/// The rules, the tokens checked so far, how many calls it learned from.
#[tauri::command]
pub fn tokens() -> Value { let d = desk(); json!({"rules": d.rules.list().iter().map(|(n, t, v)| json!({"name": n, "text": t, "value": v})).collect::<Vec<_>>(), "seen": d.seen(), "calls": d.calls.len(), "key": !d.key().is_empty()}) }

#[tauri::command]
pub async fn token_check(app: AppHandle, address: String) -> Res<Value> {
    blocking(move || { let d = desk(); let r = chain::check(&chain::Http::new(&d.key()), &address, &d.rules, &mut |s| { app.emit("token", s).ok(); })?; d.file(&r.to_json())?; view(&d, &r.address) }).await
}
#[tauri::command]
pub fn token_open(address: String) -> Res<Value> { view(&desk(), &address) }
#[tauri::command]
pub fn token_forget(address: String) -> Res<()> { desk().forget(&address) }
#[tauri::command]
pub fn token_rule(name: String, value: f64) -> Res<()> { let mut d = desk(); d.rules.set(&name, value)?; d.save_rules() }
/// The user's own key for the explorer: kept in Owlore's folder, never shown again.
#[tauri::command]
pub fn token_key(key: String) -> Res<()> { desk().save_key(&key) }
/// The user's own call: keep, pass, or nothing to take it back.
#[tauri::command]
pub fn token_call(address: String, keep: Option<bool>, why: String) -> Res<Value> { let mut d = desk(); let r = view(&d, &address)?; d.call(&r, keep, &why)?; view(&d, &address) }
