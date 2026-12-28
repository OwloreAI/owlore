//! Owlore core: read a Hugging Face model folder (config.json, tokenizer.json, safetensors), run the
//! transformer with a KV cache, fine-tune it (LoRA or full) and export it. See THIRD_PARTY_NOTICES.md.
pub mod chat;
pub mod config;
pub mod data;
pub mod export;
pub mod generate;
pub mod gguf;
pub mod lesson;
pub mod mm;
pub mod model;
pub mod st;
pub mod tokenizer;
pub mod train;
pub mod trick;
pub mod xarchive;

pub use config::Cfg;
pub use model::{Kv, Model};
pub use tokenizer::Tokenizer;

pub type Res<T> = Result<T, String>;

/// Open a model folder: weights as f32, plus its tokenizer.
pub fn load(dir: &std::path::Path) -> Res<(Model, Tokenizer)> {
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{f}: {e}"));
    let cfg = Cfg::from_json(&read("config.json")?)?;
    let tok = Tokenizer::from_json(&read("tokenizer.json")?)?;
    Ok((Model::load(cfg, &st::open_dir(dir)?)?, tok))
}

/// `load`, with a PEFT LoRA adapter folded into the weights when one is given.
pub fn load_with_adapter(dir: &std::path::Path, adapter: Option<&std::path::Path>) -> Res<(Model, Tokenizer)> {
    let (mut m, tok) = load(dir)?;
    if let Some(a) = adapter { export::load_adapter(&m, a)?.merge_into(&mut m) }
    Ok((m, tok))
}
