//! `owlore export <model> [--adapter DIR] (--gguf FILE [--weights f32|f16|q8|q4] | --merged DIR [--dtype f32|f16|bf16])`
use owlore_core::{export, gguf::{self, GFmt}, st::Dt};
use std::path::Path;

const HELP: &str = "owlore export <model> [--adapter DIR] (--gguf FILE [--weights f32|f16|q8|q4] | --merged DIR [--dtype f32|f16|bf16])";

pub fn main(a: &[String]) -> Result<(), String> {
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(|s| s.as_str());
    let dir = &crate::cmds::resolve(a.first().filter(|x| !x.starts_with("--")).ok_or(HELP)?)?;
    let adapter = opt("--adapter").map(Path::new);
    let (mut m, tok) = owlore_core::load(dir)?;
    let lora = adapter.map(|p| export::load_adapter(&m, p)).transpose()?;
    let name = dir.file_name().map_or("model".into(), |n| n.to_string_lossy().to_string()) + if adapter.is_some() { "-tuned" } else { "" };
    if let Some(l) = &lora { l.merge_into(&mut m) } // in place: a second copy of the weights may not fit in RAM
    match (opt("--gguf"), opt("--merged")) {
        (Some(out), None) => {
            let fmt = match opt("--weights").unwrap_or("f16") { "f32" => GFmt::F32, "f16" => GFmt::F16, "q8" => GFmt::Q8, "q4" => GFmt::Q4, w => return Err(format!("--weights {w}: use f32, f16, q8 or q4")) };
            gguf::write(&m, &tok, dir, Path::new(out), fmt, &name)?;
            eprintln!("wrote {out} ({fmt:?}, {:.0} MB)", std::fs::metadata(out).map_or(0.0, |x| x.len() as f64 / 1e6));
        }
        (None, Some(out)) => {
            let dt = match opt("--dtype").unwrap_or("bf16") { "f32" => Dt::F32, "f16" => Dt::F16, "bf16" => Dt::BF16, d => return Err(format!("--dtype {d}: use f32, f16 or bf16")) };
            export::save_merged(&m, None, dir, Path::new(out), dt)?;
            eprintln!("wrote a Hugging Face checkpoint to {out} ({dt:?})");
        }
        _ => return Err(HELP.into()),
    }
    Ok(())
}
