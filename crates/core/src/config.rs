//! Model settings from a Hugging Face `config.json`: llama, mistral, qwen2, qwen3 and gemma3.
use crate::Res;
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct Cfg {
    pub arch: String,
    pub vocab: usize,
    pub dim: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub qkv_bias: bool,
    /// RMS norm on each head's queries and keys (Qwen3, Gemma 3)
    pub qk_norm: bool,
    /// Gemma: embeddings times sqrt(dim), norms after attention and MLP too, (1 + w) norm weights, GELU gate
    pub gemma: bool,
    pub scale: f32,
    /// rotary frequencies for full-attention layers and for windowed ones
    pub inv_freq: Vec<f32>,
    pub inv_freq_local: Vec<f32>,
    /// layers that only look at the last `window` tokens
    pub windowed: Vec<bool>,
    pub window: usize,
    pub eos: Vec<u32>,
    /// rotary base of full-attention layers, and how the rope is scaled (for GGUF)
    pub theta: f32,
    pub rope_scaling: Value,
    pub max_pos: usize,
}

fn u(v: &Value, k: &str) -> Option<usize> { v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize) }
fn f(v: &Value, k: &str) -> Option<f32> { v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32) }

/// Rotary frequencies, with the scaling `p` asks for (none, linear or Llama 3).
fn inv_freq(theta: f32, d: usize, p: &Value) -> Res<Vec<f32>> {
    let base: Vec<f32> = (0..d / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / d as f32)).collect();
    let kind = p.get("rope_type").or(p.get("type")).and_then(|x| x.as_str()).unwrap_or("default");
    let factor = f(p, "factor").unwrap_or(1.0);
    Ok(match kind {
        "default" => base,
        "linear" => base.iter().map(|x| x / factor).collect(),
        "llama3" => {
            let (low, high) = (f(p, "low_freq_factor").unwrap_or(1.0), f(p, "high_freq_factor").unwrap_or(4.0));
            let orig = f(p, "original_max_position_embeddings").unwrap_or(8192.0);
            base.iter().map(|&x| {
                let wl = 2.0 * std::f32::consts::PI / x;
                if wl < orig / high { x } else if wl > orig / low { x / factor } else {
                    let s = (orig / wl - low) / (high - low); (1.0 - s) * x / factor + s * x
                }
            }).collect()
        }
        k => return Err(format!("rope scaling '{k}' not supported")),
    })
}

impl Cfg {
    pub fn from_json(s: &str) -> Res<Cfg> {
        let mut v: Value = serde_json::from_str(s).map_err(|e| format!("config.json: {e}"))?;
        // Gemma 3 sizes that also read images keep the language model in text_config
        if let Some(t) = v.get("text_config").filter(|t| t.is_object()).cloned() {
            let eos = v.get("eos_token_id").cloned(); v = t; if v.get("eos_token_id").is_none() { if let Some(e) = eos { v["eos_token_id"] = e } }
        }
        let arch = v["model_type"].as_str().unwrap_or("llama").to_string();
        let gemma = arch.starts_with("gemma3");
        if !gemma && !["llama", "mistral", "qwen2", "qwen3"].contains(&arch.as_str()) { return Err(format!("model_type '{arch}' not supported")) }
        if v.get("mlp_bias").and_then(|x| x.as_bool()).unwrap_or(false) { return Err("mlp_bias not supported".into()) }
        // Llama's attention_bias also puts a bias on o_proj, which is not handled (Qwen2's q/k/v biases are)
        if arch != "qwen2" && v["attention_bias"].as_bool() == Some(true) { return Err("attention_bias not supported".into()) }
        for k in ["attn_logit_softcapping", "final_logit_softcapping"] { if v.get(k).is_some_and(|x| !x.is_null()) { return Err(format!("{k} not supported")) } }
        let act = v.get("hidden_activation").or(v.get("hidden_act")).and_then(|x| x.as_str()).unwrap_or(if gemma { "gelu_pytorch_tanh" } else { "silu" });
        if act != if gemma { "gelu_pytorch_tanh" } else { "silu" } { return Err(format!("activation '{act}' not supported for {arch}")) }
        let need = |k: &str| u(&v, k).ok_or(format!("config.json: missing {k}"));
        let (dim, heads, layers) = (need("hidden_size")?, need("num_attention_heads")?, need("num_hidden_layers")?);
        let head_dim = u(&v, "head_dim").unwrap_or(dim / heads);
        // transformers 5 writes `rope_parameters` (per layer type for Gemma); older configs rope_theta + rope_scaling
        let rp = v.get("rope_parameters").cloned().unwrap_or(Value::Null);
        let global = rp.get("full_attention").cloned().or(rp.is_object().then(|| rp.clone())).or(v.get("rope_scaling").filter(|x| x.is_object()).cloned()).unwrap_or(json!({}));
        let theta = f(&global, "rope_theta").or(f(&v, "rope_theta")).unwrap_or(10000.0);
        let local = rp.get("sliding_attention").cloned().unwrap_or(json!({"rope_theta": f(&v, "rope_local_base_freq").unwrap_or(10000.0)}));
        let window = u(&v, "sliding_window").unwrap_or(0);
        let windowed: Vec<bool> = if let Some(t) = v["layer_types"].as_array() {
            t.iter().map(|x| x.as_str() == Some("sliding_attention")).collect()
        } else if gemma {
            let p = u(&v, "sliding_window_pattern").or(u(&v, "_sliding_window_pattern")).unwrap_or(6);
            (0..layers).map(|i| (i + 1) % p != 0).collect()
        } else {
            // Mistral windows every layer; Qwen2 only with use_sliding_window, which is not handled
            if arch == "qwen2" && v["use_sliding_window"].as_bool() == Some(true) { return Err("qwen2 use_sliding_window not supported".into()) }
            vec![arch == "mistral" && window > 0; layers]
        };
        if windowed.len() != layers { return Err("layer_types has the wrong length".into()) }
        let eos = match &v["eos_token_id"] { Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(), x => x.as_u64().map(|x| vec![x as u32]).unwrap_or_default() };
        Ok(Cfg {
            vocab: need("vocab_size")?, dim, ffn: need("intermediate_size")?, layers, heads, kv_heads: u(&v, "num_key_value_heads").unwrap_or(heads), head_dim,
            eps: f(&v, "rms_norm_eps").unwrap_or(1e-6),
            qkv_bias: arch == "qwen2",
            qk_norm: arch == "qwen3" || gemma,
            gemma,
            scale: if gemma { f(&v, "query_pre_attn_scalar").unwrap_or(head_dim as f32) } else { head_dim as f32 }.powf(-0.5),
            inv_freq: inv_freq(theta, head_dim, &global)?,
            inv_freq_local: inv_freq(f(&local, "rope_theta").unwrap_or(10000.0), head_dim, &local)?,
            windowed, window, eos, theta, rope_scaling: global.clone(), max_pos: u(&v, "max_position_embeddings").unwrap_or(4096), arch,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_gemma_layer_pattern_and_llama3_rope() {
        let g = Cfg::from_json(r#"{"model_type":"gemma3_text","hidden_size":64,"intermediate_size":128,"num_hidden_layers":6,"num_attention_heads":4,"head_dim":16,"vocab_size":10,"sliding_window":8,"query_pre_attn_scalar":256}"#).unwrap();
        assert_eq!(g.windowed, [true, true, true, true, true, false]); assert_eq!(g.scale, 1.0 / 16.0);
        let l = Cfg::from_json(r#"{"model_type":"llama","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":10,"rope_theta":500000,"rope_scaling":{"rope_type":"llama3","factor":32,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192}}"#).unwrap();
        assert_eq!(l.inv_freq[0], 1.0); assert!((l.inv_freq[7] - 500000f32.powf(-14.0 / 16.0) / 32.0).abs() < 1e-12);
    }
}
