//! MLX-based model loader for Qwen3-Coder-Next
//!
//! Uses `mlx-rs` to load MLX-format safetensors models (e.g. from mlx-community),
//! bypassing candle's GGUF dtype 39 limitation.
//!
//! The key insight: load and run inference via MLX, then convert
//! logits/embeddings to candle tensors at the boundary for the physics engine.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use mlx_rs::module::{Module, Param};
use mlx_rs::nn;
use mlx_rs::ops;
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

// =============================================================================
// MLX ↔ CANDLE TENSOR CONVERSION
// =============================================================================

/// Convert an mlx-rs Array to a candle Tensor.
/// Copies data from MLX's unified memory into candle's memory space.
pub fn mlx_to_candle(arr: &Array, device: &Device) -> Result<Tensor> {
    // Force evaluation in case of lazy compute
    arr.eval()
        .map_err(|e| anyhow::anyhow!("MLX eval error: {}", e))?;

    let shape: Vec<usize> = arr.shape().iter().map(|&x| x as usize).collect();
    let dtype = arr.dtype();

    match dtype {
        mlx_rs::Dtype::Float32 => {
            let data: Vec<f32> = arr
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX as_slice error: {}", e))?
                .to_vec();
            Ok(Tensor::from_vec(data, shape.as_slice(), device)?)
        }
        mlx_rs::Dtype::Float16 => {
            // Convert to f32 first, then to candle F16
            let f32_arr = arr
                .as_type::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX dtype cast error: {}", e))?;
            let data: Vec<f32> = f32_arr
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX as_slice error: {}", e))?
                .to_vec();
            let t = Tensor::from_vec(data, shape.as_slice(), device)?;
            Ok(t.to_dtype(DType::F16)?)
        }
        mlx_rs::Dtype::Bfloat16 => {
            let f32_arr = arr
                .as_type::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX dtype cast error: {}", e))?;
            let data: Vec<f32> = f32_arr
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX as_slice error: {}", e))?
                .to_vec();
            let t = Tensor::from_vec(data, shape.as_slice(), device)?;
            Ok(t.to_dtype(DType::BF16)?)
        }
        _ => {
            // Fall back: cast to f32
            let f32_arr = arr
                .as_type::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX dtype cast error: {}", e))?;
            let data: Vec<f32> = f32_arr
                .as_slice::<f32>()
                .map_err(|e| anyhow::anyhow!("MLX as_slice error: {}", e))?
                .to_vec();
            Ok(Tensor::from_vec(data, shape.as_slice(), device)?)
        }
    }
}

/// Convert a candle Tensor to an mlx-rs Array.
/// Used to feed token IDs into the MLX model.
pub fn candle_to_mlx(tensor: &Tensor) -> Result<Array> {
    let tensor_f32 = tensor.to_dtype(DType::F32)?;
    let data = tensor_f32.flatten_all()?.to_vec1::<f32>()?;
    let shape: Vec<i32> = tensor.dims().iter().map(|&d| d as i32).collect();
    Ok(Array::from_slice(&data, &shape))
}

// =============================================================================
// QWEN3 MODEL CONFIGURATION
// =============================================================================

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen3Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
}

fn default_max_position_embeddings() -> usize {
    4096
}

// =============================================================================
// MLX MODEL WRAPPER
// =============================================================================

/// A simplified Qwen3 model that runs on MLX.
/// Exposes `embed_tokens_forward()` and `forward_physics()` matching the
/// candle QuantizedNakedLlama API surface.
pub struct MlxQwen3Model {
    config: Qwen3Config,
    weights: HashMap<String, Array>,
    kv_cache: Vec<Option<(Array, Array)>>,
    cos_cache: Array,
    sin_cache: Array,
}

impl MlxQwen3Model {
    /// Load model from a directory containing config.json and model.safetensors
    pub fn load(model_dir: &Path) -> Result<Self> {
        // Load config
        let config_path = model_dir.join("config.json");
        // Prevent path traversal attacks by rejecting paths containing '..'
        if config_path
            .components()
            .any(|c| c == std::path::Component::ParentDir)
        {
            return Err(anyhow::anyhow!("Invalid input: {}", config_path.display()));
        }
        let config: Qwen3Config = serde_json::from_slice(&std::fs::read(&config_path)?)?;
        println!(
            " [MLX] Config loaded: {} layers, {} hidden, {} heads",
            config.num_hidden_layers, config.hidden_size, config.num_attention_heads
        );

        // Load safetensors weights
        let weights_path = model_dir.join("model.safetensors");
        let weights = if weights_path.exists() {
            Self::load_safetensors_file(&weights_path)?
        } else {
            // Try sharded format (model-00001-of-00002.safetensors, etc.)
            Self::load_sharded_safetensors(model_dir)?
        };

        println!(" [MLX] Loaded {} weight tensors", weights.len());

        // Precompute RoPE embeddings
        let head_dim = config.hidden_size / config.num_attention_heads;
        let max_seq = config.max_position_embeddings;
        let (cos_cache, sin_cache) = Self::precompute_rope(head_dim, config.rope_theta, max_seq)?;

        let kv_cache = vec![None; config.num_hidden_layers];

        Ok(Self {
            config,
            weights,
            kv_cache,
            cos_cache,
            sin_cache,
        })
    }

    fn load_safetensors_file(path: &Path) -> Result<HashMap<String, Array>> {
        // Prevent path traversal attacks by rejecting paths containing '..'
        if path
            .components()
            .any(|c| c == std::path::Component::ParentDir)
        {
            return Err(anyhow::anyhow!("Invalid input: {}", path.display()));
        }
        let data = std::fs::read(path)?;
        let tensors = safetensors::SafeTensors::deserialize(&data)
            .map_err(|e| anyhow::anyhow!("Safetensors error: {}", e))?;

        let mut weights = HashMap::new();
        for (name, tensor_view) in tensors.tensors() {
            let shape: Vec<i32> = tensor_view.shape().iter().map(|&d| d as i32).collect();
            let data = tensor_view.data();

            // Convert based on dtype
            let arr = match tensor_view.dtype() {
                safetensors::Dtype::F32 => {
                    let floats: Vec<f32> = data
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    Array::from_slice(&floats, &shape)
                }
                safetensors::Dtype::F16 => {
                    let halfs: Vec<f32> = data
                        .chunks_exact(2)
                        .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                        .collect();
                    Array::from_slice(&halfs, &shape)
                }
                safetensors::Dtype::BF16 => {
                    let bfloats: Vec<f32> = data
                        .chunks_exact(2)
                        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                        .collect();
                    Array::from_slice(&bfloats, &shape)
                }
                dt => {
                    eprintln!(
                        " [MLX] Warning: unsupported dtype {:?} for tensor {}, skipping",
                        dt, name
                    );
                    continue;
                }
            };
            weights.insert(name.to_string(), arr);
        }
        Ok(weights)
    }

    fn load_sharded_safetensors(model_dir: &Path) -> Result<HashMap<String, Array>> {
        let mut all_weights = HashMap::new();
        let mut shard_idx = 1;

        // Find the index file to know total shards
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            // Prevent path traversal attacks by rejecting paths containing '..'
            if index_path
                .components()
                .any(|c| c == std::path::Component::ParentDir)
            {
                return Err(anyhow::anyhow!("Invalid input: {}", index_path.display()));
            }
            let index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
            if let Some(weight_map) = index.get("weight_map").and_then(|v| v.as_object()) {
                // Get unique shard files
                let mut shard_files: Vec<String> = weight_map
                    .values()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                shard_files.sort();
                shard_files.dedup();

                for shard_file in &shard_files {
                    let shard_path = model_dir.join(shard_file);
                    if shard_path.exists() {
                        println!(" [MLX] Loading shard: {}", shard_file);
                        let shard_weights = Self::load_safetensors_file(&shard_path)?;
                        all_weights.extend(shard_weights);
                    }
                }
            }
        } else {
            // Try numbered pattern
            loop {
                let shard_name = format!("model-{:05}-of-*.safetensors", shard_idx);
                let pattern = model_dir.join(&shard_name);
                // Simple glob: try common patterns
                // Prevent path traversal attacks by rejecting paths containing '..'
                if model_dir
                    .components()
                    .any(|c| c == std::path::Component::ParentDir)
                {
                    return Err(anyhow::anyhow!("Invalid input: {}", model_dir.display()));
                }
                let candidates: Vec<_> = std::fs::read_dir(model_dir)?
                    .filter_map(|e| e.ok())
                    .filter(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        name.starts_with(&format!("model-{:05}-of-", shard_idx))
                            && name.ends_with(".safetensors")
                    })
                    .collect();

                if candidates.is_empty() {
                    break;
                }

                for entry in candidates {
                    println!(" [MLX] Loading shard: {:?}", entry.file_name());
                    let shard_weights = Self::load_safetensors_file(&entry.path())?;
                    all_weights.extend(shard_weights);
                }
                shard_idx += 1;
            }
        }

        if all_weights.is_empty() {
            anyhow::bail!("No safetensors files found in {:?}", model_dir);
        }
        Ok(all_weights)
    }

    fn precompute_rope(head_dim: usize, theta: f64, max_seq: usize) -> Result<(Array, Array)> {
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / (theta as f32).powf(i as f32 / head_dim as f32))
            .collect();

        let positions: Vec<f32> = (0..max_seq).map(|i| i as f32).collect();

        let inv_freq_arr = Array::from_slice(&inv_freq, &[1, head_dim as i32 / 2]);
        let pos_arr = Array::from_slice(&positions, &[max_seq as i32, 1]);

        let freqs = pos_arr
            .matmul(&inv_freq_arr)
            .map_err(|e| anyhow::anyhow!("RoPE matmul error: {}", e))?;

        let cos = freqs
            .cos()
            .map_err(|e| anyhow::anyhow!("cos error: {}", e))?;
        let sin = freqs
            .sin()
            .map_err(|e| anyhow::anyhow!("sin error: {}", e))?;

        Ok((cos, sin))
    }

    fn get_weight(&self, name: &str) -> Result<&Array> {
        self.weights
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Weight '{}' not found", name))
    }

    fn rms_norm(&self, x: &Array, weight: &Array, eps: f64) -> Result<Array> {
        let x_f32 = x
            .as_type::<f32>()
            .map_err(|e| anyhow::anyhow!("rms_norm cast: {}", e))?;
        let sq = x_f32
            .square()
            .map_err(|e| anyhow::anyhow!("square: {}", e))?;
        let mean_sq = sq
            .mean_axes(&[-1], true)
            .map_err(|e| anyhow::anyhow!("mean: {}", e))?;
        let eps_arr = Array::from_slice(&[eps as f32], &[1]);
        let rms = (mean_sq + eps_arr).map_err(|e| anyhow::anyhow!("add eps: {}", e))?;
        let rsqrt = rms.rsqrt().map_err(|e| anyhow::anyhow!("rsqrt: {}", e))?;
        let normed = (x_f32 * rsqrt).map_err(|e| anyhow::anyhow!("mul rsqrt: {}", e))?;
        (normed * weight.as_ref()).map_err(|e| anyhow::anyhow!("mul weight: {}", e).into())
    }

    /// Run token embedding only
    pub fn embed_tokens(&self, token_ids: &Array) -> Result<Array> {
        let embed_weight = self.get_weight("model.embed_tokens.weight")?;
        // Embedding lookup: gather rows from embedding matrix
        let embedded = embed_weight
            .take(token_ids, 0)
            .map_err(|e| anyhow::anyhow!("embed_tokens error: {}", e))?;
        Ok(embedded)
    }

    /// Full forward pass returning (logits, last_hidden_state)
    pub fn forward(&mut self, token_ids: &Array, index_pos: usize) -> Result<(Array, Array)> {
        let seq_len = token_ids.shape()[token_ids.ndim() - 1] as usize;

        // Embed tokens
        let mut hidden = self.embed_tokens(token_ids)?;

        // Transformer layers
        for layer_idx in 0..self.config.num_hidden_layers {
            let prefix = format!("model.layers.{}", layer_idx);

            // Self-attention with RMSNorm
            let attn_norm_w = self
                .get_weight(&format!("{}.input_layernorm.weight", prefix))?
                .clone();
            let normed = self.rms_norm(&hidden, &attn_norm_w, self.config.rms_norm_eps)?;

            // QKV projections
            let q_weight = self
                .get_weight(&format!("{}.self_attn.q_proj.weight", prefix))?
                .clone();
            let k_weight = self
                .get_weight(&format!("{}.self_attn.k_proj.weight", prefix))?
                .clone();
            let v_weight = self
                .get_weight(&format!("{}.self_attn.v_proj.weight", prefix))?
                .clone();
            let o_weight = self
                .get_weight(&format!("{}.self_attn.o_proj.weight", prefix))?
                .clone();

            let q = normed
                .matmul(&q_weight.t())
                .map_err(|e| anyhow::anyhow!("q_proj: {}", e))?;
            let k = normed
                .matmul(&k_weight.t())
                .map_err(|e| anyhow::anyhow!("k_proj: {}", e))?;
            let v = normed
                .matmul(&v_weight.t())
                .map_err(|e| anyhow::anyhow!("v_proj: {}", e))?;

            let head_dim = self.config.hidden_size / self.config.num_attention_heads;
            let n_heads = self.config.num_attention_heads as i32;
            let n_kv_heads = self.config.num_key_value_heads as i32;

            // Reshape for multi-head attention [batch, seq, heads, head_dim]
            let q = q
                .reshape(&[-1, seq_len as i32, n_heads, head_dim as i32])
                .map_err(|e| anyhow::anyhow!("q reshape: {}", e))?;
            let k = k
                .reshape(&[-1, seq_len as i32, n_kv_heads, head_dim as i32])
                .map_err(|e| anyhow::anyhow!("k reshape: {}", e))?;
            let v = v
                .reshape(&[-1, seq_len as i32, n_kv_heads, head_dim as i32])
                .map_err(|e| anyhow::anyhow!("v reshape: {}", e))?;

            // Transpose to [batch, heads, seq, head_dim]
            let q = q
                .transpose(&[0, 2, 1, 3])
                .map_err(|e| anyhow::anyhow!("q transpose: {}", e))?;
            let k = k
                .transpose(&[0, 2, 1, 3])
                .map_err(|e| anyhow::anyhow!("k transpose: {}", e))?;
            let v = v
                .transpose(&[0, 2, 1, 3])
                .map_err(|e| anyhow::anyhow!("v transpose: {}", e))?;

            // Apply RoPE
            let q = self.apply_rope(&q, index_pos, head_dim)?;
            let k = self.apply_rope(&k, index_pos, head_dim)?;

            // KV cache
            let (k, v) = if let Some(Some((k_cache, v_cache))) = self.kv_cache.get(layer_idx) {
                if index_pos > 0 {
                    let k = ops::concatenate(&[k_cache, &k], 2)
                        .map_err(|e| anyhow::anyhow!("k cache cat: {}", e))?;
                    let v = ops::concatenate(&[v_cache, &v], 2)
                        .map_err(|e| anyhow::anyhow!("v cache cat: {}", e))?;
                    (k, v)
                } else {
                    (k, v)
                }
            } else {
                (k, v)
            };
            self.kv_cache[layer_idx] = Some((k.clone(), v.clone()));

            // GQA: repeat KV heads if needed
            let n_rep = self.config.num_attention_heads / self.config.num_key_value_heads;
            let (k, v) = if n_rep > 1 {
                let k = self.repeat_kv(&k, n_rep)?;
                let v = self.repeat_kv(&v, n_rep)?;
                (k, v)
            } else {
                (k, v)
            };

            // Scaled dot-product attention
            let scale = Array::from_slice(&[1.0f32 / (head_dim as f32).sqrt()], &[1]);
            let attn_weights = q
                .matmul(
                    &k.transpose(&[0, 1, 3, 2])
                        .map_err(|e| anyhow::anyhow!("k transpose: {}", e))?,
                )
                .map_err(|e| anyhow::anyhow!("attn matmul: {}", e))?;
            let attn_weights =
                (attn_weights * scale).map_err(|e| anyhow::anyhow!("attn scale: {}", e))?;

            // Causal mask
            let attn_weights = if seq_len > 1 {
                self.apply_causal_mask(&attn_weights, seq_len)?
            } else {
                attn_weights
            };

            let attn_weights = ops::softmax(&attn_weights, &[-1], None)
                .map_err(|e| anyhow::anyhow!("softmax: {}", e))?;

            let attn_output = attn_weights
                .matmul(&v)
                .map_err(|e| anyhow::anyhow!("attn @ v: {}", e))?;

            // Reshape back
            let attn_output = attn_output
                .transpose(&[0, 2, 1, 3])
                .map_err(|e| anyhow::anyhow!("attn transpose: {}", e))?;
            let attn_output = attn_output
                .reshape(&[-1, seq_len as i32, self.config.hidden_size as i32])
                .map_err(|e| anyhow::anyhow!("attn reshape: {}", e))?;

            // Output projection
            let attn_output = attn_output
                .matmul(&o_weight.t())
                .map_err(|e| anyhow::anyhow!("o_proj: {}", e))?;

            // Residual connection
            hidden =
                (&hidden + &attn_output).map_err(|e| anyhow::anyhow!("attn residual: {}", e))?;

            // MLP
            let ffn_norm_w = self
                .get_weight(&format!("{}.post_attention_layernorm.weight", prefix))?
                .clone();
            let normed = self.rms_norm(&hidden, &ffn_norm_w, self.config.rms_norm_eps)?;

            let gate_weight = self
                .get_weight(&format!("{}.mlp.gate_proj.weight", prefix))?
                .clone();
            let up_weight = self
                .get_weight(&format!("{}.mlp.up_proj.weight", prefix))?
                .clone();
            let down_weight = self
                .get_weight(&format!("{}.mlp.down_proj.weight", prefix))?
                .clone();

            let gate = normed
                .matmul(&gate_weight.t())
                .map_err(|e| anyhow::anyhow!("gate_proj: {}", e))?;
            let up = normed
                .matmul(&up_weight.t())
                .map_err(|e| anyhow::anyhow!("up_proj: {}", e))?;

            // SiLU activation on gate
            let gate_silu = ops::silu(&gate).map_err(|e| anyhow::anyhow!("silu: {}", e))?;
            let mlp_out = (gate_silu * up).map_err(|e| anyhow::anyhow!("gate * up: {}", e))?;
            let mlp_out = mlp_out
                .matmul(&down_weight.t())
                .map_err(|e| anyhow::anyhow!("down_proj: {}", e))?;

            // Residual
            hidden = (&hidden + &mlp_out).map_err(|e| anyhow::anyhow!("mlp residual: {}", e))?;
        }

        // Final norm
        let final_norm_w = self.get_weight("model.norm.weight")?.clone();
        let hidden = self.rms_norm(&hidden, &final_norm_w, self.config.rms_norm_eps)?;

        // Get last token hidden state
        let last_idx = seq_len - 1;
        let x_last = hidden.index((.., last_idx as i32..last_idx as i32 + 1, ..));

        // LM head (logits)
        let lm_head_weight = self
            .weights
            .get("lm_head.weight")
            .or_else(|| self.weights.get("model.embed_tokens.weight")) // weight tying
            .ok_or_else(|| anyhow::anyhow!("lm_head.weight not found"))?;

        let logits = x_last
            .matmul(&lm_head_weight.t())
            .map_err(|e| anyhow::anyhow!("lm_head: {}", e))?;

        Ok((
            logits
                .squeeze_axes(&[1])
                .map_err(|e| anyhow::anyhow!("squeeze: {}", e))?,
            x_last
                .squeeze_axes(&[1])
                .map_err(|e| anyhow::anyhow!("squeeze: {}", e))?,
        ))
    }

    fn apply_rope(&self, x: &Array, index_pos: usize, head_dim: usize) -> Result<Array> {
        let seq_len = x.shape()[2] as usize;

        // Get rope embeddings for this position range
        let cos = self
            .cos_cache
            .index((index_pos as i32..index_pos as i32 + seq_len as i32, ..));
        let sin = self
            .sin_cache
            .index((index_pos as i32..index_pos as i32 + seq_len as i32, ..));

        // Split x into two halves
        let half = head_dim / 2;
        let x1 = x.index((.., .., .., ..half as i32));
        let x2 = x.index((.., .., .., half as i32..));

        // Apply rotation
        let cos = cos
            .reshape(&[1, 1, seq_len as i32, half as i32])
            .map_err(|e| anyhow::anyhow!("cos reshape: {}", e))?;
        let sin = sin
            .reshape(&[1, 1, seq_len as i32, half as i32])
            .map_err(|e| anyhow::anyhow!("sin reshape: {}", e))?;

        let rotated_x1 =
            (&x1 * &cos - &x2 * &sin).map_err(|e| anyhow::anyhow!("rope x1: {}", e))?;
        let rotated_x2 =
            (&x1 * &sin + &x2 * &cos).map_err(|e| anyhow::anyhow!("rope x2: {}", e))?;

        ops::concatenate(&[&rotated_x1, &rotated_x2], -1)
            .map_err(|e| anyhow::anyhow!("rope concat: {}", e).into())
    }

    fn repeat_kv(&self, x: &Array, n_rep: usize) -> Result<Array> {
        if n_rep == 1 {
            return Ok(x.clone());
        }
        let (b, n_kv, s, d) = (
            x.shape()[0] as usize,
            x.shape()[1] as usize,
            x.shape()[2] as usize,
            x.shape()[3] as usize,
        );
        // Expand and reshape: [b, n_kv, 1, s, d] -> [b, n_kv, n_rep, s, d] -> [b, n_kv*n_rep, s, d]
        let expanded = x
            .reshape(&[b as i32, n_kv as i32, 1, s as i32, d as i32])
            .map_err(|e| anyhow::anyhow!("repeat_kv reshape1: {}", e))?;
        let repeated = ops::broadcast_to(
            &expanded,
            &[b as i32, n_kv as i32, n_rep as i32, s as i32, d as i32],
        )
        .map_err(|e| anyhow::anyhow!("repeat_kv broadcast: {}", e))?;
        repeated
            .reshape(&[b as i32, (n_kv * n_rep) as i32, s as i32, d as i32])
            .map_err(|e| anyhow::anyhow!("repeat_kv reshape2: {}", e).into())
    }

    fn apply_causal_mask(&self, attn_weights: &Array, seq_len: usize) -> Result<Array> {
        // Create upper triangular mask with -inf
        let mask_data: Vec<f32> = (0..seq_len)
            .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Array::from_slice(&mask_data, &[1, 1, seq_len as i32, seq_len as i32]);
        (attn_weights + mask).map_err(|e| anyhow::anyhow!("causal mask: {}", e).into())
    }

    /// Clear KV cache (for new generation)
    pub fn clear_cache(&mut self) {
        self.kv_cache = vec![None; self.config.num_hidden_layers];
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }
}

// =============================================================================
// MODEL LOADING WITH HF HUB
// =============================================================================

/// Download and load a Qwen3 model from HuggingFace using MLX.
/// Returns the MLX model and a tokenizer.
pub fn load_mlx_model(model_path: &str) -> Result<(MlxQwen3Model, Tokenizer)> {
    let path = std::path::PathBuf::from(model_path);
    // Prevent path traversal attacks by rejecting paths containing '..'
    if path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err(anyhow::anyhow!("Invalid input: {}", path.display()));
    }

    if path.is_dir() {
        // Local directory with safetensors
        println!(" [MLX] Loading from local directory: {:?}", path);
        let model = MlxQwen3Model::load(&path)?;

        // Find tokenizer
        let tokenizer_path = path.join("tokenizer.json");
        let tokenizer = if tokenizer_path.exists() {
            Tokenizer::from_file(&tokenizer_path).map_err(|e| anyhow::anyhow!(e))?
        } else {
            anyhow::bail!("tokenizer.json not found in {:?}", path);
        };

        Ok((model, tokenizer))
    } else if path.extension().map(|e| e == "gguf").unwrap_or(false) {
        // GGUF file - try to find MLX-converted version or download one
        let parent = path.parent().unwrap_or(Path::new("."));
        let model_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");

        // Check if there's an MLX directory alongside the GGUF
        let mlx_dir = parent.join(format!("{}-mlx", model_name));
        if mlx_dir.exists() {
            return load_mlx_model(mlx_dir.to_str().unwrap());
        }

        // Download MLX-converted version from HuggingFace
        println!(" [MLX] GGUF detected. Downloading MLX-format model from HuggingFace...");
        let repo_id = "mlx-community/Qwen3-Coder-Next-6bit";
        download_and_load_hf_model(repo_id, parent)
    } else {
        anyhow::bail!("Unsupported model format: {:?}", path);
    }
}

/// Download a model from HuggingFace and load it
fn download_and_load_hf_model(
    repo_id: &str,
    cache_dir: &Path,
) -> Result<(MlxQwen3Model, Tokenizer)> {
    use hf_hub::{api::sync::Api, Repo, RepoType};

    let api = Api::new()?;
    let repo = api.repo(Repo::new(repo_id.to_string(), RepoType::Model));

    println!(" [MLX] Downloading from HuggingFace: {}", repo_id);

    // Download essential files
    let config_path = repo.get("config.json")?;
    let tokenizer_path = repo.get("tokenizer.json")?;

    // Try single file first, then sharded
    let model_dir = config_path.parent().unwrap();

    // Try to download model.safetensors
    match repo.get("model.safetensors") {
        Ok(_) => {
            println!(" [MLX] Downloaded model.safetensors");
        }
        Err(_) => {
            // Try sharded format
            println!(" [MLX] Single file not found, trying sharded format...");
            if let Ok(index_path) = repo.get("model.safetensors.index.json") {
                let index: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&index_path)?)?;
                if let Some(weight_map) = index.get("weight_map").and_then(|v| v.as_object()) {
                    let mut shard_files: Vec<String> = weight_map
                        .values()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect();
                    shard_files.sort();
                    shard_files.dedup();

                    for shard_file in &shard_files {
                        println!(" [MLX] Downloading shard: {}", shard_file);
                        repo.get(shard_file)?;
                    }
                }
            } else {
                anyhow::bail!("Could not find model weights in repo {}", repo_id);
            }
        }
    }

    let model = MlxQwen3Model::load(model_dir)?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|e| anyhow::anyhow!(e))?;

    Ok((model, tokenizer))
}
