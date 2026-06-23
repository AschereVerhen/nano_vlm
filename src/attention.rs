use candle_core::{Device, Result, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, linear, ops, rms_norm};

pub struct CausalSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    pub fn new(embed_dim: usize, n_heads: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let head_dim = embed_dim / n_heads;
        Ok(Self {
            q_proj: linear(embed_dim, embed_dim, vb.pp("q"))?,
            k_proj: linear(embed_dim, embed_dim, vb.pp("k"))?,
            v_proj: linear(embed_dim, embed_dim, vb.pp("v"))?,
            out_proj: linear(embed_dim, embed_dim, vb.pp("o"))?,
            n_heads,
            head_dim,
        })
    }

    fn generate_causal_mask(seq_len: usize, device: &Device) -> Result<Tensor> {
        let mut mask = vec![0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(mask, (1, 1, seq_len, seq_len), device)
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t_seq, c) = x.dims3()?;

        // Project and permute into Multi-Head format: [B, H, T, Head_Dim]
        let q = self.q_proj.forward(x)?
            .reshape((b, t_seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?.contiguous()?;
        let k = self.k_proj.forward(x)?
            .reshape((b, t_seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?.contiguous()?;
        let v = self.v_proj.forward(x)?
            .reshape((b, t_seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?.contiguous()?;

        // Scaled dot-product
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let k_t = k.transpose(2, 3)?;
        let scores = (q.matmul(&k_t)? * scale)?;

        // Apply Autoregressive Mask
        let mask = Self::generate_causal_mask(t_seq, x.device())?;
        let masked_scores = scores.broadcast_add(&mask)?;

        // Attention weights and context aggregation
        let attn = ops::softmax(&masked_scores, candle_core::D::Minus1)?;
        let ctx = attn.matmul(&v)?;

        // Re-align memory back to [B, T, C]
        let flat_ctx = ctx.permute((0, 2, 1, 3))?.reshape((b, t_seq, c))?.contiguous()?;
        self.out_proj.forward(&flat_ctx)
    }
}

pub struct ModalityCrossAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    visual_norm: RmsNorm,
    n_heads: usize,
    head_dim: usize,
}

impl ModalityCrossAttention {
    pub fn new(embed_dim: usize, n_heads: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let head_dim = embed_dim / n_heads;
        Ok(Self {
            q_proj: linear(embed_dim, embed_dim, vb.pp("q"))?,
            k_proj: linear(embed_dim, embed_dim, vb.pp("k"))?,
            v_proj: linear(embed_dim, embed_dim, vb.pp("v"))?,
            out_proj: linear(embed_dim, embed_dim, vb.pp("o"))?,
            visual_norm: rms_norm(embed_dim, 1e-5, vb.pp("visual_norm"))?,
            n_heads,
            head_dim,
        })
    }

    pub fn forward(&self, text_states: &Tensor, visual_states: &Tensor) -> Result<Tensor> {
        let (b, t_seq, c) = text_states.dims3()?;
        
        // CRITICAL STABILIZATION: Normalize visual features to prevent softmax variance explosion
        let norm_visual = self.visual_norm.forward(visual_states)?;
        let (_, v_seq, _) = norm_visual.dims3()?;

        // Query derived from Text
        let q = self.q_proj.forward(text_states)?
            .reshape((b, t_seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?.contiguous()?;

        // Keys and Values derived from Vision
        let k = self.k_proj.forward(&norm_visual)?
            .reshape((b, v_seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?.contiguous()?;
        let v = self.v_proj.forward(&norm_visual)?
            .reshape((b, v_seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3))?.contiguous()?;

        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let k_t = k.transpose(2, 3)?;
        let scores = (q.matmul(&k_t)? * scale)?;

        // NO CAUSAL MASK IN CROSS-ATTENTION
        let attn = ops::softmax(&scores, candle_core::D::Minus1)?;
        let ctx = attn.matmul(&v)?;

        let flat_ctx = ctx.permute((0, 2, 1, 3))?.reshape((b, t_seq, c))?.contiguous()?;
        
        // Strict linear projection. NO bypass shortcut additions!
        self.out_proj.forward(&flat_ctx)
    }
}
