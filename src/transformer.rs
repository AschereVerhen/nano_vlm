use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, linear, ops, rms_norm};

use crate::attention::{CausalSelfAttention, ModalityCrossAttention};

pub struct VLMDecoderBlock {
    self_attn: CausalSelfAttention,
    cross_attn: ModalityCrossAttention,
    norm1: RmsNorm,
    norm2: RmsNorm,
    norm3: RmsNorm,
    ff1: Linear,
    ff2: Linear,
}

impl VLMDecoderBlock {
    pub fn new(
        embed_dim: usize,
        n_heads: usize,
        ff_dim: usize,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: CausalSelfAttention::new(embed_dim, n_heads, vb.pp("self_attn"))?,
            cross_attn: ModalityCrossAttention::new(embed_dim, n_heads, vb.pp("cross_attn"))?,
            norm1: rms_norm(embed_dim, 1e-5, vb.pp("ln1"))?,
            norm2: rms_norm(embed_dim, 1e-5, vb.pp("ln2"))?,
            norm3: rms_norm(embed_dim, 1e-5, vb.pp("ln3"))?,
            ff1: linear(embed_dim, ff_dim, vb.pp("ff1"))?,
            ff2: linear(ff_dim, embed_dim, vb.pp("ff2"))?,
        })
    }

    pub fn forward(&self, x: &Tensor, visual_features: &Tensor) -> Result<Tensor> {
        // 1. Text Contextualization
        let h1 = self.norm1.forward(x)?;
        let x = (x + self.self_attn.forward(&h1)?)?;

        // 2. Vision Grounding Fusion
        let h2 = self.norm2.forward(&x)?;
        let x = (x + self.cross_attn.forward(&h2, visual_features)?)?;

        // 3. Non-Linear Feature Extraction
        let h3 = self.norm3.forward(&x)?;
        let ffn_hidden = ops::silu(&self.ff1.forward(&h3)?)?;
        let ffn_out = self.ff2.forward(&ffn_hidden)?;

        x + ffn_out
    }
}
