use candle_core::{Device, Result, Tensor};
use candle_nn::{Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear, rms_norm};

use crate::{
    tokenizer::CharacterTokenizer, transformer::VLMDecoderBlock, vision::VisualPatchEncoder,
};

pub struct NanoVLM {
    visual_encoder: VisualPatchEncoder,
    text_embeddings: Embedding,
    text_pos_embeddings: Embedding,
    blocks: Vec<VLMDecoderBlock>,
    final_norm: RmsNorm,
    lm_head: Linear,
    max_seq_len: usize,
}

impl NanoVLM {
    pub fn new(
        vocab_size: usize,
        max_seq_len: usize,
        embed_dim: usize,
        n_layers: usize,
        n_heads: usize,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        let visual_encoder = VisualPatchEncoder::new(64, 8, embed_dim, vb.pp("vision"))?;
        let text_embeddings = embedding(vocab_size, embed_dim, vb.pp("text_emb"))?;
        let text_pos_embeddings = embedding(max_seq_len, embed_dim, vb.pp("pos_emb"))?;
        let final_norm = rms_norm(embed_dim, 1e-5, vb.pp("final_norm"))?;
        let lm_head = linear(embed_dim, vocab_size, vb.pp("lm_head"))?;

        let ff_dim = embed_dim * 4;
        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            blocks.push(VLMDecoderBlock::new(
                embed_dim,
                n_heads,
                ff_dim,
                vb.pp(format!("block_{i}")),
            )?);
        }

        Ok(Self {
            visual_encoder,
            text_embeddings,
            text_pos_embeddings,
            blocks,
            final_norm,
            lm_head,
            max_seq_len,
        })
    }

    pub fn forward(&self, images: &Tensor, text_ids: &Tensor) -> Result<Tensor> {
        let (b, t_seq) = text_ids.dims2()?;

        // Process visual data
        let visual_features = self.visual_encoder.forward(images)?;

        // Process text data
        let token_features = self.text_embeddings.forward(text_ids)?;
        let valid_seq_len = t_seq.min(self.max_seq_len);

        let pos_ids = Tensor::arange(0u32, valid_seq_len as u32, text_ids.device())?
            .unsqueeze(0)?
            .repeat((b, 1))?;
        let pos_features = self.text_pos_embeddings.forward(&pos_ids)?;

        // Truncate text embeddings if they exceed context window bounds
        let mut x = token_features.narrow(1, 0, valid_seq_len)?;
        x = (x + pos_features)?;

        // Iterate sequentially through Transformer Decoder blocks
        for block in &self.blocks {
            x = block.forward(&x, &visual_features)?;
        }

        // Final normalization and projection to vocabulary distribution
        let x = self.final_norm.forward(&x)?;
        self.lm_head.forward(&x)
    }

    pub fn generate(
        &self,
        image: &Tensor,
        tokenizer: &CharacterTokenizer,
        max_new_tokens: usize,
        device: &Device,
    ) -> Result<String> {
        // Initialize decoding sequence with strict BOS delimiter
        let mut sequence = vec![tokenizer.bos()];

        for _ in 0..max_new_tokens {
            // Reconstruct input tensor from expanding history
            let input_ids = Tensor::new(sequence.as_slice(), device)?.unsqueeze(0)?;
            let logits = self.forward(image, &input_ids)?;
            let (_, seq_len, _) = logits.dims3()?;

            // Slice the logits to isolate the prediction for the final token step
            let last_token_logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(1)?;

            // Execute Greedy Decoding (Argmax)
            let next_id = last_token_logits
                .argmax(candle_core::D::Minus1)?
                .squeeze(0)?
                .to_scalar::<u32>()?;

            sequence.push(next_id);

            // Terminate generation precisely on structural EOS match
            if next_id == tokenizer.eos() {
                break;
            }
        }

        Ok(tokenizer.decode(&sequence))
    }
}
