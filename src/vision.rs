use candle_core::{Result, Tensor};
use candle_nn::{Embedding, Linear, Module, VarBuilder, embedding, linear};

pub struct VisualPatchEncoder {
    patch_size: usize,
    num_patches: usize,
    patch_projection: Linear,
    patch_pos_embedding: Embedding,
}

impl VisualPatchEncoder {
    pub fn new(
        img_size: usize,
        patch_size: usize,
        embed_dim: usize,
        vb: VarBuilder<'_>,
    ) -> Result<Self> {
        let num_patches = (img_size / patch_size) * (img_size / patch_size);
        let flat_patch_dim = patch_size * patch_size; // Assuming 1-channel grayscale
        
        // Linear mapping from raw pixel space to model embedding space
        let patch_projection = linear(flat_patch_dim, embed_dim, vb.pp("patch_proj"))?;
        // Spatial coordinate embeddings
        let patch_pos_embedding = embedding(num_patches, embed_dim, vb.pp("patch_pos"))?;

        Ok(Self {
            patch_size,
            num_patches,
            patch_projection,
            patch_pos_embedding,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, channels, h, w) = x.dims4()?;
        let p = self.patch_size;
        let hp = h / p;
        let wp = w / p;

        // Step 1: Deconstruct 2D canvas into grid of isolated patches
        // [B, C, H, W] -> [B, C, H/P, P, W/P, P]
        let x = x.reshape((b, channels, hp, p, wp, p))?;
        
        // Step 2: Re-order dimensions to group spatial sequences
        // [B, H/P, W/P, P, P, C]
        let x = x.permute((0, 2, 4, 3, 5, 1))?;
        
        // Step 3: Flatten spatial dimensions into a unified sequence length
        // Resulting shape: [B, Num_Patches, P*P*C]
        let x = x.reshape((b, self.num_patches, p * p * channels))?.contiguous()?;

        // Step 4: Map dense pixel vectors into semantic embedding dimensions
        let patch_tokens = self.patch_projection.forward(&x)?;

        // Step 5: Generate and add spatial coordinates
        let pos_ids = Tensor::arange(0u32, self.num_patches as u32, x.device())?
            .unsqueeze(0)?
            .repeat((b, 1))?;
        let pos_tokens = self.patch_pos_embedding.forward(&pos_ids)?;

        // Return combined representations. No identity shortcuts here!
        patch_tokens.broadcast_add(&pos_tokens)
    }
}
