pub mod attention;
pub mod data;
pub mod model;
pub mod tokenizer;
pub mod transformer;
pub mod vision;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap, loss};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use std::path::{Path, PathBuf};

use data::load_png_to_tensor;
use model::NanoVLM;
use tokenizer::CharacterTokenizer;

fn ingest_dataset_paths(directory: &str) -> Result<Vec<(PathBuf, String)>> {
    let mut data_manifest = Vec::new();
    let mut iterator = vec![format!("{}/1.png", directory)];
    for n in 2..=100 {
        iterator.push(format!("{}/{}.png", directory, n))
    }

    for entry in iterator {
        let file_path = PathBuf::from(entry);

        if file_path.extension().and_then(|s| s.to_str()) == Some("png") {
            let identifier = file_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("0");
            let canonical_number: u32 = identifier.parse().unwrap_or(0);

            // Format ground-truth target sequence exactly
            let canonical_target = format!("<{}>", canonical_number);
            data_manifest.push((file_path, canonical_target));
        }
    }
    Ok(data_manifest)
}

fn main() -> Result<()> {
    let device = Device::new_cuda(0)?;
    let tokenizer = CharacterTokenizer::new();
    let checkpoint_file = "nanovlm_v2.safetensors";

    println!("=== Bootstrapping VLM Architecture (V2) ===");

    // Variable Maps handle gradient tracking state for the network
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

    // Hyperparameters: Vocab (13), Max Seq (64), Embed Dim (256), Layers (4), Heads (8)
    let model = NanoVLM::new(tokenizer.vocab_size, 64, 256, 4, 8, vb)?;

    if Path::new(checkpoint_file).exists() {
        println!("Restoring parameters from: {}", checkpoint_file);
        varmap.load(checkpoint_file)?;
    }

    // Stable AdamW configuration. Weight decay prevents spatial embedding scale explosions.
    let opt_config = ParamsAdamW {
        lr: 3e-4,
        weight_decay: 0.01,
        ..Default::default()
    };
    let mut optimizer = AdamW::new(varmap.all_vars(), opt_config)?;

    let target_dir = "./images/";
    let full_manifest = ingest_dataset_paths(target_dir)?;

    if full_manifest.is_empty() {
        println!("Pipeline halted: Target directory empty.");
        return Ok(());
    }

    let subset_bound = full_manifest.len().min(1000);
    let training_dataset = &full_manifest[0..subset_bound];
    println!(
        "Compilation successful. Found {} training targets.",
        training_dataset.len()
    );

    if !Path::new(checkpoint_file).exists() {
        println!("Executing Parallel Tensor Pre-loading...");

        let tensor_dataset: Result<Vec<(Tensor, String)>> = training_dataset
            .par_iter()
            .map(|(path, text)| Ok((load_png_to_tensor(path, &device)?, text.clone())))
            .collect();
        let tensor_dataset = tensor_dataset?;

        println!("Starting Optimization Loop...");
        for epoch in 1..=1000 {
            let mut epoch_loss_accumulator = 0.0f32;
            let mut valid_step_count = 0;

            for (visual_tensor, target_string) in &tensor_dataset {
                if epoch == 1 {
                    println!("{target_string}");
                }
                let token_sequence = tokenizer.encode(target_string);
                if token_sequence.len() < 2 {
                    continue;
                }

                // Causal Sequence Shifting
                let inputs = &token_sequence[..token_sequence.len() - 1];
                let targets = &token_sequence[1..];

                let input_ids = Tensor::new(inputs, &device)?.unsqueeze(0)?;
                let target_ids = Tensor::new(targets, &device)?.unsqueeze(0)?;

                // Forward Propagation
                let raw_logits = model.forward(visual_tensor, &input_ids)?;
                let (batch, sequence_length, vocab_depth) = raw_logits.dims3()?;

                // Dimensional formatting for Categorical Cross Entropy comparison
                let logits_flat = raw_logits.reshape((batch * sequence_length, vocab_depth))?;
                let targets_flat = target_ids.reshape((batch * sequence_length,))?;

                // Loss Aggregation
                let loss = loss::cross_entropy(&logits_flat, &targets_flat)?;

                // Backpropagation
                optimizer.backward_step(&loss)?;

                epoch_loss_accumulator += loss.to_vec0::<f32>()?;
                valid_step_count += 1;
            }

            let statistical_mean_loss = epoch_loss_accumulator / valid_step_count as f32;
            println!(
                "Epoch {:03} | Mean CE Loss = {:.4}",
                epoch, statistical_mean_loss
            );
        }

        varmap.save(checkpoint_file)?;
        println!("State serialized and persisted successfully.");
    } else {
        println!("Skipping pipeline optimization; State already persisted.");
    }

    println!("\n=== Final Generative Validation Matrix ===");
    for validation_idx in ["17", "32", "53", "4", "55", "66", "47", "28", "89"] {
        let check_path = format!("./images/{}.png", validation_idx);
        if Path::new(&check_path).exists() {
            let val_img = load_png_to_tensor(&check_path, &device)?;
            let text_prediction = model.generate(&val_img, &tokenizer, 4, &device)?;
            println!(
                "Target {} -> Model Deduced: {}",
                validation_idx, text_prediction
            );
        }
    }
    Ok(())
}
