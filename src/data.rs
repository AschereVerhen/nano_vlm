use candle_core::{Device, Result, Tensor};
use image::ImageReader;
use std::path::Path;

pub fn load_png_to_tensor<P: AsRef<Path>>(path: P, device: &Device) -> Result<Tensor> {
    let img = ImageReader::open(path)
        .map_err(candle_core::Error::wrap)?
        .decode()
        .map_err(candle_core::Error::wrap)?
        .resize(64, 64, image::imageops::FilterType::Lanczos3);

    let img = img.to_luma8();

    let (w, h) = img.dimensions();

    let mut pixels = Vec::with_capacity((w * h) as usize);

    for pixel in img.pixels() {
        let value = pixel[0] as f32 / 255.0;

        // black text = 1.0
        // white background = 0.0
        pixels.push(1.0 - value);
    }

    Tensor::from_vec(pixels, (1, 1, h as usize, w as usize), device)
}
