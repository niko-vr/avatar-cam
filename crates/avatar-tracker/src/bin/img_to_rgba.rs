//! Convert an image (JPEG/PNG) to raw RGBA and print its dimensions.
//!
//! usage: img_to_rgba <input> <output.rgba>

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: img_to_rgba <input> <output.rgba>");
        std::process::exit(2);
    }
    let img = image::open(&args[1])?.to_rgba8();
    let (w, h) = img.dimensions();
    std::fs::write(&args[2], img.as_raw())?;
    println!("{w} {h}");
    Ok(())
}
