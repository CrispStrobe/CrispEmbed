//! Align the words of a sentence with the words of its translation.
//!
//! Run:
//!   cargo run -p crispembed --example word_align -- <gguf-path> "das ist gut" "this is good"

use crispembed::{CrispEmbed, WordAlignOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, src, tgt] = args.as_slice() else {
        return Err("usage: word_align <gguf-path> <source words> <target words>".into());
    };
    let src: Vec<&str> = src.split_whitespace().collect();
    let tgt: Vec<&str> = tgt.split_whitespace().collect();

    let mut model = CrispEmbed::new(model, 4)?;
    for link in model.align_words(&src, &tgt, &WordAlignOptions::default())? {
        println!("{}\t{}\t{:.4}", src[link.src], tgt[link.tgt], link.score);
    }
    Ok(())
}
