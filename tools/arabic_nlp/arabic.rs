use crispembed::{Arabic, ArabicOptions};

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let mut model = Arabic::new(
        ArabicOptions {
            model: &path,
            ..Default::default()
        },
        1,
    )
    .unwrap();
    let document = model.process("سافر أحمد إلى القاهرة.").unwrap();
    assert!(document.contains("\"pos\":\"VERB\""));
    assert!(model.process("a\0b").is_err());
    println!("Rust ABI passed");
}
