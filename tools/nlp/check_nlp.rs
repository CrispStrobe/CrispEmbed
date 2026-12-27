use crispembed::{CrispNLP, NlpOptions};

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let v3 = std::env::args().nth(2).as_deref() == Some("--v3");
    let mut count = 0;
    for file in std::fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        if !name.ends_with(".gguf") || !name.contains(if v3 { "_v3_" } else { "_v2_" }) {
            continue;
        }
        let lang = name.split('_').next().unwrap();
        let mut model = CrispNLP::for_language(
            lang,
            NlpOptions {
                model: path.to_str().unwrap(),
                ..Default::default()
            },
            1,
        )
        .unwrap();
        let text = match lang {
            "ar" => "سافر أحمد.",
            "he" => "הכנסת דנה בהצעה.",
            "la" => "Mārcus librum legit.",
            "fa" => "کتاب را می‌خوانم.",
            "grc" => "Ὁ παῖς γράφει.",
            _ => panic!("unexpected language"),
        };
        let json = model.process(text).unwrap();
        assert_eq!(json.matches("\"dep\":\"root\"").count(), 1);
        assert!(model.process("a\0b").is_err());
        count += 1;
    }
    assert_eq!(count, if v3 { 6 } else { 60 });
    println!("Rust passed {count}");
}
