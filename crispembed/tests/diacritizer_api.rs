// The diacritizer on a tiny random model from tests/diacritizer_fixture.h.

use crispembed::Diacritizer;

const HEADER: &str = include_str!("../../tests/diacritizer_fixture.h");

fn between<'a>(from: &str, to: &str) -> &'a str {
    let start = HEADER.find(from).expect(from) + from.len();
    &HEADER[start..start + HEADER[start..].find(to).unwrap()]
}

/// A C string with three-digit octal escapes.
fn text(name: &str) -> String {
    let mut raw = between(&format!("{name}[] = \""), "\";").bytes();
    let mut out = Vec::new();
    while let Some(b) = raw.next() {
        out.push(if b == b'\\' {
            (0..3).fold(0, |n, _| n * 8 + (raw.next().unwrap() - b'0'))
        } else {
            b
        });
    }
    String::from_utf8(out).unwrap()
}

#[test]
fn restores_marks_and_keeps_the_letters() {
    let model: Vec<u8> = between("lstm_model[] = {", "}")
        .split(',')
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    let path = std::env::temp_dir().join(format!("diacritizer-{}.gguf", std::process::id()));
    std::fs::write(&path, model).unwrap();
    let opened = Diacritizer::new(path.to_str().unwrap(), 1);
    std::fs::remove_file(&path).unwrap();
    let mut marks = opened.unwrap();

    let input = text("lstm_text");
    let result = marks.restore(&input, false).unwrap();
    assert_eq!(result.text, text("lstm_marked"));
    assert!(!result.letters.is_empty() && !marks.language().is_empty());
    let mut bare = result.text.clone();
    for l in result.letters.iter().rev() {
        let old = &input[l.input.clone()];
        assert!(result.text[l.output.clone()].starts_with(old) || l.added > 0);
        bare.replace_range(l.output.clone(), old);
    }
    assert_eq!(bare, input);
    let kept = marks.restore("a\u{323}b cab", true).unwrap().text;
    assert!(kept.starts_with("a\u{323}b "));
    assert_eq!(marks.restore("", false).unwrap().text, "");

    let read = marks.read_words(&input, false, 2.0, 2).unwrap();
    assert_eq!(read.text, text("lstm_marked"));
    assert_eq!(
        read.words.len(),
        input
            .split(|c: char| !c.is_alphabetic() && c != '\u{200d}')
            .filter(|w| w.contains(['a', 'b', 'c']))
            .count()
    );
    for w in &read.words {
        assert_eq!(w.text, read.text[w.output.clone()]);
        assert!(input[w.input.clone()].contains(['a', 'b', 'c']));
        assert!(w.certainty > 0.0 && w.certainty <= 1.0);
        assert!(!w.readings.is_empty() && w.readings.len() <= 2 && !w.readings.contains(&w.text));
    }
    let sure = marks.read_words(&input, false, 0.0, 2).unwrap();
    assert!(sure.words.iter().all(|w| w.readings.is_empty()));
    assert!(marks
        .read_words("", false, 0.8, 2)
        .unwrap()
        .words
        .is_empty());
    assert!(Diacritizer::new("missing.gguf", 1).is_err());
}
