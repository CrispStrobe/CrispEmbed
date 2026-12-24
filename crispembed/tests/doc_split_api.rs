// Model-free contract for document splitting. Uses a hand-written two-tree
// model: "Page 1 of N" starts a document, dark pages add probability.

use crispembed::*;
use std::path::PathBuf;

struct Toy(PathBuf);
impl Drop for Toy {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn toy(name: &str) -> Toy {
    let path = std::env::temp_dir().join(format!("crispembed-{name}-{}.json", std::process::id()));
    let tree = |feature: i32, low: f64, high: f64| {
        format!(
            r#"{{"feature":[{feature},-1,-1],"threshold":[0.5,0,0],"missing_left":[1,0,0],"left":[1,-1,-1],"right":[2,-1,-1],"value":[0,{low},{high}]}}"#
        )
    };
    let json = format!(
        r#"{{"format":"pagecleave-trees-2","n_features":401,"baseline":0.0,"decision_cut":0.48,"trees":[{},{}]}}"#,
        tree(360, -3.0, 2.0),
        tree(334, 0.0, 0.5)
    );
    std::fs::write(&path, json).unwrap();
    Toy(path)
}

const TEXTS: [&str; 4] = [
    "a\nPage 1 of 2\nx",
    "a\nPage 2 of 2\ny",
    "b\nPage 1 of 2\nz",
    "b\nPage 2 of 2\nw",
];

fn spans(documents: &[SplitDocument]) -> Vec<(i32, i32)> {
    documents
        .iter()
        .map(|d| (d.first_page, d.last_page))
        .collect()
}

#[test]
fn splits_text_and_images() {
    let model = toy("split");
    let mut splitter = DocSplitter::new(model.0.to_str().unwrap()).unwrap();
    assert_eq!(splitter.default_cut(), 0.48);
    assert_eq!(
        spans(&splitter.split(&TEXTS, None, None).unwrap()),
        [(1, 2), (3, 4)]
    );

    let mut squares = Vec::new();
    for shade in [250u8, 250, 10, 250] {
        squares.extend(DocSplitter::prepare(&vec![shade; 255 * 330 * 3], 255, 330, 3).unwrap());
    }
    let documents = splitter.split(&TEXTS, Some(&squares), None).unwrap();
    assert_eq!(spans(&documents), [(1, 2), (3, 4)]);
    let want = 1.0 / (1.0 + (-2.5f64).exp());
    assert!((documents[1].start_probability - want).abs() < 1e-12);
    assert_eq!(splitter.probabilities().len(), 4);

    assert_eq!(
        spans(&splitter.split(&TEXTS, None, Some(1.0)).unwrap()),
        [(1, 4)]
    );
    assert!(splitter.split::<&str>(&[], None, None).unwrap().is_empty());
}

#[test]
fn rejects_bad_input() {
    let model = toy("reject");
    let mut splitter = DocSplitter::new(model.0.to_str().unwrap()).unwrap();
    assert!(splitter.split(&TEXTS, None, Some(1.5)).is_err());
    assert!(splitter.split(&TEXTS, None, Some(f64::NAN)).is_err());
    assert!(splitter.split(&TEXTS, Some(&[0u8; 10]), None).is_err());
    assert!(DocSplitter::prepare(&[0; 5], 2, 2, 1).is_err());
    assert!(DocSplitter::prepare_file("/nonexistent/page.png").is_err());
    assert!(DocSplitter::new_with_download("/nonexistent/model.json", Some(false)).is_err());
}
