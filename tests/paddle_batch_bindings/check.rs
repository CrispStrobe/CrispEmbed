use crispembed::paddle_batch::{PaddleBatch, PaddleStatus};

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let mut batch = PaddleBatch::new(&path, 1, 2).unwrap();
    assert!(batch.backend().is_some());
    let mut pixels = vec![0; 56 * 56 * 3];
    assert!(batch.submit(&pixels[..10], 56, 56, 3, "OCR:", 4).is_err());
    let a = batch.submit(&pixels, 56, 56, 3, "OCR:", 2).unwrap();
    pixels.fill(255);
    let b = batch.submit(&pixels, 56, 56, 3, "OCR:", 8).unwrap();
    let stop = batch.submit(&pixels, 56, 56, 3, "OCR:", 4).unwrap();
    let short = batch.submit(&pixels, 56, 56, 3, "OCR:", 1).unwrap();
    assert!(a.output().is_none());
    std::thread::scope(|s| {
        s.spawn(|| assert!(stop.cancel()));
    });
    assert!(batch.step().unwrap());
    assert!(!batch.step().unwrap());
    assert_eq!(batch.stats().peak_width, 2);
    assert_eq!(batch.stats().peak_prefill_width, 2);
    assert_eq!(batch.stats().shared_steps, 1);
    let pending = batch.submit(&pixels, 56, 56, 3, "OCR:", 4).unwrap();
    drop(batch);
    assert_eq!(pending.status(), PaddleStatus::Cancelled);
    assert_eq!(stop.status(), PaddleStatus::Cancelled);
    assert!(stop.output().is_none());
    assert!(!a.cancel());
    let output = a.output().unwrap();
    drop(a);
    assert_eq!(output.text, "A");
    assert_eq!(output.status, PaddleStatus::Eos);
    assert_eq!(output.tokens, vec![3, 2]);
    assert_eq!(output.terminal_token, Some(2));
    assert_ne!(output.confidences, b.output().unwrap().confidences);
    let capped = short.output().unwrap();
    assert_eq!(capped.status, PaddleStatus::Limit);
    assert_eq!(capped.terminal_token, None);
    assert_eq!(capped.tokens, vec![3]);
    println!("Rust Paddle batch lifecycle passed");
}
