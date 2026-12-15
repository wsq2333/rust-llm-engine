//! Emit only after every assertion in the named suite has succeeded.
pub fn emit(suite: &str, device: &str, snapshot: &str, cases: usize, tokens: usize, logits: usize) {
    let record = serde_json::json!({
        "run_id": std::env::var("M6_RUN_ID").ok(),
        "suite": suite,
        "device": device,
        "dtype": "f32",
        "snapshot": snapshot,
        "cases": cases,
        "tokens": tokens,
        "logits": logits,
    });
    println!("M6_EVIDENCE {record}");
}
