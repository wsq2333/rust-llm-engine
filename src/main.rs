use std::process::ExitCode;
fn main() -> ExitCode {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => (),
        [scenario] if scenario == "abc" => (),
        _ => {
            eprintln!("Usage: replay [abc]");
            return ExitCode::from(2);
        }
    }
    match rust_llm_engine::replay::abc() {
        Ok(trace) => {
            println!("{trace}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Replay failed: {error:?}");
            ExitCode::FAILURE
        }
    }
}
