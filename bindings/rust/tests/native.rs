//! Integration tests against the real liblinml. Skip silently when the library
//! is not present (e.g. building on a host without it) — CI always provides it.

use std::path::PathBuf;

use linml::{Session, SessionOptions, Tensor};

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/model.onnx")
}

#[test]
fn version_is_reported() {
    assert!(linml::version().starts_with("linml/"));
}

#[test]
fn cpu_inference_matches_fixture() {
    if !model_path().exists() {
        eprintln!("skipping: fixture not found");
        return;
    }
    let session = Session::new(
        model_path(),
        &SessionOptions::default().provider("cpu").require_provider(),
    )
    .expect("create session");
    assert_eq!(session.provider().unwrap(), "CPUExecutionProvider");

    let input = Tensor::new(
        "x",
        "float32",
        vec![3, 2],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    let result = session.run(&[input]).expect("run inference");
    assert_eq!(result.outputs.len(), 1);
    assert_eq!(
        result.outputs[0].data,
        vec![11.0, 22.0, 13.0, 24.0, 15.0, 26.0]
    );
    assert_eq!(result.selected_provider, "CPUExecutionProvider");
}

#[test]
fn invalid_provider_fails() {
    if !model_path().exists() {
        return;
    }
    let err = Session::new(
        model_path(),
        &SessionOptions::default().provider("not-a-provider"),
    )
    .expect_err("bogus provider must fail");
    let msg = err.to_string();
    assert!(msg.contains("not-a-provider"), "unexpected error: {msg}");
}
