# linml (Rust)

Safe Rust bindings for `liblinml`, the C ABI of [LinML](https://github.com/mesalimllc/LinML) —
the same provider-selection, fallback and artifact-cached inference pipeline as `linml run`.

## Getting liblinml

The crate links against `liblinml.so` at build time. Point the build at it:

```bash
# from a repository checkout, after `dotnet publish src/LinML.Native -c Release -r linux-x64`
export LINML_NATIVE_LIB_DIR=$PWD/artifacts/native/linux-x64
```

or install `liblinml.so` into a standard linker path. Release tarballs
(`linml-native-<version>-linux-x64.tar.gz`) and the Python wheel both ship it, along with
`libonnxruntime.so` (which `liblinml.so` locates via its `$ORIGIN` rpath).

## Example

```rust
use linml::{Session, SessionOptions, Tensor};

let session = Session::new(
    "model.onnx",
    &SessionOptions::default().provider("cuda").require_provider(),
)?;
let out = session.run(&[Tensor::new("x", "float32", vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])?;
println!("provider: {}, outputs: {} tensors", out.selected_provider, out.outputs.len());
```

See `tests/native.rs` for a complete example. GPU execution providers need the matching
provider libraries installed, exactly as for the CLI; the Rust binding itself is CPU-first.
