use std::{env, path::PathBuf};

// Locate liblinml.so: $LINML_NATIVE_LIB_DIR, else the in-repo build output.
fn main() {
    let dir = env::var("LINML_NATIVE_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/native/linux-x64")
        });

    println!("cargo:rustc-link-search=native={}", dir.display());
    // Lets this crate's own tests find the library without LD_LIBRARY_PATH. Cargo does
    // not pass this on to dependent executables (see README.md).
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    println!("cargo:rustc-link-lib=dylib=linml");
    println!("cargo:rerun-if-env-changed=LINML_NATIVE_LIB_DIR");

    if !dir.join("liblinml.so").exists() {
        println!(
            "cargo:warning=liblinml.so not found in {}. Build it with `dotnet publish src/LinML.Native -c Release -r linux-x64` and set LINML_NATIVE_LIB_DIR, or fetch the linml-native release tarball.",
            dir.display()
        );
    }
}
