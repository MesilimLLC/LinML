// Package linml provides Go bindings for liblinml, the in-process inference
// library powering LinML (https://github.com/mesalimllc/LinML). It is a thin
// cgo wrapper over the C ABI in bindings/native/linml.h.
//
// liblinml.so is required at build and run time. Obtain it from a release
// asset (linml-native-<version>-linux-x64.tar.gz), from the linml Python
// wheel (linml/_native/liblinml.so), or build it from source with
// `dotnet publish src/LinML.Native -c Release -r linux-x64 -o artifacts/native/linux-x64`.
//
// Linking: the package links with `-llinml`. Make the library visible to the
// linker and the loader, e.g.
//
//	export CGO_CFLAGS="-I/path/to/dir/with/linml.h"
//	export CGO_LDFLAGS="-L/path/to/dir/with/liblinml.so -Wl,-rpath,/path/to/dir/with/liblinml.so"
//
// or install liblinml.so into a standard location such as /usr/local/lib and
// run ldconfig. At runtime, libonnxruntime.so must sit next to liblinml.so
// (the release tarball and the wheel both arrange this) or be resolvable via
// the usual loader search path.
package linml
