# linml (Go)

Go bindings for [LinML](https://github.com/mesalimllc/LinML)'s `liblinml.so` — the same
provider-selection, fallback and artifact-cached inference pipeline as the `linml` CLI,
callable in-process from Go.

## Getting `liblinml.so`

The package links with `-llinml` at build time and needs `libonnxruntime.so` next to it at
run time. Options:

1. Install the release tarball: download `linml-native-<version>-linux-x64.tar.gz` from the
   [releases page](https://github.com/mesalimllc/LinML/releases) and copy `liblinml.so` and
   `libonnxruntime.so` together into e.g. `/usr/local/lib/linml/`.
2. Or use the copy bundled in the Python wheel (`linml/_native/` after `pip download linml`).
3. Or build from source: `dotnet publish src/LinML.Native -c Release -r linux-x64 -o artifacts/native/linux-x64`
   (the header is `bindings/native/linml.h`).

Then point the toolchain at it (or drop both `.so` files in a standard linker path and
`ldconfig`):

```bash
export CGO_CFLAGS="-I/path/to/dir/with/linml.h"
export CGO_LDFLAGS="-L/path/to/dir/with/liblinml.so -Wl,-rpath,/path/to/dir/with/liblinml.so"
```

## Usage

```go
package main

import (
    "fmt"

    linml "github.com/mesalimllc/LinML/bindings/go"
)

func main() {
    sess, err := linml.NewSession("model.onnx", linml.WithProvider("cpu"), linml.WithRequireProvider())
    if err != nil { panic(err) }
    defer sess.Close()

    res, err := sess.Run([]linml.Tensor{{
        Name: "x", Type: "float32", Shape: []int{3, 2},
        Data: []float64{1, 2, 3, 4, 5, 6},
    }})
    if err != nil { panic(err) }
    fmt.Printf("provider=%s outputs=%v\n", res.SelectedProvider, res.Outputs)
}
```

`Session.RunJSON` passes a raw `linml run --inputs` document through and returns the raw
`linml run --json` response for callers that want full control.

## Notes

- A `Session` can be shared between goroutines, but its calls are serialized; use one
  `Session` per goroutine to run inference in parallel.
- GPU execution providers need the matching provider libraries installed, exactly as for
  the CLI (`linml-native` ships the CPU provider; CUDA/TensorRT need the vendor stack).
- `linml.h` lives at `bindings/native/linml.h` and documents the ABI — this package is a
  thin, allocation-light wrapper over it.
