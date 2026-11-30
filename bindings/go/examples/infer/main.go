// Command infer runs a model through liblinml and prints the raw JSON outputs.
//
// Usage:
//
//	CGO_LDFLAGS="-L/path/to/dir -Wl,-rpath,/path/to/dir" go run ./examples/infer model.onnx
package main

import (
	"fmt"
	"os"

	linml "github.com/mesalimllc/LinML/bindings/go"
)

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: infer <model.onnx>")
		os.Exit(2)
	}
	sess, err := linml.NewSession(os.Args[1], linml.WithProvider("cpu"))
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	defer sess.Close()

	id, _ := sess.Provider()
	fmt.Println("provider:", id)

	res, err := sess.Run([]linml.Tensor{{
		Name:  "x",
		Type:  "float32",
		Shape: []int{3, 2},
		Data:  []float64{1, 2, 3, 4, 5, 6},
	}})
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	for _, t := range res.Outputs {
		fmt.Printf("%s [%v] = %v\n", t.Name, t.Shape, t.Data)
	}
}
