package linml

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fixtureModel(t *testing.T) string {
	t.Helper()
	// bindings/go -> repo root is two directories up
	p := filepath.Join("..", "..", "tests", "fixtures", "model.onnx")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("fixture model not found at %s: %v", p, err)
	}
	return p
}

func TestVersion(t *testing.T) {
	v := Version()
	if !strings.HasPrefix(v, "linml/") {
		t.Fatalf("unexpected version %q", v)
	}
}

func TestSessionCPURun(t *testing.T) {
	s, err := NewSession(fixtureModel(t), WithProvider("cpu"), WithRequireProvider())
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	defer s.Close()

	provider, err := s.Provider()
	if err != nil {
		t.Fatalf("Provider: %v", err)
	}
	if provider != "CPUExecutionProvider" {
		t.Fatalf("provider = %q, want CPUExecutionProvider", provider)
	}

	res, err := s.Run([]Tensor{{
		Name:  "x",
		Type:  "float32",
		Shape: []int{3, 2},
		Data:  []float64{1, 2, 3, 4, 5, 6},
	}})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(res.Outputs) != 1 {
		t.Fatalf("outputs = %d, want 1", len(res.Outputs))
	}
	want := []float64{11, 22, 13, 24, 15, 26}
	got := res.Outputs[0].Data
	if len(got) != len(want) {
		t.Fatalf("output len = %d, want %d (%v)", len(got), len(want), got)
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-6 {
			t.Fatalf("output[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestUnknownProviderFails(t *testing.T) {
	_, err := NewSession(fixtureModel(t), WithProvider("not-a-provider"))
	if err == nil {
		t.Fatal("expected error for unknown provider")
	}
}

func TestRequireProviderRequired(t *testing.T) {
	// 'qnn' cannot run on this host; with RequireProvider the create must fail
	// instead of falling back to CPU. On Qualcomm hosts this test is skipped.
	out, err := NewSession(fixtureModel(t), WithProvider("qnn"), WithRequireProvider())
	if err != nil {
		return
	}
	defer out.Close()
	provider, err := out.Provider()
	if err != nil {
		t.Fatalf("Provider: %v", err)
	}
	if provider != "QNNExecutionProvider" {
		t.Fatalf("required qnn, but the session was created with %s", provider)
	}
	t.Skip("qnn is available on this host; nothing to assert")
}

func TestRunJSONRoundTrip(t *testing.T) {
	s, err := NewSession(fixtureModel(t), WithProvider("cpu"))
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	defer s.Close()
	out, err := s.RunJSON(`{"tensors":[{"name":"x","type":"float32","shape":[3,2],"data":[1,2,3,4,5,6]}]}`)
	if err != nil {
		t.Fatalf("RunJSON: %v", err)
	}
	if !strings.Contains(string(out), "CPUExecutionProvider") {
		t.Fatalf("unexpected result JSON: %s", out)
	}
}
