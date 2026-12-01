package linml

/*
#cgo CFLAGS: -I${SRCDIR}/../native
#cgo LDFLAGS: -llinml
#include <stdlib.h>
#include "linml.h"
*/
import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"unsafe"
)

// Options configures a Session. The zero value selects the provider
// automatically and does not require it to be available.
type Options struct {
	// Provider is an alias ("cpu", "cuda", "trt", "trt-rtx", "openvino",
	// "migraphx", "qnn") or a raw ORT EP name (e.g. "CPUExecutionProvider").
	// Empty selects automatically (best available).
	Provider string

	// RequireProvider makes session creation fail if the requested provider
	// cannot be used, instead of falling back.
	RequireProvider bool

	// EPOptions are passed to the provider, with the same "key" or
	// "provider:key" scoping rules as the CLI's --ep-option.
	EPOptions map[string]string
}

// Option mutates Options; pass any number to NewSession.
type Option func(*Options)

// WithProvider requests a specific execution provider.
func WithProvider(provider string) Option {
	return func(o *Options) { o.Provider = provider }
}

// WithRequireProvider makes a session fail instead of falling back when the
// requested provider is unavailable.
func WithRequireProvider() Option {
	return func(o *Options) { o.RequireProvider = true }
}

// WithEPOption sets one provider option (see EPOptions).
func WithEPOption(key, value string) Option {
	return func(o *Options) {
		if o.EPOptions == nil {
			o.EPOptions = map[string]string{}
		}
		o.EPOptions[key] = value
	}
}

// Tensor is one input tensor. Data carries float32 values; int inputs
// should use small integer values that are exact in float64.
type Tensor struct {
	Name  string    `json:"name"`
	Type  string    `json:"type"`
	Shape []int     `json:"shape"`
	Data  []float64 `json:"data"`
}

// OutputTensor is one output tensor as emitted by `linml run --json`
// (note DataType, "dataType" on the wire, e.g. "Float32").
type OutputTensor struct {
	Name     string    `json:"name"`
	DataType string    `json:"dataType"`
	Shape    []int     `json:"shape"`
	Data     []float64 `json:"data"`
}

type inputsPayload struct {
	Tensors []Tensor `json:"tensors"`
}

type resultWire struct {
	RequestedProvider *string        `json:"requestedProvider"`
	SelectedProvider  string         `json:"selectedProvider"`
	Outputs           []OutputTensor `json:"outputs"`
	LatencyMs         float64        `json:"latencyMs"`
}

// Result is one inference pass.
type Result struct {
	// SelectedProvider is the EP that actually ran (e.g. "CPUExecutionProvider").
	SelectedProvider string
	// RequestedProvider is what was asked for, or "" for auto selection.
	RequestedProvider string
	// Latency is the inference duration.
	LatencyMs float64
	Outputs   []OutputTensor
}

// Session is an in-process inference session. Create with NewSession, free
// with Close. It is safe to share between goroutines, but calls on one Session
// are serialized because the C ABI allows one thread per handle at a time;
// Close waits for the in-flight call and prevents new ones. Use one Session
// per goroutine to run inference in parallel.
type Session struct {
	mu     sync.Mutex
	handle unsafe.Pointer
}

// ErrSessionClosed is returned by operations on a closed Session.
var ErrSessionClosed = errors.New("linml: session is closed")

// Version returns the liblinml version string, e.g. "linml/0.7.0+abcdef".
func Version() string {
	return C.GoString(C.linml_version())
}

// lastError fetches (a copy of) the thread-local error set by the last call.
// The caller must hold runtime.LockOSThread across that call and this one.
func lastError() string {
	return C.GoString(C.linml_last_error())
}

// NewSession creates a session for modelPath.
func NewSession(modelPath string, opts ...Option) (*Session, error) {
	var o Options
	for _, opt := range opts {
		opt(&o)
	}

	if strings.IndexByte(modelPath, 0) >= 0 {
		return nil, errors.New("linml: model path contains a NUL byte")
	}
	if strings.IndexByte(o.Provider, 0) >= 0 {
		return nil, errors.New("linml: provider name contains a NUL byte")
	}
	for k, v := range o.EPOptions {
		if strings.IndexByte(k, 0) >= 0 || strings.IndexByte(v, 0) >= 0 {
			return nil, fmt.Errorf("linml: EP option %q contains a NUL byte", k)
		}
	}

	path := C.CString(modelPath)
	defer C.free(unsafe.Pointer(path))

	var provider *C.char
	if o.Provider != "" {
		provider = C.CString(o.Provider)
		defer C.free(unsafe.Pointer(provider))
	}

	var epJSON *C.char
	if len(o.EPOptions) > 0 {
		raw, err := json.Marshal(o.EPOptions)
		if err != nil {
			return nil, fmt.Errorf("linml: marshal EP options: %w", err)
		}
		epJSON = C.CString(string(raw))
		defer C.free(unsafe.Pointer(epJSON))
	}

	require := 0
	if o.RequireProvider {
		require = 1
	}

	// The error slot is per OS thread: stay on this one until it is read.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	handle := C.linml_session_create(path, provider, epJSON, C.int(require))
	if handle == nil {
		return nil, fmt.Errorf("linml: %s", lastError())
	}
	return &Session{handle: handle}, nil
}

// Provider returns the EP selected for this session (e.g. "CPUExecutionProvider").
func (s *Session) Provider() (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return "", ErrSessionClosed
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	cs := C.linml_session_provider(s.handle)
	if cs == nil {
		return "", fmt.Errorf("linml: %s", lastError())
	}
	defer C.linml_string_free(cs)
	return C.GoString(cs), nil
}

// RunJSON executes inference, passing the raw `linml run --inputs` JSON
// document through and returning the raw result JSON.
func (s *Session) RunJSON(inputsJSON string) ([]byte, error) {
	if strings.IndexByte(inputsJSON, 0) >= 0 {
		return nil, errors.New("linml: inputs JSON contains a NUL byte")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == nil {
		return nil, ErrSessionClosed
	}
	inputs := C.CString(inputsJSON)
	defer C.free(unsafe.Pointer(inputs))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	out := C.linml_session_run(s.handle, inputs)
	if out == nil {
		return nil, fmt.Errorf("linml: %s", lastError())
	}
	defer C.linml_string_free(out)
	return []byte(C.GoString(out)), nil
}

// Run executes inference and decodes the result.
func (s *Session) Run(tensors []Tensor) (*Result, error) {
	payload, err := json.Marshal(inputsPayload{Tensors: tensors})
	if err != nil {
		return nil, fmt.Errorf("linml: marshal inputs: %w", err)
	}
	raw, err := s.RunJSON(string(payload))
	if err != nil {
		return nil, err
	}
	var decoded resultWire
	if err := json.Unmarshal(raw, &decoded); err != nil {
		return nil, fmt.Errorf("linml: decode result: %w", err)
	}
	res := &Result{
		SelectedProvider: decoded.SelectedProvider,
		LatencyMs:        decoded.LatencyMs,
		Outputs:          decoded.Outputs,
	}
	if decoded.RequestedProvider != nil {
		res.RequestedProvider = *decoded.RequestedProvider
	}
	return res, nil
}

// Close releases the session. Safe to call more than once.
func (s *Session) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle != nil {
		C.linml_session_free(s.handle)
		s.handle = nil
	}
	return nil
}
