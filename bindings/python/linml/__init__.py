"""LinML: Linux ONNX Runtime inference integration layer and client library."""

from ._native import NativeLibraryError, native_available
from .binary import find_linml_binary, get_linml_binary
from .client import InferenceClient
from .cli import bench, doctor, inspect, providers_list, run, setup
from .models import (
    CompatibilityFinding,
    HealthResponse,
    InferenceResult,
    ModelGraphMetadata,
    ModelIdentity,
    ModelInspectionReport,
    ModelTensorMetadata,
    OpsetImport,
    TensorOutput,
    TensorSpec,
)
from .session import InferenceSession

__version__ = "0.6.2"

__all__ = [
    "InferenceClient",
    "InferenceSession",
    "InferenceResult",
    "TensorSpec",
    "TensorOutput",
    "HealthResponse",
    "ModelInspectionReport",
    "ModelIdentity",
    "ModelTensorMetadata",
    "ModelGraphMetadata",
    "OpsetImport",
    "CompatibilityFinding",
    "find_linml_binary",
    "get_linml_binary",
    "native_available",
    "NativeLibraryError",
    "inspect",
    "run",
    "doctor",
    "providers_list",
    "setup",
    "bench",
    "__version__",
]
