"""Shared builder for the {"tensors": [...]} wire payload used by both the
HTTP client and the in-process native backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from .models import TensorSpec


def build_tensor_specs(
    inputs: Optional[Union[Dict[str, Any], List[Union[TensorSpec, Dict[str, Any]]]]],
    kwargs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Normalize (inputs, kwargs) into the list of tensor-spec dicts the server/native lib expects."""
    tensor_specs: List[Dict[str, Any]] = []

    combined: Dict[str, Any] = {}
    if isinstance(inputs, dict):
        combined.update(inputs)
    combined.update(kwargs)

    if combined:
        for name, val in combined.items():
            if isinstance(val, TensorSpec):
                tensor_specs.append(val.to_dict())
            else:
                spec = TensorSpec.from_any(name=name, value=val)
                tensor_specs.append(spec.to_dict())
    elif isinstance(inputs, list):
        for item in inputs:
            if isinstance(item, TensorSpec):
                tensor_specs.append(item.to_dict())
            elif isinstance(item, dict):
                tensor_specs.append(item)
            else:
                raise ValueError(f"Unsupported input item: {type(item)}")
    else:
        raise ValueError("No tensor inputs provided to predict().")

    return tensor_specs
