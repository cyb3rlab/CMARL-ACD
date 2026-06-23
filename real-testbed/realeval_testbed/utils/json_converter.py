"""
JSON conversion utilities for handling numpy types and other non-serializable objects.
"""

import numpy as np
from typing import Any, Dict, List, Union


def convert_to_json_safe(obj: Any) -> Any:
    """
    Convert numpy types and other non-JSON-serializable types to JSON-safe types.
    """
    if isinstance(obj, dict):
        return {key: convert_to_json_safe(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_safe(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj