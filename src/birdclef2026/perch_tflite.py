from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np


def _find_first(paths: Iterable[Path], suffix: str) -> Path | None:
    for path in paths:
        if path.is_file() and path.name.lower().endswith(suffix.lower()):
            return path
    return None


def _import_tflite_interpreter():
    try:
        import tensorflow as tf  # type: ignore

        return tf.lite.Interpreter
    except Exception:
        pass

    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter
    except Exception as exc:
        raise ImportError(
            "No TFLite interpreter found. Install `tensorflow` (preferred on Kaggle) "
            "or `tflite-runtime`."
        ) from exc


@dataclass
class PerchTFLite:
    model_path: Path
    sample_rate: int = 32000
    window_seconds: int = 5
    embedding_output_index: int | None = None
    backend: str = "tflite"
    _interpreter: object | None = field(default=None, init=False, repr=False)
    _tf_signature: object | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_dir(cls, model_dir: str | Path, **kwargs) -> "PerchTFLite":
        model_dir = Path(model_dir)
        if model_dir.is_file() and model_dir.suffix.lower() == ".tflite":
            return cls(model_path=model_dir, backend="tflite", **kwargs)

        if model_dir.is_file() and model_dir.name == "saved_model.pb":
            return cls(model_path=model_dir.parent, backend="saved_model", **kwargs)

        candidate = _find_first(model_dir.rglob("*"), ".tflite")
        if candidate is not None:
            return cls(model_path=candidate, backend="tflite", **kwargs)

        saved_model = _find_first(model_dir.rglob("*"), "saved_model.pb")
        if saved_model is not None:
            return cls(model_path=saved_model.parent, backend="saved_model", **kwargs)

        raise FileNotFoundError(f"No .tflite or saved_model.pb found under: {model_dir}")

    def _choose_embedding_output(self, output_details: list[dict]) -> int:
        if self.embedding_output_index is not None:
            return int(self.embedding_output_index)

        for idx, od in enumerate(output_details):
            name = str(od.get("name", "")).lower()
            if "embed" in name:
                return idx

        # Heuristic: pick the float output with the larger last dimension.
        float_outputs: list[tuple[int, int]] = []
        for idx, od in enumerate(output_details):
            if str(od.get("dtype", "")).lower().find("float") == -1:
                continue
            shape = od.get("shape", None)
            if shape is None or len(shape) < 2:
                continue
            float_outputs.append((idx, int(shape[-1])))
        if not float_outputs:
            return 0
        float_outputs.sort(key=lambda x: x[1], reverse=True)
        return float_outputs[0][0]

    def embed_windows(self, windows: np.ndarray) -> np.ndarray:
        """
        windows: float32 waveform windows shaped (N, T) at `sample_rate`.
        returns: embeddings shaped (N, D)
        """
        if windows.ndim != 2:
            raise ValueError(f"windows must be 2D (N,T), got {windows.shape}")

        if self.backend == "saved_model":
            return self._embed_windows_saved_model(windows)
        if self.backend != "tflite":
            raise ValueError(f"Unknown Perch backend: {self.backend}")
        return self._embed_windows_tflite(windows)

    def _embed_windows_saved_model(self, windows: np.ndarray) -> np.ndarray:
        import tensorflow as tf  # type: ignore

        expected_t = self.sample_rate * self.window_seconds
        if windows.shape[1] != expected_t:
            raise ValueError(f"Windows have {windows.shape[1]} samples, expected {expected_t}")

        if self._tf_signature is None:
            model = tf.saved_model.load(str(self.model_path))
            self._tf_signature = model.signatures["serving_default"]

        outputs = self._tf_signature(inputs=tf.convert_to_tensor(windows.astype(np.float32, copy=False)))
        if "embedding" not in outputs:
            raise KeyError(f"SavedModel outputs do not include 'embedding': {list(outputs.keys())}")
        return outputs["embedding"].numpy().astype(np.float32, copy=False)

    def _embed_windows_tflite(self, windows: np.ndarray) -> np.ndarray:
        Interpreter = _import_tflite_interpreter()
        if self._interpreter is None:
            self._interpreter = Interpreter(model_path=str(self.model_path))
            self._interpreter.allocate_tensors()

        interpreter = self._interpreter
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        if len(input_details) != 1:
            raise ValueError(f"Expected 1 input tensor, got {len(input_details)}")

        input_index = int(input_details[0]["index"])
        input_dtype = input_details[0]["dtype"]
        input_shape = tuple(int(x) for x in input_details[0]["shape"])

        expected_t = self.sample_rate * self.window_seconds

        if len(input_shape) == 2:
            _, t = input_shape
        elif len(input_shape) == 1:
            (t,) = input_shape
        else:
            raise ValueError(f"Unexpected input shape: {input_shape}")

        if int(t) != int(expected_t):
            raise ValueError(
                f"Model expects {t} samples per window, but config expects {expected_t}. "
                "Check sample_rate/window_seconds or use the correct Perch variant."
            )

        out_idx = self._choose_embedding_output(output_details)
        out_index = int(output_details[out_idx]["index"])

        embeddings: list[np.ndarray] = []
        for w in windows:
            if w.shape[0] != expected_t:
                raise ValueError(f"Window has {w.shape[0]} samples, expected {expected_t}")

            x = w.astype(input_dtype, copy=False)
            if len(input_shape) == 2:
                x = x[None, :]
            interpreter.set_tensor(input_index, x)
            interpreter.invoke()
            out = interpreter.get_tensor(out_index)
            out = np.asarray(out)
            if out.ndim == 2 and out.shape[0] == 1:
                out = out[0]
            embeddings.append(out.astype(np.float32, copy=False))

        return np.stack(embeddings, axis=0)
