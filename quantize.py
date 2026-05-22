import sys
from pathlib import Path

from transformers import AutoTokenizer, AutoModelForCausalLM
from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig

# Python 3.14 + optimum 2.1: functools.partial on class attrs breaks ONNX export
if sys.version_info >= (3, 14):
    from optimum.exporters import base as _exporter_base

    def _exporter_config_init(
        self, config, task, int_dtype="int64", float_dtype="fp32"
    ):
        self.task = task
        self._config = config
        self._normalized_config = type(self).NORMALIZED_CONFIG_CLASS(config)
        self.int_dtype = int_dtype
        self.float_dtype = float_dtype

    _exporter_base.ExporterConfig.__init__ = _exporter_config_init

MODEL_NAME = "microsoft/DialoGPT-small"
MODEL_DIR = Path("model")
QUANTIZED_DIR = Path("quantized_model")

# Create directories
MODEL_DIR.mkdir(parents=True, exist_ok=True)
QUANTIZED_DIR.mkdir(parents=True, exist_ok=True)

print(f"Loading model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

print("Saving original model...")
tokenizer.save_pretrained(MODEL_DIR)
model.save_pretrained(MODEL_DIR)

# Export to ONNX (Open Neural Network Exchange)
onnx_exported = False
try:
    print("Exporting model to ONNX...")
    from optimum.exporters.onnx import main_export

    main_export(
        model_name_or_path=str(MODEL_DIR),
        output=MODEL_DIR,
        task="text-generation",
        opset=14,
    )
    onnx_exported = True
    print("ONNX export completed.")
except Exception as e:
    print("ONNX export failed:", str(e))
    print("Falling back to original PyTorch model.")

# Quantize (e.g. FP32 weights to INT8)
if onnx_exported:
    try:
        print("Creating quantized model...")
        quantizer = ORTQuantizer.from_pretrained(MODEL_DIR)
        quantizer.quantize(
            save_dir=QUANTIZED_DIR,
            quantization_config=AutoQuantizationConfig.avx512(is_static=False),
        )
        print("Quantization completed.")
    except Exception as e:
        print("Quantization failed:", str(e))
        print("Falling back to using the original model.")
