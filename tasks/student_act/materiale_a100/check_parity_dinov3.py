import onnxruntime as ort
sess = ort.InferenceSession("act_dinov3_convnext.onnx", providers=["CUDAExecutionProvider"])
# confronta output vs wrapper PyTorch su stesso dummy input CUDA


