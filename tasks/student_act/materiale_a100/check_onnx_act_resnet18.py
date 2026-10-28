import onnx
m = onnx.load("/workspace/act_policy.onnx")
print(m.opset_import)
