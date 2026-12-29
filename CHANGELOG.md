# Changelog

## 1.2.1

- Background removal uses ComfyUI's native BiRefNet loader and the local `birefnet.safetensors` checkpoint. The loader honors ComfyUI's registered model paths and uses safetensors for model data.
- The existing `RMBG-2.0` selection uses optional ONNX Runtime on CPU with BRIA's local float32 export. The official download requires authenticated access. BRIA licenses the weights for non-commercial use under CC BY-NC 4.0. Commercial use requires an agreement with BRIA. [Setup instructions](README.md#bria-rmbg-20)
- Removed the direct Transformers and timm dependencies. CI runs background removal regressions with CPU PyTorch and checks the RMBG-2.0 adapter in ONNX Runtime with a generated test graph.
- Set the Registry display title to `ComfyUI-Whisker-Nodes` under the existing package ID.
