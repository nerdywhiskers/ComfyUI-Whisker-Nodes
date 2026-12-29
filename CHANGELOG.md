# Changelog

## 1.2.1

- Background removal uses ComfyUI's native BiRefNet loader and the local `birefnet.safetensors` checkpoint. The loader honors ComfyUI's registered model paths and uses safetensors for model data.
- The legacy `RMBG-2.0` selection raises a migration error when background removal runs. The Sprite Sheet Generator can still assemble frames with `bg_removal` set to `none`. See the [migration instructions](README.md#migrating-from-120).
- Removed the direct Transformers and timm dependencies. CI runs the background removal regression tests with CPU PyTorch.
- Set the Registry display title to `ComfyUI-Whisker-Nodes` under the existing package ID.
