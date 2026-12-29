# Registry-safe background removal

## Plan

1. Replace the shared Hugging Face executable model loader with ComfyUI's native BiRefNet implementation and one explicitly selected local `birefnet.safetensors` file. No runtime download, dynamic Python, pickle checkpoint, or model-loader monkeypatch. Keep imports lazy so other nodes work without this model.
2. Preserve the `BiRefNet` workflow selection, tensor and mask polarity contracts, batch limit, canvas behavior, and background-removal-off path. Report an actionable error for unsupported RMBG-2.0 selections; don't silently substitute a different model.
3. Cover loader and caller contracts with local tests; validate native ComfyUI integration and actual output where hardware and weights are available. Document install/migration steps and report unverified gates.
4. Set Registry release metadata to `1.2.1` / `ComfyUI-Whisker-Nodes` under the existing ID. Open a PR. Merge and Registry publication are separate release actions. After publication, confirm the Registry reports the new title and an active, downloadable release.
