# Whisker Nodes for ComfyUI

A pack of image and mask compositing utilities for ComfyUI. All nodes appear under **Add Node → whisker-nodes**.

## Installation

### Portable ComfyUI (Windows)

From the root of `ComfyUI_windows_portable`:

```bash
cd ComfyUI\custom_nodes
git clone https://github.com/nerdywhiskers/ComfyUI-Whisker-Nodes.git
cd ..\..
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-Whisker-Nodes\requirements.txt
```

Then restart ComfyUI.

### System Python

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nerdywhiskers/ComfyUI-Whisker-Nodes.git
pip install -r ComfyUI-Whisker-Nodes/requirements.txt
```

### Updating

```bash
cd ComfyUI/custom_nodes/ComfyUI-Whisker-Nodes
git pull
```

Restart ComfyUI after pulling.

## Nodes

### Whisker: BG Remove + Compose

<img width="1625" height="609" alt="image" src="https://github.com/user-attachments/assets/c6f246a8-8f5f-4fe2-b64f-6fc8176f062f" />

Removes the background with BiRefNet or BRIA RMBG-2.0 and composes the subject onto a canvas at user-specified dimensions. See [model setup](#models) before running it.

- `background`: `alpha` (transparent canvas) or `color` (solid `bg_color` canvas, alpha-blended).
- `position`: nine canvas anchors (`top-left` … `bottom-right`) within the padded destination area.
- `fit_to_canvas`: when ON, the cropped asset scales proportionally to fit the destination area without clipping.
- `original_image_scale`: multiplier on the cropped asset when `fit_to_canvas` is OFF; oversized results are reduced proportionally to fit.
- `padding_top/bottom/left/right`: destination-canvas margins used for fitting and anchor placement.
- `crop_padding`: source pixels retained around the predicted foreground bounds before resizing (default `20`).
- The node returns a 4-channel RGBA `IMAGE` and a foreground `MASK`. A mask value of 1 marks the subject, and 0 marks the background. The mask still describes the subject when the color canvas makes the image opaque.

### Whisker: Sprite Sheet Generator

<img width="2092" height="1020" alt="image" src="https://github.com/user-attachments/assets/15ea0dea-103a-43b3-b70c-6a6a1363331a" />

Concatenates frames from an `IMAGE` batch (e.g. from VideoHelperSuite's "Load Video" or stock animated-WebP loader) into a single sprite sheet.

- `target_frame_count`: number of frames to keep, spread evenly over the whole batch.
- `start_index` / `end_index`: applied to the **pruned** set; `-1` = last.
- `grid_cols × grid_rows`: explicit grid layout.
- `target_resolution`: target for the longest side of the final sheet. Frames scale proportionally before tiling, with cell dimensions rounded to whole pixels. A value of `0` keeps the original frame size.
- `bg_removal` runs the selected model on each frame (`per-frame`) or the assembled sheet (`whole-sheet`). Select `none` to build the sheet without loading a model. This mode preserves alpha from RGBA frames.
- `padding_top/bottom/left/right` + `position`: only effective with `per-frame` bg removal (or `none` with RGBA input) — all frames are cropped to one shared box covering the subject in every frame, then anchored within `(cell − paddings)`, so motion between frames is preserved.
- `crop_padding` / `fit_to_canvas` / `original_image_scale`: same crop → scale → anchor pipeline as BG Remove + Compose, applied per sprite cell (by default, no extra crop padding and no upscaling).
- `batch_size` caps the number of frames preprocessed together (default `4`). Both backends run inference one frame at a time. If a chunk runs out of memory, it retries in halves down to single frames.
- The node returns a 4-channel RGBA `IMAGE` and a foreground `MASK` that matches the image alpha channel.

### Whisker: Shape Mask

<img width="1423" height="908" alt="image" src="https://github.com/user-attachments/assets/ef2a3076-443c-4fe7-9451-5c09cd85dcf2" />

Generates a white shape of explicit pixel size on a colored canvas, edge-anchored so it always stays within the canvas bounds.

- `canvas width` / `canvas height`: canvas size in pixels.
- `x` / `y`: shape width/height in pixels (clamped to the canvas).
- `position`: 9-grid edge anchor (e.g. `bottom-center` sits flush on the bottom edge).
- `bg_color`: hex string (default `#000000` for the classic white-on-black look).
- `corner_radius`: 0–100 slider, percent of the maximum rounding (half the shorter side). `100` draws an inscribed ellipse — a circle when `x` equals `y`.
- `blur`: Gaussian blur applied to the mask; the IMAGE is derived by alpha-blending white over `bg_color` through the mask, so soft edges show consistently in both outputs.
- Output: 3-channel `IMAGE` + `MASK`.

### Whisker: Strip Mask Generator

<img width="1719" height="859" alt="image" src="https://github.com/user-attachments/assets/eb8adc42-9ab9-471f-8923-7d6bc3275cf6" />

Generates 2–8 strip masks that tile a container without gaps or overlap.

- `num_masks`: 2–8.
- `orientation`: `horizontal` (full-width bands) or `vertical` (full-height bands).
- `primary_mask_size` + `primary_mask_index`: one strip's pixel size is user-set; the others split the remainder evenly with the rounding remainder distributed per-pixel so the strips exactly fill the container.
- `noise_amount` / `noise_scale`: smooth 1D noise displaces the interior boundaries. All boundaries share the same noise vector, so the strip stack warps coherently.
- `blur`: Gaussian blur on each output mask.
- Output: 8 fixed `MASK` outputs (`mask_1` … `mask_8`); slots beyond `num_masks` are zero masks.

### Whisker: Random Cube Grid Generator

<img width="1741" height="876" alt="image" src="https://github.com/user-attachments/assets/029cf5e9-2933-49e5-b2d9-84b834d68ed8" />

Procedurally places white squares on a black grid with control over density, gaps, sizing, and per-edge column rules. Outputs the image plus a JSON list of `{x, y, size}` cube coordinates for downstream use (the JSON pairs naturally with the `Block Grid Generator`-style nodes you might build on top of it).

### Whisker: Offset Image

<img width="2329" height="785" alt="image" src="https://github.com/user-attachments/assets/cfef588e-e00a-4d86-8683-a4add3160032" />

Wraps an image by `offset_x` / `offset_y` pixels via `torch.roll` (true tile-style shift) and emits a seam mask centered on the actual wrap line, with adjustable thickness and Gaussian blur — handy for inpainting seams to make seamless tiles.

## Models

### BiRefNet

BiRefNet uses the native loader in ComfyUI v0.50.0 or later. ComfyUI manages model placement and offloading.

1. Obtain the ComfyUI-packaged `birefnet.safetensors` manually. [ComfyUI BiRefNet model page](https://comfy.org/hub/models/local/birefnet/)
2. Put the file at `ComfyUI/models/background_removal/birefnet.safetensors`, or in a directory registered under `background_removal` in `extra_model_paths.yaml`. ComfyUI searches those locations in its configured order.
3. Select `BiRefNet` in either Whisker node. The pack loads the local safetensors checkpoint at execution time.

### BRIA RMBG-2.0

This optional backend uses ONNX Runtime's `CPUExecutionProvider`, including on systems where ComfyUI uses Intel XPU. It loads the local model at execution time and reuses one cached session. Setup is manual. The nodes run without downloading models, installing packages, or importing remote model code.

1. Sign in to Hugging Face and complete the access form on BRIA's model page. The download is gated and returns HTTP 401 without authentication. BRIA publishes the weights under CC BY-NC 4.0 for non-commercial use. Commercial use requires an agreement with BRIA. [BRIA model card and license](https://huggingface.co/briaai/RMBG-2.0#model-details)
2. Download BRIA's standalone float32 file named `onnx/model.onnx` (about 1.02 GB) from the official ONNX folder. Rename the downloaded `model.onnx` to `rmbg-2.0.onnx`. [Official ONNX files](https://huggingface.co/briaai/RMBG-2.0/tree/main/onnx)
3. Put it at `ComfyUI/models/background_removal/rmbg-2.0.onnx` or in a directory registered under `background_removal` in `extra_model_paths.yaml`.
4. Install ONNX Runtime with the Python that runs ComfyUI. Run `python -m pip install onnxruntime` in that environment. For Windows portable, run `python_embeded\python.exe -m pip install onnxruntime` from `ComfyUI_windows_portable`.
5. Restart ComfyUI and select `RMBG-2.0` in either Whisker node.

The backend resizes RGB to 1024 × 1024 with bicubic interpolation and applies BRIA's channel normalization. It reads one foreground probability plane per image and resizes it to the input size using bilinear interpolation. BRIA's example uses the ONNX probabilities directly and squeezes the singleton axes. CI checks the adapter with a generated ONNX graph. Inspecting and running the official graph requires authenticated access. [BRIA ONNX inference example](https://huggingface.co/briaai/RMBG-2.0/discussions/10)

### Migrating from 1.2.0

Saved `BiRefNet` workflows keep their settings. Install the single ComfyUI checkpoint above to replace any old model bundle under `models/rmbg/` or in a model cache.

Saved `RMBG-2.0` workflows keep their selection. Install the standalone ONNX file and ONNX Runtime as described above. Set the Sprite Sheet Generator's `bg_removal` to `none` to build sheets without a model.

## License

See [LICENSE](LICENSE).
