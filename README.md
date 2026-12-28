# CUDA Handwriting Renderer

Renders text in a handwriting font onto a photo of a blank page. Python plans the layout, and a C++/CUDA program draws the characters on the GPU.

<img src="final_gpu_render.jpeg" width="420" alt="Rendered handwriting on a photographed page">

## How it works

1. **Layout (`writer.py`):** you click the four corners of the page in the photo. The script wraps the text, gives each character a small random offset, rotation, and ink tone, and packs the glyphs into a texture atlas (`atlas.png`). The result is written to `render_plan.json`.
2. **Rendering (`cudaWriter.cu`):** the plan, atlas, and canvas are copied to the GPU. One 32x32 thread block handles each glyph, rotates it, and alpha-blends it onto the canvas.
3. **Compositing:** OpenCV warps the canvas to the page corners and blends it onto the photo. This step runs on the CPU.

## Build and run

Requires a CUDA-capable GPU, the CUDA Toolkit, CMake 3.18+, OpenCV, and nlohmann/json. The layout script needs `opencv-python`, `numpy`, and `Pillow`.

```bash
python3 writer.py              # optional: a sample render_plan.json is included
cmake -B build && cmake --build build
./cuda_renderer                # writes final_gpu_render.jpeg
```

## Limitations

- Neighbouring glyph boxes can overlap, and their blocks blend without synchronisation, so two glyphs may race on a shared pixel.
- Turkish characters are replaced with their closest ASCII letters.
