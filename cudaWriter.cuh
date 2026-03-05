#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>

// ---------------------------------------------------------
// 1. DTO (Data Transfer Object) Yapıları
// ---------------------------------------------------------

struct alignas(4) ColorRGBA {
    unsigned char r, g, b, a;
};

struct alignas(32) GlyphData {
    int atlas_x, atlas_y, atlas_w, atlas_h;
    int dest_x, dest_y;
    float angle_rad;
    ColorRGBA color;
};

// Köşe koordinatlarını tutmak için (Perspektif için şart)
struct Point2f {
    float x, y;
};

struct RenderConfig {
    std::string bg_image_path;
    std::string atlas_image_path;
    std::string output_image_path;
    int canvas_width;
    int canvas_height;
    Point2f corners[4]; // Python'dan gelen 4 köşe noktası
};

// ---------------------------------------------------------
// 2. CPU (Host) & GPU (Device) Sınıfları
// ---------------------------------------------------------

class RenderPlanParser {
public:
    __host__ static bool parse(
        const std::string& json_path, 
        RenderConfig& out_config, 
        std::vector<GlyphData>& out_glyphs
    );
};

class CudaGlyphRenderer {
public:
    __host__ static void execute(
        const RenderConfig& config, 
        const std::vector<GlyphData>& glyphs
    );
};

// ---------------------------------------------------------
// 3. CUDA Kernels
// ---------------------------------------------------------

// Yazıları A4 Kanvasına paralel çizen kernel
__global__ void renderGlyphsKernel(
    uchar4* d_canvas, 
    int canvas_w, int canvas_h,
    const uchar4* d_atlas, 
    int atlas_w,
    const GlyphData* d_glyphs, 
    int num_glyphs
);

// OPSİYONEL: Kanvası kağıdın üzerine büken ikinci bir CUDA kernel veya OpenCV CUDA çağrısı