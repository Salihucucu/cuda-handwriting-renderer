#include "cudaWriter.cuh"
#include <iostream>
#include <fstream>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <math.h>

using json = nlohmann::json;

// ============================================================================
// 1. CPU (HOST) - JSON AYRIŞTIRMA KATMANI
// ============================================================================

bool RenderPlanParser::parse(const std::string& json_path, RenderConfig& out_config, std::vector<GlyphData>& out_glyphs) {
    std::ifstream file(json_path);
    if (!file.is_open()) {
        std::cerr << "Hata: JSON dosyasi acilamadi -> " << json_path << std::endl;
        return false;
    }

    json plan;
    try {
        file >> plan;
    } catch (json::parse_error& e) {
        std::cerr << "JSON Ayristirma Hatasi: " << e.what() << std::endl;
        return false;
    }

    // Konfigürasyon verilerinin okunması
    // Güvenli (Exception-Safe) okuma yöntemi:
    out_config.bg_image_path = plan["config"].value("background_image", "image.jpeg");
    out_config.atlas_image_path = plan["config"].value("atlas_image", "atlas.png");
    out_config.output_image_path = plan["config"].value("output_image", "final_gpu_render.jpeg");
    
    out_config.canvas_width = plan["config"]["canvas_width"];
    out_config.canvas_height = plan["config"]["canvas_height"];

    // 4 Köşe noktasının okunması (Perspektif için)
    for (int i = 0; i < 4; ++i) {
        out_config.corners[i].x = plan["config"]["corners"][i]["x"];
        out_config.corners[i].y = plan["config"]["corners"][i]["y"];
    }

    // Karakter (Glyph) dizisinin struct yapısına düzleştirilmesi (Serialization)
    for (const auto& item : plan["glyphs"]) {
        GlyphData g;
        g.atlas_x = item["atlas_rect"]["x"];
        g.atlas_y = item["atlas_rect"]["y"];
        g.atlas_w = item["atlas_rect"]["w"];
        g.atlas_h = item["atlas_rect"]["h"];
        g.dest_x = item["dest_pos"]["x"];
        g.dest_y = item["dest_pos"]["y"];
        g.angle_rad = item["angle_rad"];
        
        g.color.r = item["color"]["r"];
        g.color.g = item["color"]["g"];
        g.color.b = item["color"]["b"];
        g.color.a = item["color"]["a"];
        
        out_glyphs.push_back(g);
    }

    return true;
}

// ============================================================================
// 2. GPU (DEVICE) - KERNEL KATMANI (PARALEL ÇİZİM)
// ============================================================================

__global__ void renderGlyphsKernel(
    uchar4* d_canvas, int canvas_w, int canvas_h,
    const uchar4* d_atlas, int atlas_w,
    const GlyphData* d_glyphs, int num_glyphs) 
{
    int g_idx = blockIdx.x;
    if (g_idx >= num_glyphs) return;

    GlyphData g = d_glyphs[g_idx];

    // Thread sınırını (32x32) aşan büyük karakterler için döngü (Grid-Stride)
    for (int ly = threadIdx.y; ly < g.atlas_h; ly += blockDim.y) {
        for (int lx = threadIdx.x; lx < g.atlas_w; lx += blockDim.x) {
            
            int atlas_idx = (g.atlas_y + ly) * atlas_w + (g.atlas_x + lx);
            uchar4 atlas_pixel = d_atlas[atlas_idx];

            if (atlas_pixel.w == 0) continue;

            float cos_a = cosf(g.angle_rad);
            float sin_a = sinf(g.angle_rad);
            
            float cx = g.atlas_w / 2.0f;
            float cy = g.atlas_h / 2.0f;
            float dx = lx - cx;
            float dy = ly - cy;

            int out_x = (int)(dx * cos_a - dy * sin_a + cx) + g.dest_x;
            int out_y = (int)(dx * sin_a + dy * cos_a + cy) + g.dest_y;

            if (out_x >= 0 && out_x < canvas_w && out_y >= 0 && out_y < canvas_h) {
                int canvas_idx = out_y * canvas_w + out_x;
                
                float alpha = (atlas_pixel.w / 255.0f) * (g.color.a / 255.0f);
                float inv_alpha = 1.0f - alpha;

                uchar4 target = d_canvas[canvas_idx];
                
                target.x = (unsigned char)(g.color.r * alpha + target.x * inv_alpha);
                target.y = (unsigned char)(g.color.g * alpha + target.y * inv_alpha);
                target.z = (unsigned char)(g.color.b * alpha + target.z * inv_alpha);
                target.w = (unsigned char)(fmaxf((float)target.w, alpha * 255.0f));
                
                d_canvas[canvas_idx] = target;
            }
        }
    }
}

// ============================================================================
// 3. CPU (HOST) - VRAM YÖNETİMİ VE TETİKLEME KATMANI
// ============================================================================

// ============================================================================
// 3. CPU (HOST) - VRAM YÖNETİMİ VE TETİKLEME KATMANI
// ============================================================================

void CudaGlyphRenderer::execute(const RenderConfig& config, const std::vector<GlyphData>& glyphs) {
// 1. Görsellerin RAM'e Yüklenmesi
    cv::Mat atlas = cv::imread(config.atlas_image_path, cv::IMREAD_UNCHANGED);
    if (atlas.empty()) {
        std::cerr << "Kritik Hata: Atlas dosyasi bulunamadi." << std::endl;
        return;
    }
    
    // GÜVENLİK KONTROLÜ: Atlas kanal sayısına göre doğru bellek dönüşümü
    if (atlas.channels() == 1) {
        cv::cvtColor(atlas, atlas, cv::COLOR_GRAY2BGRA);
    } else if (atlas.channels() == 3) {
        cv::cvtColor(atlas, atlas, cv::COLOR_BGR2BGRA);
    }

    cv::Mat bg_image = cv::imread(config.bg_image_path, cv::IMREAD_COLOR);
    cv::Mat canvas(config.canvas_height, config.canvas_width, CV_8UC4, cv::Scalar(0, 0, 0, 0));

    // Bellek boyutlarının hesaplanması
    size_t canvas_bytes = canvas.total() * canvas.elemSize();
    size_t atlas_bytes = atlas.total() * atlas.elemSize();
    size_t glyph_bytes = glyphs.size() * sizeof(GlyphData);

    uchar4 *d_canvas, *d_atlas;
    GlyphData *d_glyphs;

    // 2. GPU VRAM Tahsisi
    cudaMalloc(&d_canvas, canvas_bytes);
    cudaMalloc(&d_atlas, atlas_bytes);
    cudaMalloc(&d_glyphs, glyph_bytes);

    // 3. H2D (Host-to-Device) Transferi
    cudaMemcpy(d_canvas, canvas.data, canvas_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_atlas, atlas.data, atlas_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_glyphs, glyphs.data(), glyph_bytes, cudaMemcpyHostToDevice);

    // 4. Kernel Execution Configuration
    dim3 threadsPerBlock(32, 32); 
    int numBlocks = glyphs.size();

    // Kernel Çağrısı
    renderGlyphsKernel<<<numBlocks, threadsPerBlock>>>(
        d_canvas, canvas.cols, canvas.rows,
        d_atlas, atlas.cols,
        d_glyphs, glyphs.size()
    );

    // GPU Senkronizasyonu
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Kernel Hatasi: " << cudaGetErrorString(err) << std::endl;
    }

    // 5. D2H (Device-to-Host) Transferi
    cudaMemcpy(canvas.data, d_canvas, canvas_bytes, cudaMemcpyDeviceToHost);

    // 6. VRAM Temizliği
    cudaFree(d_canvas);
    cudaFree(d_atlas);
    cudaFree(d_glyphs);

    // 7. Perspektif Bükme (Warp) ve Sonuç Üretimi
    std::vector<cv::Point2f> src_pts = {
        cv::Point2f(0, 0),
        cv::Point2f(canvas.cols, 0),
        cv::Point2f(canvas.cols, canvas.rows),
        cv::Point2f(0, canvas.rows)
    };
    
    std::vector<cv::Point2f> dst_pts = {
        cv::Point2f(config.corners[0].x, config.corners[0].y),
        cv::Point2f(config.corners[1].x, config.corners[1].y),
        cv::Point2f(config.corners[2].x, config.corners[2].y),
        cv::Point2f(config.corners[3].x, config.corners[3].y)
    };

    // Perspektif matrisinin elde edilmesi ve uygulanması
    cv::Mat M = cv::getPerspectiveTransform(src_pts, dst_pts);
    cv::Mat warped_canvas;
    cv::warpPerspective(canvas, warped_canvas, M, bg_image.size(), cv::INTER_LANCZOS4);

    // 8. Alfa Harmanlama (Arka plan ve Warped Kanvas birleşimi)
    for (int y = 0; y < bg_image.rows; ++y) {
        for (int x = 0; x < bg_image.cols; ++x) {
            cv::Vec4b fg_pixel = warped_canvas.at<cv::Vec4b>(y, x);
            float alpha = fg_pixel[3] / 255.0f;
            if (alpha > 0.0f) {
                cv::Vec3b& bg_pixel = bg_image.at<cv::Vec3b>(y, x);
                bg_pixel[0] = (fg_pixel[0] * alpha) + (bg_pixel[0] * (1.0f - alpha));
                bg_pixel[1] = (fg_pixel[1] * alpha) + (bg_pixel[1] * (1.0f - alpha));
                bg_pixel[2] = (fg_pixel[2] * alpha) + (bg_pixel[2] * (1.0f - alpha));
            }
        }
    }

    // Nihai çıktının kaydedilmesi
    cv::imwrite(config.output_image_path, bg_image);
    std::cout << "Islem Tamamlandi. Cikti: " << config.output_image_path << std::endl;
}