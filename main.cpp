#include "cudaWriter.cuh"
#include <iostream>

int main(int argc, char** argv) {
    // Varsayılan JSON yolu veya komut satırı argümanı
    std::string json_path = "render_plan.json";
    if (argc > 1) {
        json_path = argv[1];
    }

    RenderConfig config;
    std::vector<GlyphData> glyphs;

    // 1. JSON Verisinin Belleğe Alınması
    if (!RenderPlanParser::parse(json_path, config, glyphs)) {
        std::cerr << "Fatal Error: JSON ayrıştırma işlemi başarısız." << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << "Konfigürasyon yüklendi. İşlenecek karakter sayısı: " << glyphs.size() << std::endl;
    std::cout << "CUDA motoru başlatılıyor..." << std::endl;

    // 2. GPU İşlem Hattının Tetiklenmesi
    CudaGlyphRenderer::execute(config, glyphs);

    return EXIT_SUCCESS;
}