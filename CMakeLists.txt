cmake_minimum_required(VERSION 3.18)
project(CudaHandWrite LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Bağımlılıkları Bul
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)

# 2. Çalıştırılabilir Dosyayı Oluştur
add_executable(cuda_renderer 
    main.cpp 
    cudaWriter.cu 
    cudaWriter.cuh
)
set_target_properties(cuda_renderer PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
# 3. Kütüphaneleri Bağla (Link)
# OpenCV::OpenCV yerine değişkenleri kullanıyoruz
target_link_libraries(cuda_renderer 
    PRIVATE 
    ${OpenCV_LIBS}
    CUDA::toolkit
)

# 4. Include Dizinlerini Belirt
target_include_directories(cuda_renderer 
    PRIVATE 
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_TOOLKIT_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
)