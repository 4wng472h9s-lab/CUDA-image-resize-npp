// Coursera project work:
// - Batch processes aerial images using NVIDIA Performance Primitives (NPP).
// - Standardizes all outputs to 512x512 8-bit grayscale TIFF images.
// - Applies user-configurable GPU Laplacian edge sharpening.

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#define WINDOWS_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#pragma warning(disable : 4819)
#endif

// Standard C/C++ library headers (alphabetized per Google C++ Style Guide).
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

// Third-party and NVIDIA CUDA/NPP sample headers.
#include <Exceptions.h>
#include <FreeImage.h>
#include <ImageIO.h>
#include <ImagesCPU.h>
#include <ImagesNPP.h>
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_string.h>
#include <npp.h>

// Anonymous namespace restricts helper functions and constants to this file.
namespace
{

  namespace fs = std::filesystem;

  // Output dimensions and user-input validation bounds.
  constexpr int kTargetWidth = 512;
  constexpr int kTargetHeight = 512;
  constexpr float kMinSharpenDegree = 0.0f;
  constexpr float kMaxSharpenDegree = 6.0f;

  // Custom deleter for std::unique_ptr to automatically free FreeImage bitmaps
  // when they go out of scope, preventing host memory leaks on exceptions.
  struct FreeImageDeleter
  {
    void operator()(FIBITMAP *bitmap) const
    {
      if (bitmap != nullptr)
      {
        FreeImage_Unload(bitmap);
      }
    }
  };

  // Custom deleter for std::unique_ptr to automatically free CUDA device memory.
  struct CudaDeleter
  {
    void operator()(void *ptr) const
    {
      if (ptr != nullptr)
      {
        cudaFree(ptr);
      }
    }
  };

  using ScopedBitmap = std::unique_ptr<FIBITMAP, FreeImageDeleter>;
  using ScopedCudaFloat = std::unique_ptr<Npp32f, CudaDeleter>;

  // Queries and prints the active NPP library, CUDA driver, and runtime versions.
  // Returns true if the GPU meets the minimum compute capability (SM 1.0).
  bool PrintNppInfo(int argc, char *argv[])
  {
    const NppLibraryVersion *lib_ver = nppGetLibVersion();
    std::cout << "NPP Library Version " << lib_ver->major << "." << lib_ver->minor
              << "." << lib_ver->build << "\n";

    int driver_version = 0;
    int runtime_version = 0;
    cudaDriverGetVersion(&driver_version);
    cudaRuntimeGetVersion(&runtime_version);

    std::cout << "  CUDA Driver  Version: " << driver_version / 1000 << "."
              << (driver_version % 100) / 10 << "\n";
    std::cout << "  CUDA Runtime Version: " << runtime_version / 1000 << "."
              << (runtime_version % 100) / 10 << "\n";

    return checkCudaCapabilities(1, 0);
  }

  // Loads an image from disk via FreeImage and uploads it to the GPU as an
  // 8-bit 1-channel grayscale image (npp::ImageNPP_8u_C1).
  // Note: Output parameters use pointers per Google C++ Style Guide.
  void LoadAsGrayscaleGpu(const std::string &path,
                          npp::ImageNPP_8u_C1 *out_dev_gray)
  {
    // Detect file format from magic bytes first, falling back to file extension.
    FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(path.c_str(), 0);
    if (fif == FIF_UNKNOWN)
    {
      fif = FreeImage_GetFIFFromFilename(path.c_str());
    }
    if (fif == FIF_UNKNOWN || !FreeImage_FIFSupportsReading(fif))
    {
      throw std::runtime_error("Unsupported image format: " + path);
    }

    ScopedBitmap dib(FreeImage_Load(fif, path.c_str(), 0));
    if (!dib)
    {
      throw std::runtime_error("Failed to load image: " + path);
    }

    const unsigned int width = FreeImage_GetWidth(dib.get());
    const unsigned int height = FreeImage_GetHeight(dib.get());
    const unsigned int bpp = FreeImage_GetBPP(dib.get());

    // Fast path: If the input is already 8-bit grayscale, copy directly to GPU.
    if (bpp == 8 && FreeImage_GetColorType(dib.get()) == FIC_MINISBLACK)
    {
      npp::ImageCPU_8u_C1 host_gray(width, height);
      for (unsigned int y = 0; y < height; ++y)
      {
        // FreeImage stores scanlines bottom-to-top; flip vertically to top-down.
        const BYTE *src_row = FreeImage_GetScanLine(dib.get(), height - 1 - y);
        std::memcpy(host_gray.data() + y * host_gray.pitch(), src_row, width);
      }
      npp::ImageNPP_8u_C1 tmp_gray(host_gray);
      out_dev_gray->swap(tmp_gray);
      return;
    }

    // Color path: Standardize to 24-bit BGR on the host, upload to the GPU,
    // and perform hardware-accelerated color-to-grayscale conversion via NPP.
    ScopedBitmap dib24(FreeImage_ConvertTo24Bits(dib.get()));
    dib.reset();
    if (!dib24)
    {
      throw std::runtime_error("Failed to convert image to 24-bit: " + path);
    }

    npp::ImageCPU_8u_C3 host_bgr(width, height);
    for (unsigned int y = 0; y < height; ++y)
    {
      const BYTE *src_row = FreeImage_GetScanLine(dib24.get(), height - 1 - y);
      std::memcpy(host_bgr.data() + y * host_bgr.pitch(), src_row, width * 3);
    }
    dib24.reset();

    npp::ImageNPP_8u_C3 dev_bgr(host_bgr);
    npp::ImageNPP_8u_C1 tmp_gray(width, height);
    const NppiSize size = {static_cast<int>(width), static_cast<int>(height)};

    // ITU-R BT.601 luminance weights ordered for FreeImage's BGR byte layout.
    const Npp32f kBgrWeights[3] = {0.114f, 0.587f, 0.299f};
    NPP_CHECK_NPP(nppiColorToGray_8u_C3C1R(dev_bgr.data(), dev_bgr.pitch(),
                                           tmp_gray.data(), tmp_gray.pitch(),
                                           size, kBgrWeights));
    out_dev_gray->swap(tmp_gray);
  }

  // Saves an 8-bit grayscale host image buffer as an uncompressed TIFF file.
  void SaveAsTiff(const std::string &path, const npp::ImageCPU_8u_C1 &host_img)
  {
    const unsigned int width = host_img.width();
    const unsigned int height = host_img.height();

    ScopedBitmap dib(FreeImage_Allocate(width, height, 8));
    if (!dib)
    {
      throw std::runtime_error("Failed to allocate FreeImage bitmap for: " +
                               path);
    }

    for (unsigned int y = 0; y < height; ++y)
    {
      // Flip rows back from top-down memory order to FreeImage's bottom-up order.
      BYTE *dst_row = FreeImage_GetScanLine(dib.get(), height - 1 - y);
      std::memcpy(dst_row, host_img.data() + y * host_img.pitch(), width);
    }

    if (!FreeImage_Save(FIF_TIFF, dib.get(), path.c_str(), TIFF_NONE))
    {
      throw std::runtime_error("Failed to save TIFF image: " + path);
    }
  }
  // Prompts the user via standard input for a valid sharpening degree in.
  // Re-prompts until valid numeric input within bounds is provided.
  float PromptSharpeningDegree()
  {
    float degree = 0.0f;
    while (true)
    {
      std::cout << "Please specify the degree of sharpening "
                << "(0 = no sharpening; 6 = extreme sharpening): ";
      if (std::cin >> degree && degree >= kMinSharpenDegree &&
          degree <= kMaxSharpenDegree)
      {
        return degree;
      }
      std::cerr << "Invalid input. Please enter a number between 0 and 6.\n";
      std::cin.clear();
      std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
  }

  // Formats the output file path as: <output_dir>/<stem>_512_sharp<alpha>.tiff
  std::string BuildOutputPath(const fs::path &output_dir,
                              const fs::path &input_file, float alpha)
  {
    std::ostringstream alpha_stream;
    alpha_stream << std::defaultfloat << alpha;
    const std::string filename = input_file.stem().string() + "_512_sharp" +
                                 alpha_stream.str() + ".tiff";
    return (output_dir / filename).string();
  }

  // Runs the complete GPU pipeline for a single image:
  // 1. Load & convert to grayscale on GPU
  // 2. Resize to 512x512 using bilinear interpolation
  // 3. Apply 3x3 Laplacian edge sharpening (if alpha > 0)
  // 4. Download result to host and save as TIFF
  void ProcessSingleImage(const std::string &in_path, const std::string &out_path,
                          float alpha, const Npp32f *d_kernel)
  {
    std::cout << "Processing: " << in_path << " -> " << out_path << "\n";

    // Step 1: Load image and ensure 1-channel 8-bit grayscale on the GPU.
    npp::ImageNPP_8u_C1 dev_src;
    LoadAsGrayscaleGpu(in_path, &dev_src);

    // Step 2: Resize to 512x512 on the GPU using bilinear interpolation.
    npp::ImageNPP_8u_C1 dev_resized(kTargetWidth, kTargetHeight);
    const NppiSize src_size = {static_cast<int>(dev_src.width()),
                               static_cast<int>(dev_src.height())};
    const NppiRect src_roi = {0, 0, static_cast<int>(dev_src.width()),
                              static_cast<int>(dev_src.height())};
    const NppiSize dst_size = {kTargetWidth, kTargetHeight};
    const NppiRect dst_roi = {0, 0, kTargetWidth, kTargetHeight};

    NPP_CHECK_NPP(nppiResize_8u_C1R(dev_src.data(), dev_src.pitch(), src_size,
                                    src_roi, dev_resized.data(),
                                    dev_resized.pitch(), dst_size, dst_roi,
                                    NPPI_INTER_LINEAR));

    // Step 3: Apply 3x3 sharpening convolution if alpha > 0.
    npp::ImageCPU_8u_C1 host_dst(dev_resized.size());

    if (alpha > 0.0f && d_kernel != nullptr)
    {
      // Copy the resized image first so the 1-pixel outer border remains intact,
      // because nppiFilter32f_8u_C1R requires a 1-pixel halo around its ROI.
      npp::ImageNPP_8u_C1 dev_sharpened(kTargetWidth, kTargetHeight);
      checkCudaErrors(cudaMemcpy2D(
          dev_sharpened.data(), dev_sharpened.pitch(), dev_resized.data(),
          dev_resized.pitch(), kTargetWidth * sizeof(Npp8u), kTargetHeight,
          cudaMemcpyDeviceToDevice));

      // Offset both source and destination pointers by (1 row, 1 column) to
      // filter the interior 510x510 region safely without out-of-bounds reads.
      const NppiSize filter_roi = {kTargetWidth - 2, kTargetHeight - 2};
      const NppiSize kernel_size = {3, 3};
      const NppiPoint anchor = {1, 1};

      const Npp8u *src_interior = dev_resized.data() + dev_resized.pitch() + 1;
      Npp8u *dst_interior = dev_sharpened.data() + dev_sharpened.pitch() + 1;

      NPP_CHECK_NPP(nppiFilter32f_8u_C1R(src_interior, dev_resized.pitch(),
                                         dst_interior, dev_sharpened.pitch(),
                                         filter_roi, d_kernel, kernel_size,
                                         anchor));

      // Transfer the sharpened GPU image back to pitched host memory.
      dev_sharpened.copyTo(host_dst.data(), host_dst.pitch());
    }
    else
    {
      // No sharpening requested (alpha == 0): transfer resized image directly.
      dev_resized.copyTo(host_dst.data(), host_dst.pitch());
    }

    // Step 4: Save the final 512x512 grayscale buffer to disk as a TIFF.
    SaveAsTiff(out_path, host_dst);
  }

} // namespace

int main(int argc, char *argv[])
{
  std::cout << argv[0] << " Starting...\n\n";

  try
  {
    // Select the best available CUDA GPU and verify hardware compatibility.
    findCudaDevice(argc, const_cast<const char **>(argv));
    if (!PrintNppInfo(argc, argv))
    {
      return EXIT_SUCCESS;
    }

    // Ask the user for the sharpening intensity (0 to 6).
    const float alpha = PromptSharpeningDegree();
    std::cout << "Using sharpening degree: " << alpha << "\n\n";

    const fs::path input_dir = "./input_images";
    const fs::path output_dir = "./output_images";

    if (!fs::exists(input_dir) || !fs::is_directory(input_dir))
    {
      std::cerr << "Input directory not found: " << input_dir << "\n";
      return EXIT_FAILURE;
    }

    fs::create_directories(output_dir);

    // Construct a 4-neighbor Laplacian sharpening kernel parameterized by alpha.
    // All weights sum to 1.0f so the overall image brightness stays unchanged:
    //   [   0,      -alpha,     0   ]
    //   [ -alpha, 1 + 4*alpha, -alpha ]
    //   [   0,      -alpha,     0   ]
    const Npp32f host_kernel[9] = {
        0.0f, -alpha, 0.0f,
        -alpha, 1.0f + 4.0f * alpha, -alpha,
        0.0f, -alpha, 0.0f};

    // Upload the 3x3 kernel to GPU device memory once and reuse across all files.
    ScopedCudaFloat dev_kernel;
    if (alpha > 0.0f)
    {
      Npp32f *raw_kernel = nullptr;
      checkCudaErrors(cudaMalloc(reinterpret_cast<void **>(&raw_kernel),
                                 9 * sizeof(Npp32f)));
      dev_kernel.reset(raw_kernel);
      checkCudaErrors(cudaMemcpy(dev_kernel.get(), host_kernel,
                                 9 * sizeof(Npp32f), cudaMemcpyHostToDevice));
    }

    // Iterate over every regular file in ./input_images and process it.
    for (const auto &entry : fs::directory_iterator(input_dir))
    {
      if (!entry.is_regular_file())
      {
        continue;
      }

      const std::string in_path = entry.path().string();
      const std::string out_path =
          BuildOutputPath(output_dir, entry.path(), alpha);
      ProcessSingleImage(in_path, out_path, alpha, dev_kernel.get());
    }

    std::cout << "\nAll images processed successfully.\n";
    return EXIT_SUCCESS;
  }
  catch (const npp::Exception &exception)
  {
    std::cerr << "Program error! The following exception occurred:\n"
              << exception << "\nAborting.\n";
    return EXIT_FAILURE;
  }
  catch (const std::exception &exception)
  {
    std::cerr << "Standard exception: " << exception.what() << "\n";
    return EXIT_FAILURE;
  }
  catch (...)
  {
    std::cerr << "Unknown exception occurred. Aborting.\n";
    return EXIT_FAILURE;
  }
}
