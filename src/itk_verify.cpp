#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include "itkAdaptiveHistogramEqualizationImageFilter.h"
#include "itkImage.h"
#include "itkImageFileReader.h"
#include "itkImageFileWriter.h"
#include "itkImportImageFilter.h"
#include "itkPNGImageIOFactory.h"
#include "itkJPEGImageIOFactory.h"
#include "ahe.h"
#include "utils.h"


constexpr unsigned int Dimension = 2;
using PixelType = unsigned char; // uint8_t
using ImageType = itk::Image<PixelType, Dimension>;

struct AheImplementation {
    const char* name;
    ahe_func function;
};

#define AHE_VERIFY_ENTRY(function, name) {name, function},
const AheImplementation kAheImplementations[] = {
    AHE_IMPLEMENTATIONS(AHE_VERIFY_ENTRY)
};
#undef AHE_VERIFY_ENTRY
constexpr size_t kNumAheImplementations =
    sizeof(kAheImplementations) / sizeof(kAheImplementations[0]);

void PrintUsage(const char* program) {
    std::cerr << "Usage:\n";
    std::cerr << "  " << program << " <InputImage> <OutputDir> <Radius> <G> [--save-images|--no-save] [--all-implementations|--last-only]\n";
    std::cerr << "  " << program << " --random <Rows> <Cols> <OutputDir> <Radius> <G> [Seed] [Cases]\n";
}

int ParseIntArg(const char* value, const std::string& name, int min_value) {
    std::string text(value);
    size_t parsed = 0;
    long result = 0;

    try {
        result = std::stol(text, &parsed);
    } catch (const std::exception&) {
        std::cerr << "Error: " << name << " must be an integer\n";
        exit(EXIT_FAILURE);
    }

    if (parsed != text.size() ||
        result < min_value ||
        result > std::numeric_limits<int>::max()) {
        std::cerr << "Error: " << name << " must be an integer >= " << min_value << "\n";
        exit(EXIT_FAILURE);
    }

    return static_cast<int>(result);
}

uint32_t ParseSeedArg(const char* value) {
    std::string text(value);
    size_t parsed = 0;
    unsigned long result = 0;

    try {
        result = std::stoul(text, &parsed);
    } catch (const std::exception&) {
        std::cerr << "Error: seed must be an unsigned integer\n";
        exit(EXIT_FAILURE);
    }

    if (parsed != text.size() || result > std::numeric_limits<uint32_t>::max()) {
        std::cerr << "Error: seed must fit in uint32_t\n";
        exit(EXIT_FAILURE);
    }

    return static_cast<uint32_t>(result);
}

std::string SanitizeName(const std::string& name) {
    std::string out;
    out.reserve(name.size());
    for (char ch : name) {
        if ((ch >= 'a' && ch <= 'z') ||
            (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9')) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        } else if (!out.empty() && out.back() != '_') {
            out.push_back('_');
        }
    }
    if (!out.empty() && out.back() == '_') out.pop_back();
    return out.empty() ? "implementation" : out;
}

void ForceFullDynamicRange(ImageType::Pointer image, uint64_t G) {
    uint8_t* buffer = image->GetBufferPointer();
    size_t total_pixels = image->GetLargestPossibleRegion().GetNumberOfPixels();

    // ITK scales using the image min/max; the C implementation assumes [0, G-1].
    if (total_pixels > 0) buffer[0] = 0;
    if (total_pixels > 1) buffer[1] = static_cast<uint8_t>(G - 1);
}

ImageType::Pointer AllocateImage(int N, int M) {
    ImageType::Pointer image = ImageType::New();

    ImageType::SizeType size;
    size[0] = M; // Width
    size[1] = N; // Height

    ImageType::IndexType start;
    start.Fill(0);

    ImageType::RegionType region;
    region.SetIndex(start);
    region.SetSize(size);

    ImageType::SpacingType spacing;
    spacing.Fill(1.0);

    ImageType::PointType origin;
    origin.Fill(0.0);

    image->SetRegions(region);
    image->SetSpacing(spacing);
    image->SetOrigin(origin);
    image->Allocate();

    return image;
}

ImageType::Pointer LoadAndTweakImage(const std::string& filename, uint64_t G) {
    using ReaderType = itk::ImageFileReader<ImageType>;
    auto reader = ReaderType::New();
    reader->SetFileName(filename);
    
    try {
        reader->Update();
    } catch (const itk::ExceptionObject& error) {
        std::cerr << "Error reading image: " << error << std::endl;
        exit(EXIT_FAILURE);
    }

    ImageType::Pointer image = reader->GetOutput();
    image->DisconnectPipeline(); 
    ForceFullDynamicRange(image, G);

    return image;
}

ImageType::Pointer MakeRandomImage(int N, int M, uint64_t G, uint32_t seed) {
    ImageType::Pointer image = AllocateImage(N, M);
    uint8_t* buffer = image->GetBufferPointer();
    size_t total_pixels = image->GetLargestPossibleRegion().GetNumberOfPixels();

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> distribution(0, G - 1);

    for (size_t i = 0; i < total_pixels; ++i) {
        buffer[i] = static_cast<uint8_t>(distribution(rng));
    }

    ForceFullDynamicRange(image, G);
    return image;
}

void SaveRawBufferToImage(const std::string& filename, uint8_t* buffer, int N, int M) {
    using ImportFilterType = itk::ImportImageFilter<PixelType, Dimension>;
    auto importFilter = ImportFilterType::New();
    
    ImportFilterType::SizeType size;
    size[0] = M; // Width
    size[1] = N; // Height
    
    ImportFilterType::IndexType start;
    start.Fill(0);
    
    ImportFilterType::RegionType importRegion;
    importRegion.SetIndex(start);
    importRegion.SetSize(size);
    importFilter->SetRegion(importRegion);
    
    // false means ITK won't try to free() our std::vector memory
    importFilter->SetImportPointer(buffer, (size_t)N * M, false);

    using WriterType = itk::ImageFileWriter<ImageType>;
    auto writer = WriterType::New();
    writer->SetFileName(filename);
    writer->SetInput(importFilter->GetOutput());
    
    try {
        writer->Update();
    } catch (const itk::ExceptionObject& error) {
        std::cerr << "Error writing image: " << error << std::endl;
        exit(EXIT_FAILURE);
    }
}

std::vector<uint8_t> RunItkAhe(ImageType::Pointer image, int R, int N, int M) {
    using AHEFilterType = itk::AdaptiveHistogramEqualizationImageFilter<ImageType>;
    auto aheFilter = AHEFilterType::New();

    aheFilter->SetAlpha(0.0); 
    aheFilter->SetBeta(0.0);

    ImageType::SizeType radius;
    radius.Fill(R);
    aheFilter->SetRadius(radius);
    aheFilter->SetInput(image);

    try {
        aheFilter->Update();
    } catch (const itk::ExceptionObject& error) {
        std::cerr << "ITK Filter Error: " << error << std::endl;
        exit(EXIT_FAILURE);
    }

    uint8_t* itk_output_buffer = aheFilter->GetOutput()->GetBufferPointer();
    size_t total_pixels = static_cast<size_t>(N) * static_cast<size_t>(M);
    return std::vector<uint8_t>(itk_output_buffer, itk_output_buffer + total_pixels);
}

int RunVerification(ImageType::Pointer image,
                    const std::string& outputPrefix,
                    int R,
                    uint64_t G,
                    bool saveInput,
                    bool saveOutputs,
                    bool verifyLastOnly) {
    uint8_t* input_buffer = image->GetBufferPointer();

    int N = image->GetLargestPossibleRegion().GetSize()[1];
    int M = image->GetLargestPossibleRegion().GetSize()[0];
    size_t total_pixels = static_cast<size_t>(N) * static_cast<size_t>(M);
    std::cout << "Image ready: " << N << "x" << M << "\n";

    // run baseline AHE from ITK lib
    std::vector<uint8_t> itk_output_buffer = RunItkAhe(image, R, N, M);

    std::vector<uint8_t> my_output_buffer(total_pixels, 0);
    std::vector<uint64_t> hist(G, 0); // histogram buffer for AHE
    int failed_implementations = 0;
    
    // save outputs for visual inspection
    if (saveInput) {
        std::string inputOutPath = outputPrefix + "_input.png";
        SaveRawBufferToImage(inputOutPath, input_buffer, N, M);
        std::cout << "Saved input image to: " << inputOutPath << "\n";
    }

    if (saveOutputs) {
        std::string itkOutPath = outputPrefix + "_itk.png";
        SaveRawBufferToImage(itkOutPath, itk_output_buffer.data(), N, M);
        std::cout << "Saved ITK baseline output to: " << itkOutPath << "\n";
    }

    size_t begin_impl = verifyLastOnly ? (kNumAheImplementations - 1) : 0;
    size_t end_impl = kNumAheImplementations;

    if (verifyLastOnly) {
        std::cout << "Verifying only the last registered implementation: "
                  << kAheImplementations[begin_impl].name << "\n";
    }

    for (size_t impl_idx = begin_impl; impl_idx < end_impl; ++impl_idx) {
        const AheImplementation& impl = kAheImplementations[impl_idx];
        std::fill(my_output_buffer.begin(), my_output_buffer.end(), 0);
        std::fill(hist.begin(), hist.end(), 0);

        impl.function(input_buffer, my_output_buffer.data(), hist.data(), N, M, R, G);

        std::cout << "=> Comparing " << impl.name << " vs ITK baseline...\n";
        int differences = compare_buffers(my_output_buffer.data(), itk_output_buffer.data(), N, M, R);

        if (saveOutputs) {
            std::string customOutPath = outputPrefix + "_" + SanitizeName(impl.name) + ".png";
            SaveRawBufferToImage(customOutPath, my_output_buffer.data(), N, M);
            std::cout << "Saved " << impl.name << " output to: " << customOutPath << "\n";
        }

        if (differences == 0) {
            std::cout << impl.name << " result: PASS\n";
        } else {
            ++failed_implementations;
            std::cout << impl.name << " result: FAIL with "
                      << differences << " differing pixels\n";
        }
        std::cout << "\n";
    }

    std::cout << "---------------- Implementation Verification Summary ----------------\n";
    std::cout << "Checked implementations: " << (end_impl - begin_impl) << "\n";
    std::cout << "Failed implementations: " << failed_implementations << "\n";

    return failed_implementations;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        PrintUsage(argv[0]);
        return EXIT_FAILURE;
    }

    itk::PNGImageIOFactory::RegisterOneFactory();
    itk::JPEGImageIOFactory::RegisterOneFactory();

    std::string mode = argv[1];
    if (mode == "--random" || mode == "random") {
        if (argc < 7 || argc > 9) {
            PrintUsage(argv[0]);
            return EXIT_FAILURE;
        }

        int N = ParseIntArg(argv[2], "rows", 1);
        int M = ParseIntArg(argv[3], "cols", 1);
        std::string outputDir = argv[4];
        int R = ParseIntArg(argv[5], "radius", 0);
        uint64_t G = ParseIntArg(argv[6], "G", 1);
        uint32_t seed = (argc >= 8) ? ParseSeedArg(argv[7]) : 0;
        int cases = (argc >= 9) ? ParseIntArg(argv[8], "cases", 1) : 1;

        if (G != 256) {
            std::cerr << "Error: this uint8_t implementation requires G = 256\n";
            return EXIT_FAILURE;
        }

        if (static_cast<size_t>(N) * static_cast<size_t>(M) < 2) {
            std::cerr << "Error: random verification needs at least two pixels to force full dynamic range\n";
            return EXIT_FAILURE;
        }

        int passed_cases = 0;
        int failed_cases = 0;
        uint64_t total_failures = 0;
        for (int case_idx = 0; case_idx < cases; ++case_idx) {
            uint32_t case_seed = seed + static_cast<uint32_t>(case_idx);
            std::cout << "Generating random image case " << (case_idx + 1)
                      << "/" << cases << " with seed " << case_seed << "\n";

            ImageType::Pointer image = MakeRandomImage(N, M, G, case_seed);
            std::string suffix = (cases == 1) ? "" : "_case_" + std::to_string(case_idx + 1);
            std::string outputPrefix = outputDir + "/itk_verify_random" + suffix;
            bool saveImages = (cases == 1);
            int failures = RunVerification(image, outputPrefix, R, G, saveImages, saveImages, false);
            if (failures == 0) {
                ++passed_cases;
                std::cout << "Case " << (case_idx + 1) << " result: PASS\n";
            } else {
                ++failed_cases;
                total_failures += static_cast<uint64_t>(failures);
                std::cout << "Case " << (case_idx + 1) << " result: FAIL with "
                          << failures << " failing implementation(s)\n";
            }
            std::cout << "\n";
        }

        std::cout << "---------------- Random Verification Summary ----------------\n";
        std::cout << "Passed cases: " << passed_cases << "/" << cases << "\n";
        std::cout << "Failed cases: " << failed_cases << "/" << cases << "\n";
        if (failed_cases == 0) {
            std::cout << "Result: all random verification cases passed.\n";
        } else {
            std::cout << "Result: random verification failed with "
                      << total_failures << " total failing implementation checks.\n";
        }

        return (failed_cases == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    if (argc < 5 || argc > 7) {
        PrintUsage(argv[0]);
        return EXIT_FAILURE;
    }

    std::string inputFilename = argv[1];
    std::string outputDir = argv[2];
    int R = ParseIntArg(argv[3], "radius", 0);
    uint64_t G = ParseIntArg(argv[4], "G", 1);
    bool saveImages = true;
    bool verifyLastOnly = false;

    for (int arg_idx = 5; arg_idx < argc; ++arg_idx) {
        std::string modeArg = argv[arg_idx];
        if (modeArg == "--no-save") {
            saveImages = false;
        } else if (modeArg == "--save-images") {
            saveImages = true;
        } else if (modeArg == "--last-only") {
            verifyLastOnly = true;
        } else if (modeArg == "--all-implementations") {
            verifyLastOnly = false;
        } else {
            PrintUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    if (G != 256) {
        std::cerr << "Error: this uint8_t implementation requires G = 256\n";
        return EXIT_FAILURE;
    } 

    ImageType::Pointer image = LoadAndTweakImage(inputFilename, G);
    int failures = RunVerification(image, outputDir + "/itk_verify", R, G, false, saveImages, verifyLastOnly);
    return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
