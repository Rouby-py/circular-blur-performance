#include "CircularBlurCommon.hpp"

#include <turbojpeg.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>

Image readJpeg(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Could not open the input JPEG");
    }
    const std::vector<unsigned char> compressed{std::istreambuf_iterator<char>(file),
                                                std::istreambuf_iterator<char>()};
    if (compressed.empty() || compressed.size() > std::numeric_limits<unsigned long>::max()) {
        throw std::runtime_error("Invalid JPEG file size");
    }

    std::unique_ptr<void, decltype(&tjDestroy)> decoder(tjInitDecompress(), tjDestroy);
    if (!decoder) {
        throw std::runtime_error("Could not initialize the JPEG decoder");
    }

    Image image;
    int subsampling;
    int colorSpace;
    const auto fileSize = static_cast<unsigned long>(compressed.size());
    if (tjDecompressHeader3(decoder.get(), compressed.data(), fileSize, &image.width,
                            &image.height, &subsampling, &colorSpace) != 0) {
        throw std::runtime_error(tjGetErrorStr2(decoder.get()));
    }
    const auto pixelCount = static_cast<std::uint64_t>(image.width) * image.height;
    if (image.width <= 0 || image.height <= 0 || pixelCount > image.pixels.max_size()) {
        throw std::runtime_error("Invalid image dimensions");
    }

    image.pixels.resize(pixelCount);
    if (tjDecompress2(decoder.get(), compressed.data(), fileSize,
                      reinterpret_cast<unsigned char*>(image.pixels.data()), image.width, 0,
                      image.height, TJPF_RGB, TJFLAG_ACCURATEDCT) != 0) {
        throw std::runtime_error(tjGetErrorStr2(decoder.get()));
    }
    return image;
}

std::vector<int> diskHalfWidths(int radius) {
    std::vector<int> halfWidths(radius + 1);
    for (int offset = 0; offset <= radius; ++offset) {
        halfWidths[offset] = static_cast<int>(std::sqrt(radius * radius - offset * offset));
    }
    return halfWidths;
}

std::vector<Pixel> blurRows(const Image& image, int radius, int firstRow, int endRow) {
    const auto halfWidths = diskHalfWidths(radius);
    const int width = image.width;
    std::vector<Pixel> result(static_cast<std::size_t>(endRow - firstRow) * width);
    for (int y = firstRow; y < endRow; ++y) {
        const int top = std::max(0, y - radius);
        const int bottom = std::min(image.height - 1, y + radius);
        for (int x = 0; x < width; ++x) {
            std::uint64_t red = 0;
            std::uint64_t green = 0;
            std::uint64_t blue = 0;
            std::uint64_t count = 0;
            for (int row = top; row <= bottom; ++row) {
                const int halfWidth = halfWidths[std::abs(row - y)];
                const int left = std::max(0, x - halfWidth);
                const int right = std::min(width - 1, x + halfWidth);
                const Pixel* inputRow = image.pixels.data() + static_cast<std::size_t>(row) * width;
                for (int column = left; column <= right; ++column) {
                    red += inputRow[column].red;
                    green += inputRow[column].green;
                    blue += inputRow[column].blue;
                }
                count += right - left + 1;
            }
            result[static_cast<std::size_t>(y - firstRow) * width + x] = {
                static_cast<unsigned char>(red / count),
                static_cast<unsigned char>(green / count),
                static_cast<unsigned char>(blue / count)};
        }
    }
    return result;
}

static std::uint64_t checksum(const std::vector<Pixel>& pixels) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto* bytes = reinterpret_cast<const unsigned char*>(pixels.data());
    for (std::size_t i = 0; i < pixels.size() * sizeof(Pixel); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

void verifyResult(const std::vector<Pixel>& reference, const std::vector<Pixel>& result) {
    if (reference.size() != result.size() ||
        (!reference.empty() && std::memcmp(reference.data(), result.data(),
                                          reference.size() * sizeof(Pixel)) != 0)) {
        throw std::runtime_error("Blur result changed between trials");
    }
}

void printBenchmarkHeader(const Image& image, const char* prefix) {
    std::cout << "Image: " << image.width << " x " << image.height << " pixels\n"
              << prefix << "Radius | Trial 1 (ms) | Trial 2 (ms) | Trial 3 (ms) | Median (ms) | "
                 "Min-max (ms) | RGB checksum" << std::endl;
}

void printTrials(int radius, const TrialTimes& times, const std::vector<Pixel>& result) {
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::cout << std::fixed << std::setprecision(3) << radius;
    for (double time : times) {
        std::cout << " | " << time;
    }
    std::cout << " | " << sorted[1] << " | " << sorted[0] << '-' << sorted[2] << " | "
              << std::hex << std::setw(16) << std::setfill('0') << checksum(result)
              << std::dec << std::setfill(' ') << std::endl;
}
