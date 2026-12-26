#pragma once

#include <array>
#include <vector>

struct Pixel {
    unsigned char red;
    unsigned char green;
    unsigned char blue;
};

static_assert(sizeof(Pixel) == 3);

struct Image {
    int width = 0;
    int height = 0;
    std::vector<Pixel> pixels;
};

inline constexpr std::array<int, 3> blurRadii{7, 11, 15};
using TrialTimes = std::array<double, 3>;

Image readJpeg(const char* path);
std::vector<int> diskHalfWidths(int radius);
std::vector<Pixel> blurRows(const Image& image, int radius, int firstRow, int endRow);
void verifyResult(const std::vector<Pixel>& reference, const std::vector<Pixel>& result);
void printBenchmarkHeader(const Image& image, const char* prefix = "");
void printTrials(int radius, const TrialTimes& times, const std::vector<Pixel>& result);
