#include "CircularBlurCommon.hpp"

#include <chrono>
#include <exception>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: CircularBlurSequential.exe <input.jpg>\n";
        return 2;
    }

    try {
        const auto image = readJpeg(argv[1]);
        printBenchmarkHeader(image);

        for (int radius : blurRadii) {
            const auto reference = blurRows(image, radius, 0, image.height);
            TrialTimes times{};
            for (double& time : times) {
                const auto start = std::chrono::steady_clock::now();
                const auto result = blurRows(image, radius, 0, image.height);
                const auto elapsed = std::chrono::steady_clock::now() - start;
                time = std::chrono::duration<double, std::milli>(elapsed).count();
                verifyResult(reference, result);
            }
            printTrials(radius, times, reference);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
