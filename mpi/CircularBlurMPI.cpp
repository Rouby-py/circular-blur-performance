#include "../sequential/CircularBlurCommon.hpp"

#include <mpi.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

struct Trial {
    std::vector<Pixel> pixels;
    double milliseconds;
};

Trial runBlur(Image& image, int radius, int rank, const std::vector<int>& rowStarts,
              const std::vector<int>& counts, const std::vector<int>& displacements) {
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    MPI_Bcast(image.pixels.data(), static_cast<int>(image.pixels.size() * sizeof(Pixel)),
              MPI_BYTE, 0, MPI_COMM_WORLD);

    auto local = blurRows(image, radius, rowStarts[rank], rowStarts[rank + 1]);
    std::vector<Pixel> result;
    if (rank == 0) {
        result.resize(image.pixels.size());
    }
    MPI_Gatherv(local.data(), counts[rank], MPI_BYTE, result.data(), counts.data(),
                displacements.data(), MPI_BYTE, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed = MPI_Wtime() - start;
    double maximum = 0;
    MPI_Reduce(&elapsed, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return {std::move(result), maximum * 1000};
}

void benchmark(const char* path, int rank, int rankCount) {
    Image image;
    if (rank == 0) {
        image = readJpeg(path);
        if (image.pixels.size() > std::numeric_limits<int>::max() / sizeof(Pixel)) {
            throw std::runtime_error("Image is too large for MPI byte counts");
        }
    }
    std::array<int, 2> dimensions{image.width, image.height};
    MPI_Bcast(dimensions.data(), 2, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) {
        image.width = dimensions[0];
        image.height = dimensions[1];
        image.pixels.resize(static_cast<std::size_t>(image.width) * image.height);
    }

    std::vector<int> rowStarts(rankCount + 1);
    for (int worker = 0; worker <= rankCount; ++worker) {
        rowStarts[worker] = static_cast<std::int64_t>(image.height) * worker / rankCount;
    }
    const int rowBytes = image.width * sizeof(Pixel);
    std::vector<int> counts(rankCount);
    std::vector<int> displacements(rankCount);
    for (int worker = 0; worker < rankCount; ++worker) {
        counts[worker] = (rowStarts[worker + 1] - rowStarts[worker]) * rowBytes;
        displacements[worker] = rowStarts[worker] * rowBytes;
    }

    if (rank == 0) {
        printBenchmarkHeader(image, "Ranks | ");
    }
    for (int radius : blurRadii) {
        const auto reference = runBlur(image, radius, rank, rowStarts, counts, displacements);
        TrialTimes times{};
        for (double& time : times) {
            const auto trial = runBlur(image, radius, rank, rowStarts, counts, displacements);
            if (rank == 0) {
                verifyResult(reference.pixels, trial.pixels);
            }
            time = trial.milliseconds;
        }
        if (rank == 0) {
            std::cout << rankCount << " | ";
            printTrials(radius, times, reference.pixels);
        }
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank;
    int rankCount;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &rankCount);

    if (argc != 2) {
        if (rank == 0) {
            std::cerr << "Usage: mpiexec -n <ranks> CircularBlurMPI.exe <input.jpg>\n";
        }
        MPI_Finalize();
        return 2;
    }
    try {
        benchmark(argv[1], rank, rankCount);
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << ": " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
}
