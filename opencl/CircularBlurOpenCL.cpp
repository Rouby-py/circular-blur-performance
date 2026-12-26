#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>

#include "../sequential/CircularBlurCommon.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

using WorkGroup = std::array<std::size_t, 2>;

struct GpuTimes {
    double kernel;
    double transfers;
    double total;
};

void check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (OpenCL " +
                                 std::to_string(status) + ")");
    }
}

template <typename Handle, typename Release>
auto own(Handle handle, Release release) {
    return std::unique_ptr<std::remove_pointer_t<Handle>, Release>(handle, release);
}

cl_device_id selectGpu() {
    cl_uint count;
    check(clGetPlatformIDs(0, nullptr, &count), "Find OpenCL platforms");
    std::vector<cl_platform_id> platforms(count);
    if (!platforms.empty()) {
        check(clGetPlatformIDs(count, platforms.data(), nullptr), "List OpenCL platforms");
    }
    for (auto platform : platforms) {
        cl_device_id device;
        const cl_int status = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
        if (status != CL_DEVICE_NOT_FOUND) {
            check(status, "Select OpenCL GPU");
            return device;
        }
    }
    throw std::runtime_error("No OpenCL GPU found");
}

std::string gpuName(cl_device_id device) {
    char name[256]{};
    if (clGetDeviceInfo(device, CL_DEVICE_BOARD_NAME_AMD, sizeof(name), name, nullptr) != CL_SUCCESS) {
        check(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr), "Read GPU name");
    }
    return name;
}

auto buildProgram(cl_context context, cl_device_id device, const std::filesystem::path& kernelPath) {
    std::ifstream file(kernelPath);
    if (!file) {
        throw std::runtime_error("Could not open kernel source: " + kernelPath.string());
    }
    const std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    const char* text = source.c_str();
    cl_int status;
    auto program = own(clCreateProgramWithSource(context, 1, &text, nullptr, &status), clReleaseProgram);
    check(status, "Create OpenCL program");
    status = clBuildProgram(program.get(), 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
    if (status != CL_SUCCESS) {
        std::size_t size = 0;
        clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
        std::string log(size, '\0');
        if (size != 0) {
            clGetProgramBuildInfo(program.get(), device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
        }
        std::cerr << log << '\n';
        check(status, "Build circular blur kernel");
    }
    return program;
}

auto makeBuffer(cl_context context, cl_mem_flags flags, std::size_t bytes) {
    cl_int status;
    auto buffer = own(clCreateBuffer(context, flags, bytes, nullptr, &status), clReleaseMemObject);
    check(status, "Allocate GPU buffer");
    return buffer;
}

template <typename Value>
void setArg(cl_kernel kernel, cl_uint index, const Value& value) {
    check(clSetKernelArg(kernel, index, sizeof(value), &value), "Set kernel argument");
}

auto upload(cl_command_queue queue, cl_mem buffer, const void* source, std::size_t bytes) {
    cl_event event;
    check(clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes, source, 0, nullptr, &event),
          "Upload GPU buffer");
    return own(event, clReleaseEvent);
}

double eventMilliseconds(cl_event event) {
    cl_ulong start;
    cl_ulong end;
    check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr),
          "Read OpenCL event start");
    check(clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr),
          "Read OpenCL event end");
    return (end - start) / 1'000'000.0;
}

GpuTimes runBlur(cl_command_queue queue, cl_kernel kernel, cl_mem input, cl_mem output, cl_mem widths,
                 const Image& image, const std::vector<int>& halfWidths,
                 const WorkGroup& local, std::vector<Pixel>& result) {
    const WorkGroup global{
        (image.width + local[0] - 1) / local[0] * local[0],
        (image.height + local[1] - 1) / local[1] * local[1]};
    const std::size_t bytes = image.pixels.size() * sizeof(Pixel);

    const auto start = std::chrono::steady_clock::now();
    auto imageUpload = upload(queue, input, image.pixels.data(), bytes);
    auto widthsUpload = upload(queue, widths, halfWidths.data(), halfWidths.size() * sizeof(int));

    cl_event event;
    check(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global.data(), local.data(), 0, nullptr, &event),
          "Run blur kernel");
    auto kernelEvent = own(event, clReleaseEvent);
    check(clEnqueueReadBuffer(queue, output, CL_TRUE, 0, bytes, result.data(), 0, nullptr, &event),
          "Download blurred image");
    const auto elapsed = std::chrono::steady_clock::now() - start;
    auto readEvent = own(event, clReleaseEvent);

    return {eventMilliseconds(kernelEvent.get()),
            eventMilliseconds(imageUpload.get()) + eventMilliseconds(widthsUpload.get()) +
                eventMilliseconds(readEvent.get()),
            std::chrono::duration<double, std::milli>(elapsed).count()};
}

void printTimes(int radius, const WorkGroup& group, const char* metric, const TrialTimes& times) {
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::cout << std::fixed << std::setprecision(3) << radius << " | " << group[0] << 'x' << group[1]
              << " | " << metric;
    for (double time : times) {
        std::cout << " | " << time;
    }
    std::cout << " | " << sorted[1] << " | " << sorted[0] << '-' << sorted[2] << std::endl;
}

std::vector<WorkGroup> supportedGroups(cl_device_id device, cl_kernel kernel) {
    std::size_t maxGroup;
    cl_uint dimensions;
    check(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(maxGroup),
                                   &maxGroup, nullptr), "Read work-group limit");
    check(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(dimensions),
                          &dimensions, nullptr), "Read work-item dimensions");
    std::vector<std::size_t> maxItems(dimensions);
    check(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, maxItems.size() * sizeof(std::size_t),
                          maxItems.data(), nullptr), "Read work-item limits");
    std::vector<WorkGroup> groups;
    for (const WorkGroup group : {WorkGroup{8, 8}, WorkGroup{16, 8}, WorkGroup{16, 16}}) {
        if (dimensions >= 2 && group[0] <= maxItems[0] && group[1] <= maxItems[1] &&
            group[0] * group[1] <= maxGroup) {
            groups.push_back(group);
        } else {
            std::cout << "Skipping unsupported work-group " << group[0] << 'x' << group[1] << '\n';
        }
    }
    if (groups.empty()) {
        throw std::runtime_error("GPU does not support any of the benchmark work-group sizes");
    }
    return groups;
}

void benchmark(const char* path, const std::filesystem::path& kernelPath) {
    const auto image = readJpeg(path);
    if (image.pixels.size() > std::numeric_limits<cl_int>::max()) {
        throw std::runtime_error("Image is too large for kernel indices");
    }
    const auto device = selectGpu();
    std::cout << "GPU: " << gpuName(device) << '\n'
              << "Image: " << image.width << " x " << image.height << " pixels" << std::endl;

    cl_int status;
    auto context = own(clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status), clReleaseContext);
    check(status, "Create GPU context");
    auto queue = own(clCreateCommandQueue(context.get(), device, CL_QUEUE_PROFILING_ENABLE, &status),
                     clReleaseCommandQueue);
    check(status, "Create profiling queue");
    auto program = buildProgram(context.get(), device, kernelPath);
    auto kernel = own(clCreateKernel(program.get(), "circularBlur", &status), clReleaseKernel);
    check(status, "Create circular blur kernel");
    const auto groups = supportedGroups(device, kernel.get());

    const std::size_t bytes = image.pixels.size() * sizeof(Pixel);
    auto input = makeBuffer(context.get(), CL_MEM_READ_ONLY, bytes);
    auto output = makeBuffer(context.get(), CL_MEM_WRITE_ONLY, bytes);
    auto widths = makeBuffer(context.get(), CL_MEM_READ_ONLY, (blurRadii.back() + 1) * sizeof(int));
    setArg(kernel.get(), 0, input.get());
    setArg(kernel.get(), 1, output.get());
    setArg(kernel.get(), 2, widths.get());
    setArg(kernel.get(), 3, image.width);
    setArg(kernel.get(), 4, image.height);

    std::vector<Pixel> result(image.pixels.size());
    std::cout << "Radius | Work-group | Metric | Trial 1 (ms) | Trial 2 (ms) | Trial 3 (ms) | "
                 "Median (ms) | Min-max (ms)" << std::endl;
    for (int radius : blurRadii) {
        const auto reference = blurRows(image, radius, 0, image.height);
        const auto halfWidths = diskHalfWidths(radius);
        setArg(kernel.get(), 5, radius);

        for (const auto& group : groups) {
            runBlur(queue.get(), kernel.get(), input.get(), output.get(), widths.get(),
                    image, halfWidths, group, result);
            TrialTimes kernels{};
            TrialTimes transfers{};
            TrialTimes totals{};
            for (std::size_t trial = 0; trial < totals.size(); ++trial) {
                const auto time = runBlur(queue.get(), kernel.get(), input.get(), output.get(), widths.get(),
                                          image, halfWidths, group, result);
                verifyResult(reference, result);
                kernels[trial] = time.kernel;
                transfers[trial] = time.transfers;
                totals[trial] = time.total;
            }
            printTimes(radius, group, "kernel", kernels);
            printTimes(radius, group, "transfers", transfers);
            printTimes(radius, group, "total", totals);
        }
    }
    std::cout << "All timed GPU results matched the sequential C++ output pixel for pixel.\n";
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: CircularBlurOpenCL.exe <input.jpg>\n";
        return 2;
    }
    try {
        const auto kernelPath = std::filesystem::path(argv[0]).parent_path() / "CircularBlur.cl";
        benchmark(argv[1], kernelPath);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
