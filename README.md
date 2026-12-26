# Circular Image Blur

All four versions apply the same RGB circular blur to `data/input.jpg` at radii 7, 11, and 15 pixels. Each benchmark prints three trials, the median, and the min-max range in milliseconds.

## Dependencies

- **Java versions** use JDK 21 with `java` and `javac` on `PATH`.
- **C++ versions** use the MSYS2 MinGW64 GCC toolchain with C++17 and libjpeg-turbo.
- **MPI** also uses the 64-bit Microsoft MPI runtime and SDK. The runtime provides `mpiexec`, and the SDK provides `MSMPI_INC` and `MSMPI_LIB64`.
- **OpenCL** also uses the OpenCL headers and a GPU driver with OpenCL support. The Windows driver provides the runtime used by the executable.

Install the C++ packages in the MSYS2 MinGW64 shell if needed.

```bash
pacman -S --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-libjpeg-turbo mingw-w64-x86_64-opencl-headers
```

## Build and run

Run the commands below in PowerShell from the project root. Set these paths once for the C++ builds, adjusting the MSYS2 path if needed.

```powershell
$mingw = 'C:\msys64\mingw64'
$cxx = "$mingw\bin\g++.exe"
$jpeg = "$mingw\lib\libturbojpeg.a"
```

### 1. Sequential CPU

```powershell
javac -d sequential sequential\CircularBlur.java
java -cp sequential CircularBlur data\input.jpg
```

Use this additional sequential C++ baseline when comparing with MPI or OpenCL.

```powershell
& $cxx -std=c++17 -O3 -static sequential\CircularBlurSequential.cpp `
    sequential\CircularBlurCommon.cpp $jpeg -o sequential\CircularBlurSequential.exe
.\sequential\CircularBlurSequential.exe data\input.jpg
```

### 2. Multithreaded Java

The benchmark runs with 1, 2, 4, and 8 threads. Both Java versions save one color PNG per radius beside the input image.

```powershell
javac -d threaded sequential\CircularBlur.java threaded\CircularBlurThreaded.java
java -cp threaded CircularBlurThreaded data\input.jpg
```

### 3. MPI C++

The loop runs the local benchmark with 1, 2, 4, and 8 ranks. The output stays in memory.

```powershell
& $cxx -std=c++17 -O3 -static -I ($env:MSMPI_INC.TrimEnd('\')) `
    mpi\CircularBlurMPI.cpp sequential\CircularBlurCommon.cpp `
    (Join-Path $env:MSMPI_LIB64 'msmpi.lib') $jpeg -o mpi\CircularBlurMPI.exe

foreach ($ranks in 1,2,4,8) {
    mpiexec -n $ranks .\mpi\CircularBlurMPI.exe data\input.jpg
}
```

### 4. OpenCL GPU

The benchmark tests 8×8, 16×8, and 16×16 work-groups where supported and reports kernel, transfer, and total times. The executable loads `CircularBlur.cl` from beside itself and keeps the output in memory.

```powershell
& $cxx -std=c++17 -O3 -static opencl\CircularBlurOpenCL.cpp `
    sequential\CircularBlurCommon.cpp $jpeg "$env:WINDIR\System32\OpenCL.dll" `
    -o opencl\CircularBlurOpenCL.exe
.\opencl\CircularBlurOpenCL.exe data\input.jpg
```

## Technical report and benchmark data

- [Technical report](report/Circular_Blur_Technical_Report.docx)
- [Raw local timings](report/raw_timings.csv) and [calculated metrics](report/calculated_metrics.csv)
- [Two-machine MPI timing template](report/network_mpi_timings.csv)

Use `python report/calculate_metrics.py` to recalculate the tables. To regenerate the figures, install matplotlib and add `--plots`.
