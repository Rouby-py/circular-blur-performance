```powershell
java sequential\CircularBlur.java data\input.jpg
.\sequential\CircularBlurSequential.exe data\input.jpg

javac -d threaded sequential\CircularBlur.java threaded\CircularBlurThreaded.java
java -cp threaded CircularBlurThreaded data\input.jpg

foreach ($ranks in 1,2,4,8) {
    mpiexec -n $ranks .\mpi\CircularBlurMPI.exe data\input.jpg
}

.\opencl\CircularBlurOpenCL.exe data\input.jpg
```
