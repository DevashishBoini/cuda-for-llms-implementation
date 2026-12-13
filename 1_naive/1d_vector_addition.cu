/*

To Compile -
nvcc <file_name>.cu -o <executable_name>

To Execute -
./<executable_name>

*/

#include "common.h"
using namespace std;


// ~~ Function names cant start with numbers
void _1d_vector_addition_cpu(const float* h_a, const float* h_b, float* h_c, const int n)
{
    for(int i = 0; i < n; i++) h_c[i] = h_a[i] + h_b[i];
}

__global__ void _1d_vector_addition_kernel(const float* d_a, const float* d_b, float* d_c, const int n)
{
    int globalThreadIdx = (blockIdx.x * blockDim.x) + threadIdx.x;
    
    // Bounds check: critical for correctness when n is not divisible by block size
    // Without this check, threads beyond n would access invalid memory
    // GPU memory access violations cause undefined behavior or crashes
    if(globalThreadIdx < n) d_c[globalThreadIdx] = d_a[globalThreadIdx] + d_b[globalThreadIdx];
}


int main()
{
    const int n=1'000'000;
    cout << "Vector addition of " << n << " elements." << endl;

    // CPU Logic

    // Allocating memory to host vectors.


    // ~~ malloc v/s cudaMallocHost
    float *h_a, *h_b, *h_c_cpu, *h_c_gpu;
    allocate_host(&h_a, n);
    allocate_host(&h_b, n);
    allocate_host(&h_c_cpu, n);
    allocate_host(&h_c_gpu, n);

    // Constructing Sample Input Data

    for(int i = 0; i < n; i++)
    {
        h_a[i] = static_cast<float>(i);
        h_b[i] = static_cast<float>(i * 2);
    }

    // Run CPU Version

    {
        Timer cpuTimer("CPU 1D Vector Addition");
        _1d_vector_addition_cpu(h_a, h_b, h_c_cpu, n);
    }

    // Allocate memory to device vectors.

    float *d_a, *d_b, *d_c; // ~~ float* d_a, d_b, d_c; is wrong, only d_a would be a pointer
    allocate_device(&d_a, n);
    allocate_device(&d_b, n);
    allocate_device(&d_c, n);

    // Copy Input data from host to device

    copy_to_device(d_a, h_a, n); 
    copy_to_device(d_b, h_b, n);

    // Define threadsPerBlock & blocksPerGrid

    int threadsPerBlock = 256;  // Standard block size (must be multiple of 32 for warp efficiency) ~~
    int blocksPerGrid = 1 + (n - 1) / threadsPerBlock; // (ceilng division)

    cout << "GPU: Launching " << blocksPerGrid << " blocks with " << threadsPerBlock << " threads per block" << endl;
    cout << "Total threads: " << blocksPerGrid * threadsPerBlock << endl;

    // Run GPU Version

    {
        Timer gpuTimer("GPU 1D Vector Addition");
        _1d_vector_addition_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);

        // Synchronization also reports errors from the asynchronous kernel launch.
        // waits for previously queued GPU work to finish and returns cudaSuccess if it succeeds, or an error code if it fails.
        CUDA_CHECK(cudaDeviceSynchronize()); 
    }

    // Copy Output Data from device to host

    copy_to_host(h_c_gpu, d_c, n);

    // Verify Results

    bool successfulMatch = verify_results(h_c_gpu, h_c_cpu, n);
    if(successfulMatch)
    {
        cout << "1D Vector Addition Results match!" << endl;
    }
    else
    {
        cerr << "GPU and CPU results do not match" << endl;
    }

    // Free Allocated Memory
    // ~~ Good Practice to free up GPU Memory before CPU Memory

    free_device(d_a);
    free_device(d_b);
    free_device(d_c);
    free_host(h_a);
    free_host(h_b);
    free_host(h_c_cpu);
    free_host(h_c_gpu);

    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;
}