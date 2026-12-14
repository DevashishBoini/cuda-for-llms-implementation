#include "common.h"
using namespace std;


void _1d_vector_convolution_cpu(const float* h_input, const float* h_kernel, float* h_output_cpu, const int inputSize, const int kernelSize, const int outputSize)
{
    for(int i=0; i<outputSize; i++) 
    {
        
        float sum = 0.0f;
        for(int j=0; j<kernelSize; j++) sum += h_input[i+j] * h_kernel[j];

        h_output_cpu[i] = sum;
    }
}

__global__ void _1d_vector_convolution_kernel(const float* d_input, const float* d_kernel, float* d_output, const int inputSize, const int kernelSize, const int outputSize)
{
    int globalThreadIdx = (blockIdx.x * blockDim.x) + threadIdx.x;
    
    if(globalThreadIdx < outputSize)
    {
        float sum = 0.0f;
        for(int j=0; j<kernelSize; j++) sum += d_input[globalThreadIdx+j] * d_kernel[j];

        d_output[globalThreadIdx] = sum;
    }
}


int main()
{
    const int inputSize = 100000;
    const int kernelSize = 32;
    const int outputSize = inputSize - kernelSize + 1;

    cout << "1D Convolution: Input[" << inputSize << "] * Kernel[" << kernelSize
            << "] -> Output[" << outputSize << "]" << endl;

    // CPU Logic

    // Allocating memory to host vectors.


    float *h_input, *h_kernel, *h_output_cpu, *h_output_gpu;
    allocate_host(&h_input, inputSize);
    allocate_host(&h_kernel, kernelSize);
    allocate_host(&h_output_cpu, outputSize);
    allocate_host(&h_output_gpu, outputSize);

    // Constructing Sample Input Data

    for(int i = 0; i < inputSize; i++) h_input[i] = static_cast<float>(i % 10);
    for(int i = 0; i < kernelSize; i++) h_kernel[i] = (1.0f / kernelSize);


    // Run CPU Version

    {
        Timer cpuTimer("CPU 1D Vector Convolution");
        _1d_vector_convolution_cpu(h_input, h_kernel, h_output_cpu, inputSize, kernelSize, outputSize);
    }

    // Allocate memory to device vectors.

    float *d_input, *d_kernel, *d_output;
    allocate_device(&d_input, inputSize);
    allocate_device(&d_kernel, kernelSize);
    allocate_device(&d_output, outputSize);

    // Copy Input data from host to device

    copy_to_device(d_input, h_input, inputSize); 
    copy_to_device(d_kernel, h_kernel, kernelSize);

    // Define threadsPerBlock & blocksPerGrid

    int threadsPerBlock = 256;  
    int blocksPerGrid = 1 + (outputSize - 1) / threadsPerBlock; 

    cout << "GPU: Launching " << blocksPerGrid << " blocks with " << threadsPerBlock << " threads per block" << endl;
    cout << "Total threads: " << blocksPerGrid * threadsPerBlock << endl;

    // Run GPU Version

    {
        Timer gpuTimer("GPU 1D Vector Convolution");
        _1d_vector_convolution_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_kernel, d_output, inputSize, kernelSize, outputSize);
        CUDA_CHECK(cudaDeviceSynchronize()); 
    }

    // Copy Output Data from device to host

    copy_to_host(h_output_gpu, d_output, outputSize);

    // Verify Results

    bool successfulMatch = verify_results(h_output_gpu, h_output_cpu, outputSize);
    if(successfulMatch)
    {
        cout << "1D Vector Convolution Results match!" << endl;
    }
    else
    {
        cerr << "GPU and CPU results do not match" << endl;
    }

    // Free Allocated Memory

    free_device(d_input);
    free_device(d_kernel);
    free_device(d_output);

    free_host(h_input);
    free_host(h_kernel);
    free_host(h_output_cpu);
    free_host(h_output_gpu);

    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;
}