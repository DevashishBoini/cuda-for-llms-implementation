#include "common.h"
using namespace std;


void _2d_matrix_convolution_cpu(const float* h_input, const float* h_kernel, float* h_output_cpu, const int inputHeight, const int inputWidth, const int kernelDim, const int outputHeight, const int outputWidth)
{
    for(int i=0; i < outputHeight; i++) 
    {
        for(int j=0; j < outputWidth; j++)
        {
            float sum = 0.0f;

            for(int kr=0; kr < kernelDim; kr++)
            {
                for(int kc=0; kc < kernelDim; kc++)
                {
                    int currentRow = i+kr;
                    int currentCol = j+kc;

                    sum += h_input[currentRow * inputWidth + currentCol] * h_kernel[kr * kernelDim + kc];
                }
            }

            h_output_cpu[i * outputWidth + j] = sum;
        }
    }
}


// allocate a thread for each output pixel
// traverses the kernel using the inner two loops, calculating the single output pixel value corresponding to this coordinate.
__global__ void _2d_matrix_convolution_kernel(const float* d_input, const float* d_kernel, float* d_output, const int inputHeight, const int inputWidth, const int kernelDim, const int outputHeight, const int outputWidth)
{
    int globalColIdx = (blockIdx.x * blockDim.x) + threadIdx.x;
    int globalRowIdx = (blockIdx.y * blockDim.y) + threadIdx.y;
    
    if(globalRowIdx < outputHeight && globalColIdx < outputWidth)
    {
        float sum = 0.0f;

        for(int kr=0; kr < kernelDim; kr++)
        {
            for(int kc=0; kc < kernelDim; kc++)
            {
                int currentRow = globalRowIdx + kr;
                int currentCol = globalColIdx + kc;

                sum += d_input[currentRow * inputWidth + currentCol] * d_kernel[kr * kernelDim + kc];
            }
        }

        d_output[globalRowIdx * outputWidth + globalColIdx] = sum;
    }
}


int main()
{
    const int inputHeight = 256, inputWidth = 256;
    const int kernelDim = 3;
    const int outputHeight = inputHeight - kernelDim + 1;
    const int outputWidth = inputWidth - kernelDim + 1;

    cout << "2D Convolution: Input[" << inputHeight << "x" << inputWidth << "] * Kernel["
              << kernelDim << "x" << kernelDim << "] -> Output[" << outputHeight << "x" << outputWidth << "]" << endl;

    const int inputSize = inputHeight * inputWidth;
    const int kernelSize = kernelDim * kernelDim;
    const int outputSize = outputHeight * outputWidth;

    // CPU Logic

    // Allocating memory to host vectors.


    float *h_input, *h_kernel, *h_output_cpu, *h_output_gpu;
    allocate_host(&h_input, inputSize);
    allocate_host(&h_kernel, kernelSize);
    allocate_host(&h_output_cpu, outputSize);
    allocate_host(&h_output_gpu, outputSize);



    // Constructing Sample Input Data

    // Initialize input image with test data (pattern based on position)
    for (int i = 0; i < inputHeight; ++i) 
    {
        for (int j = 0; j < inputWidth; ++j) 
        {
            h_input[i * inputWidth + j] = static_cast<float>((i + j) % 10);
        }
    }

    // Initialize kernel as edge detection filter (Laplacian-like)
    float kernel_data[9] = {
        -1, -1, -1,
        -1,  8, -1,
        -1, -1, -1
    };

    for (int i = 0; i < kernelSize; i++)  h_kernel[i] = (1.0f/9) * kernel_data[i];


    // Run CPU Version

    {
        Timer cpuTimer("CPU 2D Matrix Convolution");
        _2d_matrix_convolution_cpu(h_input, h_kernel, h_output_cpu, inputHeight, inputWidth, kernelDim, outputHeight, outputWidth);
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

    dim3 threadsPerBlock (16, 16);  
    dim3 blocksPerGrid (
        1 + (outputWidth - 1) / threadsPerBlock.x,
        1 + (outputHeight - 1) / threadsPerBlock.y
    ); 

    cout << "GPU: Launching " << blocksPerGrid.x << "x" << blocksPerGrid.y
              << " blocks with " << threadsPerBlock.x << "x" << threadsPerBlock.y
              << " threads per block" << endl;

    cout << "Total threads: " << blocksPerGrid.x * blocksPerGrid.y * threadsPerBlock.x * threadsPerBlock.y << endl;


    // Run GPU Version

    {
        Timer gpuTimer("GPU 2D Matrix Convolution");
        _2d_matrix_convolution_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_kernel, d_output, inputHeight, inputWidth, kernelDim, outputHeight, outputWidth);
        CUDA_CHECK(cudaDeviceSynchronize()); 
    }

    // Copy Output Data from device to host

    copy_to_host(h_output_gpu, d_output, outputSize);

    // Verify Results

    bool successfulMatch = verify_results(h_output_gpu, h_output_cpu, outputSize);
    if(successfulMatch)
    {
        cout << "2D Matrix Convolution Results match!" << endl;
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