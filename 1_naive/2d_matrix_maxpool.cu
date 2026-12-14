#include "common.h"
using namespace std;


void _2d_matrix_maxpool_cpu(const float* h_input, float* h_output_cpu, const int inputHeight, const int inputWidth, const int poolDim, const int outputHeight, const int outputWidth)
{
    for(int i=0; i < outputHeight; i++) 
    {
        for(int j=0; j < outputWidth; j++)
        {
            float max_value = -1e20f;

            for(int kr=0; kr < poolDim; kr++)
            {
                for(int kc=0; kc < poolDim; kc++)
                {
                    int currentRow = i * poolDim + kr;
                    int currentCol = j * poolDim + kc;

                    int currentValue = h_input[currentRow * inputWidth + currentCol];
                    
                    if(currentValue > max_value) max_value = currentValue;
                }
            }

            h_output_cpu[i * outputWidth + j] = max_value;
        }
    }
}


// allocate a thread for each output pixel, which scans the corresponding input window and finds the maximum value
__global__ void _2d_matrix_maxpool_kernel(const float* d_input, float* d_output, const int inputHeight, const int inputWidth, const int poolDim, const int outputHeight, const int outputWidth)
{
    int globalColIdx = (blockIdx.x * blockDim.x) + threadIdx.x;
    int globalRowIdx = (blockIdx.y * blockDim.y) + threadIdx.y;
    
    if(globalRowIdx < outputHeight && globalColIdx < outputWidth)
    {
        float max_value = -1e20f;

        for(int kr=0; kr < poolDim; kr++)
        {
            for(int kc=0; kc < poolDim; kc++)
            {
                int currentRow = globalRowIdx * poolDim + kr;
                int currentCol = globalColIdx * poolDim + kc;

                int currentValue = d_input[currentRow * inputWidth + currentCol];
                
                if(currentValue > max_value) max_value = currentValue;
            }
        }

        d_output[globalRowIdx * outputWidth + globalColIdx] = max_value;
    }
}


int main()
{
    const int inputHeight = 1024, inputWidth = 1024;
    const int poolDim = 2;
    const int outputHeight = inputHeight / poolDim ;
    const int outputWidth = inputWidth / poolDim ;

    cout << "2D Max Pooling: Input[" << inputHeight << "x" << inputWidth << "] with "
              << poolDim << "x" << poolDim << " pooling -> Output[" << outputHeight << "x" << outputWidth << "]" << endl;

    cout << "Downsampling factor: " << poolDim * poolDim << "x" << endl;


    const int inputSize = inputHeight * inputWidth;
    const int outputSize = outputHeight * outputWidth;

    // CPU Logic

    // Allocating memory to host vectors.


    float *h_input, *h_output_cpu, *h_output_gpu;
    allocate_host(&h_input, inputSize);
    allocate_host(&h_output_cpu, outputSize);
    allocate_host(&h_output_gpu, outputSize);



    // Constructing Sample Input Data

    // Initialize input feature map with test data (pattern with noise)

    srand(42);
    for (int i = 0; i < inputHeight; ++i) 
    {
        for (int j = 0; j < inputWidth; ++j) 
        {
            float base_val = static_cast<float>((i / 16 + j / 16) % 10);
            float noise = static_cast<float>(rand() % 100) / 100.0f; 
            
            h_input[i * inputWidth + j] = base_val + noise;
        }
    }


    // Run CPU Version

    {
        Timer cpuTimer("CPU 2D Matrix maxpool");
        _2d_matrix_maxpool_cpu(h_input, h_output_cpu, inputHeight, inputWidth, poolDim, outputHeight, outputWidth);
    }

    // Allocate memory to device vectors.

    float *d_input, *d_output;
    allocate_device(&d_input, inputSize);
    allocate_device(&d_output, outputSize);

    // Copy Input data from host to device

    copy_to_device(d_input, h_input, inputSize); 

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
        Timer gpuTimer("GPU 2D Matrix maxpool");
        _2d_matrix_maxpool_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, inputHeight, inputWidth, poolDim, outputHeight, outputWidth);
        CUDA_CHECK(cudaDeviceSynchronize()); 
    }

    // Copy Output Data from device to host

    copy_to_host(h_output_gpu, d_output, outputSize);

    // Verify Results

    bool successfulMatch = verify_results(h_output_gpu, h_output_cpu, outputSize);
    if(successfulMatch)
    {
        cout << "2D Matrix maxpool Results match!" << endl;
    }
    else
    {
        cerr << "GPU and CPU results do not match" << endl;
    }

    // Free Allocated Memory

    free_device(d_input);
    free_device(d_output);

    free_host(h_input);
    free_host(h_output_cpu);
    free_host(h_output_gpu);

    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;
}