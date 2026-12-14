/*

In CUDA, we conventionally use:
- X-axis → horizontal direction → columns
- Y-axis → vertical direction → rows

*/

#include "common.h"
using namespace std;



void _2d_matrix_softmax_cpu(const float *h_a, float *h_c_cpu, const int num_rows, const int num_cols)
{   

    // Traversal wrt Original Dimensions
    for(int i=0; i<num_rows; i++)
    {
        
        // Max Value Normalisation for Numerical Stability
        float max_value = h_a[i*num_cols];
        for(int j=1; j<num_cols; j++)
        {
            int globalIdx = (i*num_cols)+j;
            
            if(h_a[globalIdx] > max_value) max_value = h_a[globalIdx];
        }
        

        // Running Exponent Sum of Row, and Calculating Exponent
        float exponentSum = 0.0f;
        for(int j=0; j<num_cols; j++)
        {
            int globalIdx = (i*num_cols)+j;
            h_c_cpu[globalIdx] = expf(h_a[globalIdx]-max_value);
            exponentSum += h_c_cpu[globalIdx];
        }


        // Find Softmax
        for(int j=0; j<num_cols; j++)
        {
            int globalIdx = (i*num_cols)+j;
            h_c_cpu[globalIdx] /= exponentSum;
        }
    }
}


// allocates a thread for each output element, thus performing computations in parallel.
// Highly Inefficient Repetitive Naive Implementation, here GPU is slower than CPU
// The main reason for this inefficiency is that each thread must read the entire line containing its output value twice to compute it.
__global__ void _2d_matrix_softmax_kernel(const float *d_a, float *d_c, const int num_rows, const int num_cols)
{
    int globalColIdx = (blockIdx.x*blockDim.x) + threadIdx.x;
    int globalRowIdx = (blockIdx.y*blockDim.y) + threadIdx.y;

    if(globalRowIdx < num_rows && globalColIdx < num_cols)
    {
        int globalIdx = (globalRowIdx * num_cols) + globalColIdx;

        float maxValue = -1e20f;
        for(int j=0; j<num_cols; j++)
        {
            if(d_a[globalRowIdx * num_cols + j] > maxValue) maxValue = d_a[globalRowIdx * num_cols + j];
        }

        float exponentSum = 0.0f;
        for(int j=0; j<num_cols; j++)
        {
            exponentSum += expf(d_a[globalRowIdx * num_cols + j] - maxValue);
        }

        d_c[globalIdx] = expf(d_a[globalIdx] - maxValue) / exponentSum;

    }
}

int main()
{
    const int num_rows = 128;
    const int num_cols = 1000;
    const int n = num_rows * num_cols; // no. of elements in 2D matrix

    cout << "Softmax: " << num_rows << " rows x " << num_cols << " columns = "
              << n << " elements" << endl;

    
    // Allocate memory to host pointers

    float *h_a, *h_c_cpu, *h_c_gpu;
    allocate_host(&h_a, n);
    allocate_host(&h_c_cpu, n);
    allocate_host(&h_c_gpu, n);




    // prepare Input Data

    srand(42); 
    for(int i=0; i<n; i++)
    {
        h_a[i]=static_cast<float>(rand() % 20 - 10);
    }

    // Compute CPU Version

    {
        Timer cpuTimer("CPU 2D Matrix Softmax");
        _2d_matrix_softmax_cpu(h_a, h_c_cpu, num_rows, num_cols);
    }


    // Allocate memory to device pointers

    float *d_a, *d_c;
    allocate_device(&d_a, n);
    allocate_device(&d_c, n);


    // Copy Input from host to device 

    copy_to_device(d_a, h_a, n);


    // Define execution configuration
    // dim3 -> (x,y,z) dimension order, defaults dimension to 1 if not specified
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        1 + (num_cols-1)/threadsPerBlock.x, // blocks in x-dim is columns
        1 + (num_rows-1)/threadsPerBlock.y // blocks in y-dim is rows
    );

    cout << "GPU: Launching " << blocksPerGrid.x << "x" << blocksPerGrid.y
            << " blocks with " << threadsPerBlock.x << "x" << threadsPerBlock.y
            << " threads per block" << endl;
    cout << "Total threads: " << blocksPerGrid.x * blocksPerGrid.y * threadsPerBlock.x * threadsPerBlock.y << endl;

    {
        Timer gpuTimer("GPU 2D Matrix Softmax");
        _2d_matrix_softmax_kernel<<<blocksPerGrid, threadsPerBlock>>> (d_a, d_c, num_rows, num_cols);
        CUDA_CHECK(cudaDeviceSynchronize());
    }


    // Copy Output from device to host
    copy_to_host(h_c_gpu, d_c, n);



    // Verify Results

    bool successfulMatch = verify_results(h_c_gpu, h_c_cpu, n);
    bool successfulRowSums = verify_row_sums(h_c_gpu, num_rows, num_cols);
    successfulMatch = successfulMatch && successfulRowSums;

    if(successfulMatch)
    {
        cout << "Softmax results match!" << endl;
        cout << "All rows sum to 1.0 (as expected for softmax)" << endl;
        print_softmax_examples(h_a, h_c_gpu, num_cols);
    }
    else
    {
        cerr << "Softmax verification failed" << endl;
    }

    // Free Allocated Memory

    free_device(d_a);
    free_device(d_c);

    free_host(h_a);
    free_host(h_c_cpu);
    free_host(h_c_gpu);


    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;


}