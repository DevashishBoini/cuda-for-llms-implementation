/*

In CUDA, we conventionally use:
- X-axis → horizontal direction → columns
- Y-axis → vertical direction → rows

*/

#include "common.h"
using namespace std;



void _2d_matrix_transpose_cpu(const float *h_a, float *h_c_cpu, const int num_rows, const int num_cols)
{   

    // Traversal wrt Original Dimensions
    for(int i=0; i<num_rows; i++)
    {
        for(int j=0; j<num_cols; j++)
        {
            int oldGlobalIdx = (i*num_cols)+j;
            int newGlobalIdx = (j*num_rows)+i;

            h_c_cpu[newGlobalIdx] = h_a[oldGlobalIdx];
        }
    }
}


// each thread responsible for moving an element from its original position to its corresponding transposed position
__global__ void _2d_matrix_transpose_kernel(const float *d_a, float *d_c, const int num_rows, const int num_cols)
{
    int globalColIdx = (blockIdx.x*blockDim.x) + threadIdx.x;
    int globalRowIdx = (blockIdx.y*blockDim.y) + threadIdx.y;

    if(globalRowIdx < num_rows && globalColIdx < num_cols)
    {
        int oldGlobalIdx = (globalRowIdx * num_cols) + globalColIdx;
        int newGlobalIdx = (globalColIdx * num_rows) + globalRowIdx;

        d_c[newGlobalIdx]=d_a[oldGlobalIdx];
    }
}

int main()
{
    const int num_rows = 1024;
    const int num_cols = 512;
    const int n = num_rows * num_cols; // no. of elements in 2D matrix

    cout << "Matrix Transpose:" << num_rows << "x" << num_cols << " = " << n << " elements" << endl;

    
    // Allocate memory to host pointers

    float *h_a, *h_c_cpu, *h_c_gpu;
    allocate_host(&h_a, n);
    allocate_host(&h_c_cpu, n);
    allocate_host(&h_c_gpu, n);

    // prepare Input Data

    for(int i=0; i<n; i++)
    {
        h_a[i]=static_cast<float>(i);
    }

    // Compute CPU Version

    {
        Timer cpuTimer("CPU 2D Matrix Transpose");
        _2d_matrix_transpose_cpu(h_a, h_c_cpu, num_rows, num_cols);
    }


    // Allocate memory to device pointers

    float *d_a, *d_c;
    allocate_device(&d_a, n);
    allocate_device(&d_c, n);


    // Copy Input from host to device 

    copy_to_device(d_a, h_a, n);


    // Define execution configuration
    // dim3 -> (x,y,z) dimension order, defaults dimension to 1 if not specified
    dim3 threadsPerBlock(16, 8);
    dim3 blocksPerGrid(
        1 + (num_cols-1)/threadsPerBlock.x, // blocks in x-dim is columns
        1 + (num_rows-1)/threadsPerBlock.y // blocks in y-dim is rows
    );

    cout << "GPU: Launching " << blocksPerGrid.x << "x" << blocksPerGrid.y
            << " blocks with " << threadsPerBlock.x << "x" << threadsPerBlock.y
            << " threads per block" << endl;
    cout << "Total threads: " << blocksPerGrid.x * blocksPerGrid.y * threadsPerBlock.x * threadsPerBlock.y << endl;

    {
        Timer gpuTimer("GPU 2D Matrix Transpose");
        _2d_matrix_transpose_kernel<<<blocksPerGrid, threadsPerBlock>>> (d_a, d_c, num_rows, num_cols);
        CUDA_CHECK(cudaDeviceSynchronize());
    }


    // Copy Output from device to host
    copy_to_host(h_c_gpu, d_c, n);



    // Verify Results

    bool successfulMatch = verify_results(h_c_gpu, h_c_cpu, n);
    if(successfulMatch)
    {
        cout<< "2D Matrix Transpose results match" << endl;
    }
    else
    {
        cerr << "GPU and CPU results do not match" << endl;
    }



    // Free Allocated Memory

    free_device(d_a);
    free_device(d_c);

    free_host(h_a);
    free_host(h_c_cpu);
    free_host(h_c_gpu);


    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;


}