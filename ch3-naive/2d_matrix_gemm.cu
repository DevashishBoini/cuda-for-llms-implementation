/*

In CUDA, we conventionally use:
- X-axis → horizontal direction → columns
- Y-axis → vertical direction → rows

*/

// ~~ Why is Initial run of any new operation is slower for gpu, and later runs are v. fast than cpu ?

#include "common.h"
using namespace std;
typedef long long ll;



void _2d_matrix_gemm_cpu(const float *h_a, const float *h_b, float *h_c_cpu, const int M_rows, const int N_cols, const int K_shared_dim)
{   

    // Traversal wrt dimensions of output matrix, (i,j) represent an elemnt in output
    for(int i=0; i<M_rows; i++)
    {
        for(int j=0; j<N_cols; j++)
        {
            float sum = 0.0f;
            for(int k_idx=0; k_idx<K_shared_dim; k_idx++)
            {
                sum += h_a[(i*K_shared_dim) + k_idx] * h_b[(k_idx*N_cols) + j];
            }
            h_c_cpu[i*N_cols + j] = sum;
        }
    }
}



// Each thread corresponds to a element in Output Matrix and is responsible for calculating a complete dot product.
__global__ void _2d_matrix_gemm_kernel(const float *d_a, const float *d_b, float *d_c, const int M_rows, const int N_cols, const int K_shared_dim)
{
    int globalColIdx = (blockIdx.x*blockDim.x) + threadIdx.x;
    int globalRowIdx = (blockIdx.y*blockDim.y) + threadIdx.y;

    if(globalRowIdx < M_rows && globalColIdx < N_cols)
    {
        float sum = 0.0f;
        for(int k_idx=0; k_idx<K_shared_dim; k_idx++)
        {
            sum += d_a[(globalRowIdx*K_shared_dim)+k_idx] * d_b[(k_idx*N_cols)+globalColIdx];
        }
        d_c[(globalRowIdx*N_cols) + globalColIdx] = sum;

    }
}

int main()
{
    const int M_rows = 512;
    const int N_cols = 512;
    const int K_shared_dim = 256;

    const int size_a = M_rows * K_shared_dim; 
    const int size_b = K_shared_dim * N_cols;
    const int size_c = M_rows * N_cols;

    const ll expectedFlops = 2 * (M_rows * N_cols) * K_shared_dim;

    cout << "GEMM: A[" << M_rows << "x" << K_shared_dim
         << "] * B[" << K_shared_dim << "x" << N_cols
         << "] = C[" << M_rows << "x" << N_cols << "]" << endl;

    cout << "Total operations: " << expectedFlops << " FLOPs" << endl;

    
    // Allocate memory to host pointers

    float *h_a, *h_b, *h_c_cpu, *h_c_gpu;
    allocate_host(&h_a, size_a);
    allocate_host(&h_b, size_b);
    allocate_host(&h_c_cpu, size_c);
    allocate_host(&h_c_gpu, size_c);

    // prepare Input Data

    for(int i=0; i < size_a; i++) h_a[i]=static_cast<float>(i%10);
    for(int i=0; i < size_b; i++) h_b[i]=static_cast<float>((i*2)%10);


    // Compute CPU Version

    {
        Timer cpuTimer("CPU 2D Matrix Addition");
        _2d_matrix_gemm_cpu(h_a, h_b, h_c_cpu, M_rows, N_cols, K_shared_dim);
    }


    // Allocate memory to device pointers

    float *d_a, *d_b, *d_c;
    allocate_device(&d_a, size_a);
    allocate_device(&d_b, size_b);
    allocate_device(&d_c, size_c);


    // Copy Input from host to device 

    copy_to_device(d_a, h_a, size_a);
    copy_to_device(d_b, h_b, size_b);


    // Define execution configuration
    // dim3 -> (x,y,z) dimension order, defaults dimension to 1 if not specified
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        1 + (N_cols-1)/threadsPerBlock.x, // blocks in x-dim is columns
        1 + (M_rows-1)/threadsPerBlock.y // blocks in y-dim is rows
    );

    cout << "GPU: Launching " << blocksPerGrid.x << "x" << blocksPerGrid.y
            << " blocks with " << threadsPerBlock.x << "x" << threadsPerBlock.y
            << " threads per block" << endl;
    cout << "Total threads: " << blocksPerGrid.x * blocksPerGrid.y * threadsPerBlock.x * threadsPerBlock.y << endl;

    {
        Timer gpuTimer("GPU 2D Matrix Addition");
        _2d_matrix_gemm_kernel<<<blocksPerGrid, threadsPerBlock>>> (d_a, d_b, d_c, M_rows, N_cols, K_shared_dim);
        CUDA_CHECK(cudaDeviceSynchronize());
    }


    // Copy Output from device to host
    copy_to_host(h_c_gpu, d_c, size_c);



    // Verify Results

    bool successfulMatch = verify_results(h_c_cpu, h_c_gpu, size_c);
    if(successfulMatch)
    {
        cout<< "2D Matrix addition results match" << endl;
    }
    else
    {
        cerr << "GPU and CPU results do not match" << endl;
    }



    // Free Allocated Memory

    free_device(d_a);
    free_device(d_b);
    free_device(d_c);

    free_host(h_a);
    free_host(h_b);
    free_host(h_c_cpu);
    free_host(h_c_gpu);


    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;


}