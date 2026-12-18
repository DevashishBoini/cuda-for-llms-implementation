/*

In CUDA, we conventionally use:
- X-axis → horizontal direction → columns
- Y-axis → vertical direction → rows

*/

// ~~ Why is Initial run of any new operation is slower for gpu, and later runs are v. fast than cpu ?

#include "common.h"
using namespace std;
typedef long long ll;



void _3d_gemv_cpu(const float *h_a, const float *h_b, float *h_c_cpu, const int M_rows, const int K_shared_dim, const int batch_size)
{   
    for(int batch=0; batch < batch_size; batch++)
    {
        for(int row=0; row < M_rows; row++)
        {
            float sum = 0.0f;

            for(int k_idx=0; k_idx < K_shared_dim; k_idx++)
            {
                sum += h_a[batch * M_rows * K_shared_dim + row * K_shared_dim + k_idx] 
                    *  h_b[batch * K_shared_dim + k_idx] ;
            }

            h_c_cpu[batch * M_rows + row] = sum;
        }
    }
}


__global__ void _3d_gemv_gpu(const float *d_a, const float *d_b, float *d_c, const int M_rows, const int K_shared_dim, const int batch_size)
{   
    
    int batchIndex = blockIdx.z * blockDim.z + threadIdx.z;
    int rowIdx = blockIdx.y * blockDim.y + threadIdx.y;


    if(batchIndex < batch_size && rowIdx < M_rows)
    {
        float sum = 0.0f;

        for(int k_idx=0; k_idx < K_shared_dim; k_idx++)
        {
            sum += d_a[batchIndex * M_rows * K_shared_dim + rowIdx * K_shared_dim + k_idx] 
                *  d_b[batchIndex * K_shared_dim + k_idx] ;
        }

        d_c[batchIndex * M_rows + rowIdx] = sum;
    }
    
}



int main()
{
    const int batch_size = 32;
    const int M_rows = 512;
    const int K_shared_dim = 256;

    const int size_a = batch_size * M_rows * K_shared_dim;
    const int size_b = batch_size * K_shared_dim;
    const int size_c = batch_size * M_rows;

    const ll expectedFlops =
        2LL * batch_size * M_rows * K_shared_dim;

    cout << "Batched GEMV: A[" << batch_size << "x"
         << M_rows << "x" << K_shared_dim << "] * x["
         << batch_size << "x" << K_shared_dim << "] = y["
         << batch_size << "x" << M_rows << "]" << endl;

    cout << "Total operations: " << expectedFlops << " FLOPs" << endl;

    float *h_a, *h_b, *h_c_cpu, *h_c_gpu;

    allocate_host(&h_a, size_a);
    allocate_host(&h_b, size_b);
    allocate_host(&h_c_cpu, size_c);
    allocate_host(&h_c_gpu, size_c);

    for (int i = 0; i < size_a; i++)
        h_a[i] = static_cast<float>(i % 10);

    for (int i = 0; i < size_b; i++)
        h_b[i] = static_cast<float>((i * 2) % 10);

    {
        Timer cpuTimer("CPU Batched GEMV");
        _3d_gemv_cpu(
            h_a, h_b, h_c_cpu,
            M_rows, K_shared_dim, batch_size);
    }

    float *d_a, *d_b, *d_c;

    allocate_device(&d_a, size_a);
    allocate_device(&d_b, size_b);
    allocate_device(&d_c, size_c);

    copy_to_device(d_a, h_a, size_a);
    copy_to_device(d_b, h_b, size_b);

    // x: one thread in x, rows across y, batches across z
    dim3 threadsPerBlock(1, 16, 16);
    dim3 blocksPerGrid(
        1,
        (M_rows + threadsPerBlock.y - 1) / threadsPerBlock.y,
        (batch_size + threadsPerBlock.z - 1) / threadsPerBlock.z
    );

    cout << "GPU grid: "
         << blocksPerGrid.x << "x"
         << blocksPerGrid.y << "x"
         << blocksPerGrid.z << " blocks" << endl;

    cout << "Threads per block: "
         << threadsPerBlock.x << "x"
         << threadsPerBlock.y << "x"
         << threadsPerBlock.z << endl;

    {
        Timer gpuTimer("GPU Batched GEMV");

        _3d_gemv_gpu<<<blocksPerGrid, threadsPerBlock>>>(
            d_a, d_b, d_c,
            M_rows, K_shared_dim, batch_size);

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    copy_to_host(h_c_gpu, d_c, size_c);

    bool successfulMatch =
        verify_results(h_c_cpu, h_c_gpu, size_c);

    if (successfulMatch)
        cout << "Batched GEMV results match" << endl;
    else
        cerr << "CPU and GPU results do not match" << endl;

    free_device(d_a);
    free_device(d_b);
    free_device(d_c);

    free_host(h_a);
    free_host(h_b);
    free_host(h_c_cpu);
    free_host(h_c_gpu);

    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;
}