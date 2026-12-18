#include "common.h"

using namespace std;




// Top-k found using Insertion Sort O(n * k)
// Insertion sort performs best when k is very small
void batched_topk_cpu(
    const float* h_scores,
    float* h_topk_values,
    int* h_topk_indices,
    int batch_size,
    int num_items,
    int top_k)
{
    for (int batch = 0; batch < batch_size; batch++) 
    {
        const int output_base = batch * top_k;

        for (int j = 0; j < top_k; j++) 
        {
            h_topk_values[output_base + j] = -INFINITY;
            h_topk_indices[output_base + j] = -1;
        }

        for (int i = 0; i < num_items; i++) 
        {
            const float score = h_scores[batch * num_items + i];

            for (int j = 0; j < top_k; j++) 
            {
                if (score > h_topk_values[output_base + j]) 
                {
                    for (int m = top_k - 1; m > j; m--) 
                    {
                        h_topk_values[output_base + m] = h_topk_values[output_base + m - 1];
                        h_topk_indices[output_base + m] = h_topk_indices[output_base + m - 1];
                    }

                    h_topk_values[output_base + j] = score;
                    h_topk_indices[output_base + j] = i;
                    break;
                }
            }
        }
    }
}




__global__ void batched_topk_gpu(
    const float* d_scores,
    float* d_topk_values,
    int* d_topk_indices,
    int batch_size,
    int num_items,
    int top_k)
{
    const int batchIndex = blockIdx.x;

    if (batchIndex < batch_size && threadIdx.x == 0) 
    {
        const int output_base = batchIndex * top_k;

        for (int j = 0; j < top_k; j++) 
        {
            d_topk_values[output_base + j] = -INFINITY;
            d_topk_indices[output_base + j] = -1;
        }

        for (int i = 0; i < num_items; i++) 
        {
            const float score = d_scores[batchIndex * num_items + i];

            for (int j = 0; j < top_k; j++) 
            {
                if (score > d_topk_values[output_base + j]) 
                {
                    for (int m = top_k - 1; m > j; m--) 
                    {
                        d_topk_values[output_base + m] = d_topk_values[output_base + m - 1];
                        d_topk_indices[output_base + m] = d_topk_indices[output_base + m - 1];
                    }

                    d_topk_values[output_base + j] = score;
                    d_topk_indices[output_base + j] = i;
                    break;
                }
            }
        }
    }
}

int main() 
{
    const int batch_size = 1024;
    const int num_items = 512;
    const int k = 4;

    const int size_scores = batch_size * num_items;
    const int size_topk = batch_size * k;

    float *h_scores, *h_topk_values_cpu, *h_topk_values_gpu;
    int *h_topk_indices_cpu, *h_topk_indices_gpu;

    allocate_host(&h_scores, size_scores);
    allocate_host(&h_topk_values_cpu, size_topk);
    allocate_host(&h_topk_values_gpu, size_topk);
    allocate_host(&h_topk_indices_cpu, size_topk);
    allocate_host(&h_topk_indices_gpu, size_topk);

    // Prepare scores.
    for (int batch = 0; batch < batch_size; batch++) {
        for (int item = 0; item < num_items; item++) {
            h_scores[batch * num_items + item] =
                static_cast<float>((item * 37 + batch * 13) % 1000) / 1000.0f;
        }
    }

    {
        Timer cpuTimer("CPU Batched Top-K");
        batched_topk_cpu(
            h_scores,
            h_topk_values_cpu,
            h_topk_indices_cpu,
            batch_size, num_items, k);
    }

    float *d_scores, *d_topk_values;
    int *d_topk_indices;

    allocate_device(&d_scores, size_scores);
    allocate_device(&d_topk_values, size_topk);
    allocate_device(&d_topk_indices, size_topk);

    copy_to_device(d_scores, h_scores, size_scores);

    dim3 threadsPerBlock(1);
    dim3 blocksPerGrid(batch_size);

    {
        Timer gpuTimer("GPU Batched Top-K");

        batched_topk_gpu<<<blocksPerGrid, threadsPerBlock>>>(
            d_scores,
            d_topk_values,
            d_topk_indices,
            batch_size, num_items, k);

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    copy_to_host(h_topk_values_gpu, d_topk_values, size_topk);
    copy_to_host(h_topk_indices_gpu, d_topk_indices, size_topk);

    // Compare selected values and their source indices.
    bool successfulMatch = true;
    for (int i = 0; i < size_topk; i++) {
        if (fabs(h_topk_values_cpu[i] - h_topk_values_gpu[i]) > 1e-5f ||
            h_topk_indices_cpu[i] != h_topk_indices_gpu[i]) {
            successfulMatch = false;
            break;
        }
    }

    if (successfulMatch)
        cout << "Batched Top-K values and indices match" << endl;
    else
        cerr << "CPU and GPU Top-K results do not match" << endl;

    free_device(d_scores);
    free_device(d_topk_values);
    free_device(d_topk_indices);

    free_host(h_scores);
    free_host(h_topk_values_cpu);
    free_host(h_topk_values_gpu);
    free_host(h_topk_indices_cpu);
    free_host(h_topk_indices_gpu);

    return successfulMatch ? EXIT_SUCCESS : EXIT_FAILURE;
}