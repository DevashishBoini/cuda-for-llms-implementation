#pragma once

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include <cuda_runtime.h>

using namespace std;

// Measures elapsed time and prints it when the Timer goes out of scope (RAII Pattern).
class Timer 
{

private:
    chrono::high_resolution_clock::time_point start_time;
    string operation_name;

public:
    // Constructor - starts timing immediately when the Timer is created.
    Timer(const string& operation_name = "") 
    {
        this->operation_name = operation_name;
        this->start_time = chrono::high_resolution_clock::now();
    }

    // Destructor - Stops timing and reports the duration in milliseconds.
    ~Timer() {
        const auto end_time = chrono::high_resolution_clock::now();
        const auto duration = chrono::duration_cast<chrono::milliseconds>(end_time - start_time);
        cout << operation_name << " took " << duration.count() << " ms" << endl;
    }


};


// CUDA_CHECK is a macro that wraps a CUDA Runtime API call and stops the program if it fails.
// ~~ Understand what is a macro and its syntax.
// ~~ what is EXIT_FAILURE here and what does exit() do?
#define CUDA_CHECK(call) \
    do { \
        const cudaError_t error = (call); \
        if (error != cudaSuccess) { \
            cerr << "CUDA error: " << cudaGetErrorString(error) \
                 << " at " << __FILE__ << ":" << __LINE__ << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)


template <typename T>
void allocate_host(T** ptr, size_t count) 
{
    *ptr = static_cast<T*>(malloc(count * sizeof(T)));
    if (*ptr == nullptr)
     {
        cerr << "Failed to allocate host memory" << endl;
        exit(EXIT_FAILURE);
    }
}

// ~~ reinterpret_cast v/s static_cast
template <typename T>
void allocate_device(T** ptr, size_t count) 
{
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)));
}

template <typename T>
void copy_to_device(T* dst, const T* src, size_t count) 
{
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
void copy_to_host(T* dst, const T* src, size_t count) 
{
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost));
}

template <typename T>
void free_host(T* ptr) 
{
    free(ptr);
}

template <typename T>
void free_device(T* ptr) 
{
    CUDA_CHECK(cudaFree(ptr));
}

// ~~ what does inline do here?
inline bool verify_results(const float* result, const float* reference, size_t count, float tolerance = 1e-5f) 
{
    for (size_t i = 0; i < count; i++) 
    {
        if (abs(result[i] - reference[i]) > tolerance) 
        {
            cerr << "Verification failed at index " << i << ": got " << result[i] << ", expected " << reference[i] << endl;
            return false;
        }
    }
    return true;
}

inline bool verify_row_sums(const float* values, int num_rows, int num_cols, float tolerance = 1e-5f)
{
    for (int row = 0; row < num_rows; row++)
    {
        float row_sum = 0.0f;
        for (int col = 0; col < num_cols; col++)
        {
            row_sum += values[row * num_cols + col];
        }

        if (abs(row_sum - 1.0f) > tolerance)
        {
            cerr << "Row " << row << " sum: " << row_sum << " (expected ~1.0)" << endl;
            return false;
        }
    }

    return true;
}

inline void print_softmax_examples(const float* input, const float* output, int num_cols)
{
    cout << "\nExample - First row input: ";
    for (int col = 0; col < num_cols && col < 5; col++)
    {
        cout << input[col] << " ";
    }
    if (num_cols > 5) cout << "...";
    cout << endl;

    cout << "Example - First row softmax output: ";
    for (int col = 0; col < num_cols && col < 5; col++)
    {
        cout << output[col] << " ";
    }
    if (num_cols > 5) cout << "...";
    cout << endl;
}

