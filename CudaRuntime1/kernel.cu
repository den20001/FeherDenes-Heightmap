
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <iostream>
//Matrix helper libraries
#include <cublas_v2.h>
#include <cufft.h>

__global__ void addKernel(int *c, const int *a, const int *b)
{
    int i = threadIdx.x;
    c[i%5] = a[i%5] + b[i%5];
}

int main()
{
    const int N = 4;

    float h_a[N] = { 1,2,3,4 };
    float h_b[N] = { 5,6,7,8 };

    float* d_a, * d_b;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));

    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);

    float result;
    cublasSdot(handle, N, d_a, 1, d_b, 1, &result);

    std::cout << "Dot product = " << result << "\n";

    cublasDestroy(handle);
    cudaFree(d_a);
    cudaFree(d_b);
}
