
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <iostream>
//Matrix helper libraries
#include <cublas_v2.h>
#include <cufft.h>
#include <cusparse.h>
#include <cusolverSp.h>
#include <vector>

// Solve a tiny SPD Poisson-like system
int main() {

    cusolverSpHandle_t solver;
    cusolverSpCreate(&solver);

    // -----------------------------
    // Example matrix (SPD)
    // 4x4 Poisson-like system
    //
    // A =
    // [ 4 -1  0 -1 ]
    // [-1  4 -1  0 ]
    // [ 0 -1  4 -1 ]
    // [-1  0 -1  4 ]
    // -----------------------------

    const int n = 4;
    const int nnz = 12;

    std::vector<int> hRowPtr = { 0, 3, 6, 9, 12 };
    std::vector<int> hColInd = {
        0,1,3,
        0,1,2,
        1,2,3,
        0,2,3
    };

    std::vector<float> hVal = {
        4,-1,-1,
        -1,4,-1,
        -1,4,-1,
        -1,-1,4
    };

    std::vector<float> hB = { 1,2,3,4 };
    std::vector<float> hX = { 0,0,0,0 };

    // -----------------------------
    // Device memory
    // -----------------------------
    int* dRowPtr, * dColInd;
    float* dVal, * dB, * dX;

    cudaMalloc(&dRowPtr, (n + 1) * sizeof(int));
    cudaMalloc(&dColInd, nnz * sizeof(int));
    cudaMalloc(&dVal, nnz * sizeof(float));
    cudaMalloc(&dB, n * sizeof(float));
    cudaMalloc(&dX, n * sizeof(float));

    cudaMemcpy(dRowPtr, hRowPtr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dColInd, hColInd.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dVal, hVal.data(), nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    // -----------------------------
    // cuSOLVER beálllítások
    // -----------------------------
    //cusolverSpSetStream(solver, 0);

    cusparseMatDescr_t descrA;
    cusparseCreateMatDescr(&descrA);
    /*
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL);
    cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO);*/

    // -----------------------------
    // DIRECT SOLVE
    // -----------------------------
    int singularity = 0;

    cusolverSpScsrlsvchol(
        solver,
        n,
        nnz,
        descrA,
        dVal,
        dRowPtr,
        dColInd,
        dB,
        1e-6,
        1,       
        dX,
        &singularity
    );

    // -----------------------------
    // Copy result
    // -----------------------------
    cudaMemcpy(hX.data(), dX, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "Solution x:\n";
    for (int i = 0; i < n; i++) {
        std::cout << hX[i] << "\n";
    }

    // cleanup
    cudaFree(dRowPtr);
    cudaFree(dColInd);
    cudaFree(dVal);
    cudaFree(dB);
    cudaFree(dX);

    cusolverSpDestroy(solver);
    cusparseDestroyMatDescr(descrA);

    return 0;
}