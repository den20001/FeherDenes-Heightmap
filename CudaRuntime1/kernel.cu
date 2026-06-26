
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
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

__global__ void setVectors(const unsigned char* dimg, int w, int h, int c, int* dARowPtr, int* dAColInd, float* dAVal, float* dB, float* dH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int y = idx / w;
    int x = idx % w;
    //dARowPtr beállítása
    if (y < h && x < w && idx < w*h) {
        dARowPtr[idx+1] = 4 * (idx + 1);
        if (y == 0) dARowPtr[idx+1] -= (x+1 + 1);
        else if (y == h - 1) dARowPtr[idx+1] -= (w + 2)+(y*2)+ (x + 1 + 1);
        else {
            dARowPtr[idx+1] -= (w + 2) + (y * 2);
            if (x == 0) dARowPtr[idx + 1] += 1;
        }
        if (x == w - 1) dARowPtr[idx+1] -= 1;
    }
    //dAColInd beállítása
    int hi = dARowPtr[idx + 1];

}


int main() {

    

    //Nomralmap beolvasása
    int w, h, c;
    unsigned char* img = stbi_load("image.png", &w, &h, &c, 0);

    if (!img) {
        std::cout << "Kép betöltése sikertelen" << std::endl;
        return 1;
    }
    stbi_image_free(img);
    int n = w*h;
    int nnz = 5*n-(2*h+2*w);

    //Lefoglaljuk a memóriát a mátrixoknak és vektoroknak
    std::vector<int> hARowPtr;
    hARowPtr.resize(n + 1);
    hARowPtr[0] = 0;
    std::vector<int> hAColInd;
    hAColInd.resize(nnz);
    std::vector<float> hAVal;
    hAVal.resize(nnz);

    std::vector<float> hB;
    hB.resize(n);
    std::vector<float> hH;
    hH.resize(n);

    // -----------------------------
    // Device memória lefoglalása és másolása
    // -----------------------------
    int* dARowPtr, * dAColInd;
    float* dAVal, * dB, * dH;
    unsigned char* dimg;
    

    cudaMalloc(&dimg, n * c*sizeof(unsigned char));
    cudaMalloc(&dARowPtr, (n + 1) * sizeof(int));
    cudaMalloc(&dAColInd, nnz * sizeof(int));
    cudaMalloc(&dAVal, nnz * sizeof(float));
    cudaMalloc(&dB, n * sizeof(float));
    cudaMalloc(&dH, n * sizeof(float));

    cudaMemcpy(dimg, img, n*c*sizeof(unsigned char), cudaMemcpyHostToDevice);

    // -----------------------------
    // A mátrix, illetve b vektor kiszámítása
    // -----------------------------

    int threadsPerBlock = 256;
    int numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    setVectors << <numBlocks, threadsPerBlock >> > (dimg, w, h, c, dARowPtr, dAColInd, dAVal, dB, dH);
    cudaMemcpy(hARowPtr.data(), dARowPtr, (n + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    for (int i = 0; i <= n; i++) {
        std::cout << hARowPtr[i] <<" " << i << std::endl;
    }

    return 0;
    /*

    // -----------------------------
    // cuSOLVER beálllítások
    // -----------------------------

    cusolverSpHandle_t solver;
    cusolverSpCreate(&solver);

    cusolverSpSetStream(solver, 0);

    cusparseMatDescr_t descrA;
    cusparseCreateMatDescr(&descrA);
    
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL);
    cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO);

    // -----------------------------
    // LER megoldása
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
    // Megoldás visszamásolása Host-ra
    // -----------------------------
    cudaMemcpy(hH.data(), dX, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "Solution x:\n";
    for (int i = 0; i < n; i++) {
        std::cout << hH[i] << "\n";
    }

    // lefoglalt címek felszabadítása
    cudaFree(dRowPtr);
    cudaFree(dColInd);
    cudaFree(dVal);
    cudaFree(dB);
    cudaFree(dX);

    cusolverSpDestroy(solver);
    cusparseDestroyMatDescr(descrA);

    return 0;*/
}