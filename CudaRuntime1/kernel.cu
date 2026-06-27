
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

__global__ void setVectors(const unsigned char* dimg, float* dP, float* dQ, int w, int h, int c, int* dARowPtr, int* dAColInd, float* dAVal, float* dH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int y = idx / w;
    int x = idx % w;
    if (x >= w || y >= h) return;
    //dARowPtr beállítása
    int top_missing = min(idx+1, w);
    int bottom_missing = max(0, idx - (h - 1) * w + 1);
    int left_missing = (idx / w) + 1;
    int right_missing = idx / w + ((idx % w) == (w - 1));
    dARowPtr[idx + 1] = 5 * (idx + 1) - top_missing - bottom_missing - left_missing - right_missing-2;

    //dAColInd és dAVal beállítása
    int hi = dARowPtr[idx + 1];
    int neighbours = 1;
    neighbours += (x > 0);
    neighbours += (y > 0);
    neighbours += (x < w - 1);
    neighbours += (y < h - 1);
    int nb2 = neighbours-1;
    if (idx != 0) {
        if (y > 0) {
            dAColInd[hi - neighbours] = idx - w;
            dAVal[hi - neighbours] = -1;
            neighbours--;
        }
        if (x > 0) {
            dAColInd[hi - neighbours] = idx - 1;
            dAVal[hi - neighbours] = -1;
            neighbours--;
        }
        dAColInd[hi - neighbours] = idx;
        dAVal[hi - neighbours] = nb2;
        neighbours--;
        if (x < w - 1) {
            dAColInd[hi - neighbours] = idx + 1;
            dAVal[hi - neighbours] = -1;
            neighbours--;
        }
        if (y < h - 1) {
            dAColInd[hi - neighbours] = idx + w;
            dAVal[hi - neighbours] = -1;
            neighbours--;
        }
    }
    else {
        dAColInd[0] = 0;
        dAVal[0] = 1;
    }


    //dP és dQ gradiensek beállítása
    unsigned char R = dimg[idx * c];
    unsigned char G = dimg[idx * c + 1];
    unsigned char B = dimg[idx * c + 2];

    float nx = (R / 255.0f) * 2.0f - 1.0f;
    float ny = (G / 255.0f) * 2.0f - 1.0f;
    float nz = (B / 255.0f) * 2.0f - 1.0f;

    float len = sqrtf(nx * nx + ny * ny + nz * nz + 1e-8f);
    nx /= len;
    ny /= len;
    nz /= len;

    nz = fmaxf(nz, 0.05f);

    dP[idx] = -nx / nz;
    dQ[idx] = -ny / nz;
}
__global__ void setDBVector(const float* dP, const float* dQ, int w, int h, float* dB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int y = idx / w;
    int x = idx % w;
    if (x >= w || y >= h) return;
    if (x > 0 && y > 0) dB[idx] = (dP[idx] - dP[idx - w]) + (dQ[idx] - dQ[idx - 1]);
    else if (x > 0 && y == 0) dB[idx] = (dP[idx] - dP[idx - w]) + (dQ[idx + 1] - dQ[idx]);
    else if (x == 0 && y > 0) dB[idx] = (dP[idx + w] - dP[idx]) + (dQ[idx] - dQ[idx - 1]);
    else if (x == 0 && y == 0) dB[idx] = 0;
}


int main() {

    

    //Nomralmap beolvasása
    int w, h, c;
    unsigned char* img = stbi_load("image.png", &w, &h, &c, 3);
    c = 3;
    if (!img) {
        std::cout << "Kép betöltése sikertelen" << std::endl;
        return 1;
    }


    
    int n = w*h;
    int nnz = (5*n-(2*h+2*w))-2;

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
    hH[0] = 0;

    // -----------------------------
    // Device memória lefoglalása és másolása
    // -----------------------------
    int* dARowPtr, * dAColInd;
    float* dAVal, * dB, * dH, * dP, *dQ;
    unsigned char* dimg;
    

    cudaMalloc(&dimg, n * c * sizeof(unsigned char));
    cudaMalloc(&dARowPtr, (n + 1) * sizeof(int));
    cudaMalloc(&dAColInd, nnz * sizeof(int));
    cudaMalloc(&dAVal, nnz * sizeof(float));
    cudaMalloc(&dB, n * sizeof(float));
    cudaMalloc(&dH, n * sizeof(float));
    cudaMalloc(&dP, n * sizeof(float));
    cudaMalloc(&dQ, n * sizeof(float));

    cudaMemcpy(dimg, img, n*c*sizeof(unsigned char), cudaMemcpyHostToDevice);

    // -----------------------------
    // A mátrix, illetve b vektor kiszámítása
    // -----------------------------
    int threadsPerBlock = 256;
    int numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;
    setVectors << <numBlocks, threadsPerBlock >> > (dimg, dP, dQ, w, h, c, dARowPtr, dAColInd, dAVal, dH);
    setDBVector << <numBlocks, threadsPerBlock >> > (dP, dQ, w, h, dB);
    cudaMemcpy(hARowPtr.data(), dARowPtr, (n+1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hAColInd.data(), dAColInd, (nnz) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hAVal.data(), dAVal, (nnz) * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hB.data(), dB, (n) * sizeof(float), cudaMemcpyDeviceToHost);
    int j = 0;
    for (int i = 0; i < 1000; i++) {
        std::cout << hAColInd[i] << " " << hAVal[i] << ";";
        if (std::find(hARowPtr.begin(), hARowPtr.end(), i+1) != hARowPtr.end()) {
            std::cout << " = " << hB[j] <<"\n";
            j++;
        }
    }


    cudaFree(dP);
    cudaFree(dQ);
    stbi_image_free(img);
    cudaFree(dimg);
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
        dAVal,
        dARowPtr,
        dAColInd,
        dB,
        1e-6,
        1,       
        dH,
        &singularity
    );

    // -----------------------------
    // Megoldás visszamásolása Host-ra
    // -----------------------------
    cudaMemcpy(hH.data(), dH, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "Solution x:\n";
    for (int i = 0; i < n; i++) {
        std::cout << hH[i] << "\n";
    }
    std::cout << std::endl;


    // lefoglalt címek felszabadítása
    cudaFree(dARowPtr);
    cudaFree(dAColInd);
    cudaFree(dAVal);
    cudaFree(dB);
    cudaFree(dH);

    cusolverSpDestroy(solver);
    cusparseDestroyMatDescr(descrA);
    
    return 0;
}