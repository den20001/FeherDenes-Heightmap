                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <iostream>
//Matrix helper libraries
#include <cublas_v2.h>
#include <cusparse.h>
#include <cusolverSp.h>
#include <cufft.h>
#include <cmath>
#include <vector>
//PNG helper libraries
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#define CHECK_CUDA(call)                                                   \
do {                                                                       \
    cudaError_t err = call;                                                \
    if (err != cudaSuccess) {                                              \
        std::cerr << "CUDA hiba: " << cudaGetErrorString(err)              \
                  << " (" << __FILE__ << ":" << __LINE__ << ")\n";         \
        std::exit(EXIT_FAILURE);                                           \
    }                                                                      \
} while (0)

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
__global__ void setDBVector(const float* dP, const float* dQ, int w, int h, float* dB){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h) return;

    int x = idx % w;
    int y = idx / w;

    float div = 0.0f;

    // ∂p/∂x
    if (x < w - 1)
        div += dP[idx + 1] - dP[idx];
    else
        div += -dP[idx]; // Neumann boundary

    if (x > 0)
        div += dP[idx] - dP[idx - 1];

    // ∂q/∂y
    if (y < h - 1)
        div += dQ[idx + w] - dQ[idx];
    else
        div += -dQ[idx];

    if (y > 0)
        div += dQ[idx] - dQ[idx - w];

    dB[idx] = div;
}
__global__ void selectMinMax(float* dMin, float* dMax, int i, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * i + i / 2 >= n) {
        return;
    }
    else {
        dMin[idx * i] = min(dMin[idx * i], dMin[idx * i + i / 2]);
        dMax[idx * i] = max(dMax[idx * i], dMax[idx * i + i / 2]);
    }
}
__global__ void heights_to_image(float* dH, unsigned char* output, float mini, float diff, int n, bool flipheight) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n) return;
    dH[idx] -= mini;
    dH[idx] /= diff;
    dH[idx] *= 255.0f;
    if (flipheight) {
        dH[idx] -= 255.0f;
        dH[idx] *= -1;
    }
    if (dH[idx] > 255) dH[idx] = 255;
    if (dH[idx] < 0) dH[idx] = 0;

    output[idx] = (unsigned char)dH[idx];
}
// ------------------------------
// Spectral Poisson solver kernel
// ------------------------------
__global__ void apply_poisson_filter(
    cufftComplex* F,
    int Nx, int Ny)
{
    int kx = blockIdx.x * blockDim.x + threadIdx.x;
    int ky = blockIdx.y * blockDim.y + threadIdx.y;

    int Nx_c = Nx / 2 + 1;

    if (kx >= Nx_c || ky >= Ny) return;

    int idx = ky * Nx_c + kx;

    float wx = 2.0f * 3.141592654 * kx / Nx;
    float wy = 2.0f * 3.141592654 * ky / Ny;

    float lambda =
        -4.0f +
        2.0f * cosf(wx) +
        2.0f * cosf(wy);

    // DC mode fix (singular)
    if (kx == 0 && ky == 0) {
        F[idx].x = 0.0f;
        F[idx].y = 0.0f;
        return;
    }

    float inv_lambda = 1.0f / lambda;

    F[idx].x *= inv_lambda;
    F[idx].y *= inv_lambda;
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
    cudaDeviceSynchronize();

    setDBVector << <numBlocks, threadsPerBlock >> > (dP, dQ, w, h, dB);
    //debug rész

    cudaFree(dP);
    cudaFree(dQ);
    stbi_image_free(img);
    cudaFree(dimg);
    // -----------------------------
    // cuSOLVER beálllítások
    // -----------------------------
    cusolverSpHandle_t solver;
    cusparseMatDescr_t descrA;
    cusolverSpCreate(&solver);
    cusolverSpSetStream(solver, 0);
    cusparseCreateMatDescr(&descrA);
    cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL);
    cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO);
    int singularity = -1;
    // -----------------------------
    // LER megoldása, QR módszerrel
    // -----------------------------
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));
    cusolverSpScsrlsvqr(
        solver,
        n,
        nnz,
        descrA,
        dAVal,
        dARowPtr,
        dAColInd,
        dB,
        1e-6,
        0,       
        dH,
        &singularity
    );
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    std::cout << "Time spent on solving with QR (ms): " << ms << std::endl;

    // -----------------------------
    // Megkapott vektort megfelelő intervallumra kell hozni, amihez tudni kell legkisebb és legnagyobb elemét
    // -----------------------------
    float* dMin, *dMax;
    cudaMalloc(&dMin, n * sizeof(float));
    cudaMalloc(&dMax, n * sizeof(float));
    cudaMemcpy(dMin, dH, n*sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(dMax, dH, n * sizeof(float), cudaMemcpyDeviceToDevice);
    float mini; float maxi;
    for (int i = 2; i < n; i *= 2) {
        int threadsPerBlock = 256;
        int numBlocks = ((n/i) + threadsPerBlock - 1) / threadsPerBlock;
        selectMinMax << <numBlocks, threadsPerBlock >> > (dMin, dMax, i, n);
        cudaDeviceSynchronize();
    }
    std::vector<float> hMin, hMax;
    hMin.resize(n); hMax.resize(n);
    cudaMemcpy(hMin.data(), dMin, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hMax.data(), dMax, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dMin);
    cudaFree(dMax);

    mini = hMin[0];
    maxi = hMax[0];

    float diff = maxi - mini;
    std::vector<unsigned char> output_image(n * 1);//1, mivel GrayScale image-t készítünk
    unsigned char* d_output_image;
    cudaMalloc(&d_output_image, n * sizeof(unsigned char));
    threadsPerBlock = 256;
    numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;

    heights_to_image << <numBlocks, threadsPerBlock >> > (dH, d_output_image, mini, diff, n, false);
    cudaMemcpy(output_image.data(), d_output_image, n * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    cudaDeviceSynchronize();
    // -----------------------------
    // Megoldás visszamásolása Host-ra
    // -----------------------------
    stbi_write_png(
        "outputDirect.png",
        w,
        h,
        1,
        output_image.data(),
        w * 1
    );

    // Eddig tartott a direkt megoldás, innentől FFT

    float* dHFFT;
    cufftComplex* d_F;

    cudaMalloc(&dHFFT, n * sizeof(float));
    cudaMalloc(&d_F, w * (h / 2 + 1) * sizeof(cufftComplex));

    cufftHandle plan_fwd, plan_inv;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));
    cufftPlan2d(&plan_fwd, w, h, CUFFT_R2C);
    cufftPlan2d(&plan_inv, w, h, CUFFT_C2R);

    cufftExecR2C(plan_fwd, dB, d_F);

    dim3 block2(16, 16);
    dim3 grid2((w / 2 + 1 + 15) / 16, (h + 15) / 16);
    apply_poisson_filter << <grid2, block2 >> > (d_F, w, h);

    cufftExecC2R(plan_inv, d_F, dHFFT);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    std::cout << "Time spent on solving with FFT (ms): " << ms;
    // -----------------------------
    // Megkapott vektort megfelelő intervallumra kell hozni, amihez tudni kell legkisebb és legnagyobb elemét
    // -----------------------------
    cudaMalloc(&dMin, n * sizeof(float));
    cudaMalloc(&dMax, n * sizeof(float));
    cudaMemcpy(dMin, dHFFT, n * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaMemcpy(dMax, dHFFT, n * sizeof(float), cudaMemcpyDeviceToDevice);
    for (int step = 2; step <= n; step *= 2)
    {
        int comparisons = (n + step - 1) / step;
        int threadsPerBlock = 256;
        int numBlocks = (comparisons + threadsPerBlock - 1) / threadsPerBlock;
        selectMinMax << <numBlocks, threadsPerBlock >> > (dMin, dMax, step, n);
        cudaDeviceSynchronize();
    }
    cudaMemcpy(hMin.data(), dMin, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hMax.data(), dMax, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dMin);
    cudaFree(dMax);

    mini = hMin[0];
    maxi = hMax[0];

    diff = maxi - mini;
    cudaMalloc(&d_output_image, n * sizeof(unsigned char));
    threadsPerBlock = 256;
    numBlocks = (n + threadsPerBlock - 1) / threadsPerBlock;

    heights_to_image << <numBlocks, threadsPerBlock >> > (dHFFT, d_output_image, mini, diff, n, false);
    cudaMemcpy(output_image.data(), d_output_image, n * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    
    // --------------------------
    // 7. Kép kirajzolása
    // --------------------------

    stbi_write_png(
        "outputFFT.png",
        w,
        h,
        1,
        output_image.data(),
        w * 1
    );

    // lefoglalt címek felszabadítása
    cufftDestroy(plan_fwd);
    cufftDestroy(plan_inv);
    cudaFree(dHFFT);
    cudaFree(d_F);
    cudaFree(dARowPtr);
    cudaFree(dAColInd);
    cudaFree(dAVal);
    cudaFree(dB);
    cudaFree(dH);
    cusolverSpDestroy(solver);
    cusparseDestroyMatDescr(descrA);
    return 0;
}                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             