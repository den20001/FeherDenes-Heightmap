Task description

In Computer Graphics the micro geometry is rendered with the help of Normal Map textures. The pixels of a normal map describe normal coordinates, so when it is applied to a rendered surface, the surface normal can be perturbed by the fetched coordinates in Frenet-frame. It is wide-spread method, but has some drawbacks. Therefore nowadays Height Map representation is used. It means that instead of normal vectors, the texture simply contains a height perturbation in surface normal direction. The normal map can be computed on-the-fly by numerical derivation.

In practice we can assume, that any normal map “comes” from derivation of a height map scalar field, in a way that N=xSySxSyS, where N is the resulting normal vector, S is the scalar
field. Also, N’s coordinates are between -1 and 1. In order to store them in a texture pixel, the coordinates are linearly transformed to the span of 0..1.

The task is, that for an input Normal Map the application should estimate the assumed underlying scalar field. We do not need to handle and surface non-linearity, simply we can work in a rectangular parametric space (e.g. texture coordinates).

The solution:
The “traditional” solution is that a Poisson-system is established, where the unknown is the scalar-field. Solving the system (and potentially a scale normalization) gives the estimate we want.




**Solution steps:**
1) Read the file
2) per pixel bring the values to the 0-1 interval, calculate gradients (p(x,y) és q(x,y)). This is easy to parralelize, as it has to be done independently for millions of pixels

cuBLAS solution:
3) Goal is to create an h height function where integral of (hx-p)^2+(hy-q)^2, so h the height's squared deviation is minimal
Construct an A*h = b Poisson system.
- A matrix:= relation of neightbouring pixels, neighbouring pixels get -1, while our owwn gets +4. Adjusted on the edges, as they of course don't have 4 neighbours

PROBLEM!
The matrix at for example 1000\*1000px size picture, already contains 1,000,000\*1,000,000 integers, which is would take terabytes to store, which obviously is not practical

Instead: with the help of cuSPARSE and cuBLAS construct sparse A matrix, using CSR (Compressed Sparse Row)

- h: height function, our solution
- b:= ∂x/∂p​ + ∂y/∂q​, in practice (p(i,j)-p(i-1,j))+(q(i,j)-q(i,j-1)). At the edges and corners as there aren't 4 neighbours instead of i and i-1 we use i+1 és i-vel (other edges similarly).
4) Solve this equation. The original task allows the use of helper libraries for this 
We are gonna implement, then compare 2 different methods
- Direct solution: in my case cusolver, with QR decomposition
- Inverse FFT (cuFFT), [based on this document](https://webdocs.cs.ualberta.ca/~vis/courses/CompVis/readings/photometric/FrankotIntegrpami88.pdf)

5) h can now contain any numbers, so they have to be brought to a displayable interval. For this, we look for the minimum and maximum of h, and then linearly transform all pixels. This can be parralelized (maximum and minimum search with reduction, and then transform pixel by pixel)
6) Draw the results

Eredmények:

| size       | direct | IFFT   |
| ---------- | ------ | ------ |
| 64x64      | 50ms   | 4ms    |
| 128x128    | 300ms  | 4ms    |
| 256x256    | 2400ms | 4.5ms  |
| 512x512    | N/A    | 5ms    |
| 1024x1024  | N/A    | 10ms   |

For larger pictures, the solving algorithms don't quite function correctly, and thus give wrong, or no results

Starting normal map

<img width="256" height="256" alt="image" src="https://github.com/user-attachments/assets/753efc41-aae5-47d1-b364-50f0e68f817a" />

Direct solution

<img width="256" height="256" alt="outputDirect" src="https://github.com/user-attachments/assets/9eb28241-df5e-4042-9b41-082716412203" />

Inverse FFT Solution

<img width="256" height="256" alt="outputFFT" src="https://github.com/user-attachments/assets/e9de1e40-1990-4e23-82ce-0770eddbf36e" />

