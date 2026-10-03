Feladatleírás (angol nyelven)

In Computer Graphics the micro geometry is rendered with the help of Normal Map textures. The pixels of a normal map describe normal coordinates, so when it is applied to a rendered surface, the surface normal can be perturbed by the fetched coordinates in Frenet-frame. It is wide-spread method, but has some drawbacks. Therefore nowadays Height Map representation is used. It means that instead of normal vectors, the texture simply contains a height perturbation in surface normal direction. The normal map can be computed on-the-fly by numerical derivation.

In practice we can assume, that any normal map “comes” from derivation of a height map scalar field, in a way that N=xSySxSyS, where N is the resulting normal vector, S is the scalar
field. Also, N’s coordinates are between -1 and 1. In order to store them in a texture pixel, the coordinates are linearly transformed to the span of 0..1.

The task is, that for an input Normal Map the application should estimate the assumed underlying scalar field. We do not need to handle and surface non-linearity, simply we can work in a rectangular parametric space (e.g. texture coordinates).

The solution:
The “traditional” solution is that a Poisson-system is established, where the unknown is the scalar-field. Solving the system (and potentially a scale normalization) gives the estimate we want.




**Megoldás lépései:**
1) Fájl beolvasása
2) pixelenként megfelelő intervallumra hozás, kiszámítani a gradienseket (p(x,y) és q(x,y)). Ezt könnyű párhuzamosítani, mivel milliószor kell megtenni, de minden pixelre egyszerű, egymástól független műveletet kell elvégezni.

cuBLAS megoldás:
3) Cél olyan h magasságfüggvényt keresni, hogy (hx-p)^2+(hy-q)^2 integrálja, azaz h négyzetes eltérése minimális
A*h = b Poisson rendszer felállítása.
- A mátrix:=pixelek relációi, szomszédos pixelek -1, saját pixel 4, ritka mátrix. Széleken nem elérhető mind a 4 szomszéd

PROBLÉMA!
A mátrix ha pl. 1000\*1000px méretű képet adunk, már 1,000,000\*1,000,000 integer lesz, ami terabyte-os nagyságrend. Ezt nyilvánvalóan nem tudjuk se létrehozni, se tárolni.

Helyette: cuSPARSE és cuBLAS segítségével egy ritka A mátrixot hozunk létre, amit CSR (Compressed Sparse Row)-ként tárolunk

- h: magasságfüggvény, ezt keressük
- b:= ∂x/∂p​ + ∂y/∂q​, gyakorlatban (p(i,j)-p(i-1,j))+(q(i,j)-q(i,j-1)). Széleknél ez nem biztos lehetséges, i és i-1 helyett i+1 és i-vel számolunk (j hasonlóan).
4) megoldani ezt az egyenletrendszert. Ezt a feladat engedi GPU könyvtárak segítségével
ezt két módszerrel is kéri a feladat
- Direkt megoldás: én esetemben cusolver, QR felbontással használtam
- Inverz FFT (cuFFT), [a csatolt dokumentum alapján](https://webdocs.cs.ualberta.ca/~vis/courses/CompVis/readings/photometric/FrankotIntegrpami88.pdf)

5) h bármilyen számokat tartalmazhat, megfelelő intervallumra kell őket hozni. Ehhez megkeressük h minimumát, maximumát, és lineáris transzformáljuk 0-1 intervallumra. Ezt lehet párhuzamosítani (mind a maximum és minimum érték keresését redukcióval, mind a pixelenkénti transzformációt)
6) kirajzoljuk az eredményt

Eredmények:

| méret      | direct | IFFT   |
| ---------- | ------ | ------ |
| 64x64      | 50ms   | 4ms    |
| 128x128    | 300ms  | 4ms    |
| 256x256    | 2400ms | 4.5ms  |
| 512x512    | N/A    | 5ms    |
| 1024x1024  | N/A    | 10ms   |

Ennél nagyobb képekre nem ad helyes megoldást egyik módszer se a jelenlegi verzióban