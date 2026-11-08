#include "masses.cuh"

static float* to_device(const std::vector<float>& v)
{
    float* d = nullptr;
    size_t bytes = v.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d, bytes));
    CUDA_CHECK(cudaMemcpy(d, v.data(), bytes, cudaMemcpyHostToDevice));
    return d;
}

Masses upload_masses(const HostMasses& h, float eps2)
{
    Masses m;
    m.x = to_device(h.x);
    m.y = to_device(h.y);
    m.z = to_device(h.z);
    m.k = to_device(h.k);
    m.n = h.size();
    m.eps2 = eps2;
    return m;
}

bool verify_masses(const Masses& m, const HostMasses& h)
{
    int nm = h.size();
    size_t mb = nm * sizeof(float);
    std::vector<float> cx(nm), cy(nm), cz(nm), ck(nm);
    CUDA_CHECK(cudaMemcpy(cx.data(), m.x, mb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cy.data(), m.y, mb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cz.data(), m.z, mb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ck.data(), m.k, mb, cudaMemcpyDeviceToHost));
    for (int i = 0; i < nm; ++i) {
        if (cx[i] != h.x[i] || cy[i] != h.y[i] || cz[i] != h.z[i] || ck[i] != h.k[i]) {
            printf("masses round-trip FAILED at index %d\n", i);
            return false;
        }
    }
    printf("masses round-trip OK (%d points)\n", nm);
    return true;
}

void free_masses(Masses& m)
{
    CUDA_CHECK(cudaFree((void*)m.x));
    CUDA_CHECK(cudaFree((void*)m.y));
    CUDA_CHECK(cudaFree((void*)m.z));
    CUDA_CHECK(cudaFree((void*)m.k));
    m = Masses{};
}
