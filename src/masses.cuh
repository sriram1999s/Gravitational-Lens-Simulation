#pragma once

#include <vector>
#include "common.cuh"

struct HostMasses {
    std::vector<float> x, y, z, k;
    int size() const { return (int)x.size(); }
};

Masses upload_masses(const HostMasses& h, float eps2);

bool verify_masses(const Masses& m, const HostMasses& h);

void free_masses(Masses& m);
