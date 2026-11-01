#pragma once

// Minimal PLY reader for point clouds: reads x, y, z of the "vertex" element.
// Supports `format ascii 1.0` and `format binary_little_endian 1.0`.
// Other vertex properties (normals, colours, ...) are skipped.
// Elements before "vertex" are skipped if they have fixed-size properties.
//
// Plain C++ (no CUDA) so it can be unit-tested with g++.

#include <string>
#include <vector>

struct PlyPoints {
    std::vector<float> x, y, z;
    size_t size() const { return x.size(); }
};

// Returns true on success. On failure, `err` explains why.
bool load_ply(const std::string& path, PlyPoints& out, std::string& err);
