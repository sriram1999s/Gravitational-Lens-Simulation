#pragma once

#include <vector>

struct Vector3D {
    double x;
    double y;
    double z;
};

Vector3D operator-(const Vector3D& a, const Vector3D& b);
double operator*(const Vector3D& a, const Vector3D& b);
Vector3D operator*(const Vector3D& a, double scalar);
Vector3D operator+(const Vector3D& a, const Vector3D& b);

Vector3D compute_delta_v(
    const std::vector<Vector3D>& points,
    const Vector3D& ray_origin,
    const Vector3D& ray_dir
);