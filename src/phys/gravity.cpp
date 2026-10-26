#include "gravity.hpp"

// precomputed 4GM/c^2 value. (Assumes 1e6 kg (1000 tonnes) to be one point of mass)
constexpr double CONSTANT_COMPONENT = 4.0 * 6.67e-11 * 1e6 / (2.99 * 2.99e16);

Vector3D operator-(const Vector3D& a, const Vector3D& b){
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

double operator*(const Vector3D& a, const Vector3D& b){
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

Vector3D operator*(const Vector3D& a, double l){
    return {l*a.x, l*a.y, l*a.z};
}

Vector3D operator+(const Vector3D& a, const Vector3D& b){
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vector3D compute_delta_v(const std::vector<Vector3D>& points, const Vector3D& ray_origin, const Vector3D& ray_dir){
    Vector3D delta_v = {0.0, 0.0, 0.0};
    Vector3D rayorigin_to_mass;
    Vector3D closest_point;
    Vector3D impact_vector;

    const double ray_dir_norm = ray_dir * ray_dir;
    for (std::size_t i = 0; i < points.size(); i++){
        // calculate w vector, w = m - p
        rayorigin_to_mass = points[i] - ray_origin;

        // calculate p_c = v * dot(v, w)
        closest_point = ray_dir * ((ray_dir * rayorigin_to_mass) / ray_dir_norm);

        // b = m - p_c
        impact_vector = rayorigin_to_mass - closest_point;

        const double impact_vector_norm = impact_vector * impact_vector;

        //delta_v = CONST * b
        delta_v = delta_v + impact_vector * (CONSTANT_COMPONENT / impact_vector_norm);
    }
    return delta_v;
}

