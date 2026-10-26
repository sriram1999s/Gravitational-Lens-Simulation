#include "gravity.hpp"
#include <iostream>
#include <fstream>


int main(int argc, char* argv[]){
    std::ifstream input(argv[1]);

    Vector3D ray_origin;
    Vector3D ray_dir;
    std::vector<Vector3D> points;

    input >> ray_origin.x >> ray_origin.y >> ray_origin.z;

    input >> ray_dir.x >> ray_dir.y >> ray_dir.z;

    Vector3D point;

    // uncomment to take input from file
    // while(input >> point.x >> point.y >> point.z){
    //     points.push_back(point);
    // }
    point.x = 1;
    point.y = 0;
    point.z = 0;
    for(int i = 0; i < 1e9 ; i++){
        points.push_back(point);
    }


    const Vector3D delta_v = compute_delta_v(points, ray_origin, ray_dir);
    ray_dir = ray_dir + delta_v;
    ray_dir = ray_dir * (1 / (ray_dir * ray_dir));

    std::cout << "Delta computation: " << delta_v.x << ' ' << delta_v.y << ' ' << delta_v.z << '\n';
    
    std::cout << "Final delta: " << ray_dir.x << ' ' << ray_dir.y << ' ' << ray_dir.z << '\n';

    return 0;
}
