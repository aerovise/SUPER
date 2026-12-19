// Offline check of the MARSIM renderer, no ROS master needed: renders the map from a fixed list of poses and
// writes every published cloud to a binary file, so two builds (or MARSIM_RENDER_PRUNE=1 / 0) can be compared.
//   render_equiv <config.yaml> <out.bin> [timing]
// File layout: per pose, int32 point count then count * 4 float32 (x, y, z, intensity).
// Run under xvfb (the renderer needs an OpenGL context). The renderer's RNG is seeded, and poses are always
// rendered in the same order, so the lidar pattern is identical between runs.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <vector>

#include <marsim_render/config.hpp>
#include <marsim_render/marsim_render.hpp>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: render_equiv <config.yaml> <out.bin> [timing]" << std::endl;
        return 2;
    }
    pcl::console::setVerbosityLevel(pcl::console::VERBOSITY_LEVEL::L_ERROR);
    marsim::MarsimRender::Ptr render = std::make_shared<marsim::MarsimRender>(argv[1]);
    FILE* f = std::fopen(argv[2], "wb");
    if (f == nullptr) {
        std::cerr << "cannot open " << argv[2] << std::endl;
        return 2;
    }

    struct Pose { float x, y, z, yaw, pitch, roll; };
    std::vector<Pose> poses = {
        {-11.0f, -8.0f, 1.5f, 1.5741f, 0.0f, 0.0f},    // scenario start
        {0.0f, 0.0f, 1.5f, 0.0f, 0.0f, 0.0f},
        {10.0f, 12.0f, 2.0f, 2.3f, 0.1f, -0.05f},
        {-20.0f, 20.0f, 0.8f, -1.0f, 0.0f, 0.0f},
        {18.5f, -17.0f, 4.5f, 3.0f, -0.2f, 0.15f},
        {-24.0f, -24.0f, 1.0f, 0.7f, 0.0f, 0.0f},      // map corner, outermost trees
        {5.3f, -2.2f, 1.2f, -2.4f, 0.0f, 0.0f},
        {-3.0f, 9.0f, 3.0f, 1.0f, 0.3f, 0.0f},
    };
    // plus 40 pseudo-random poses over the 50 m x 50 m x 5 m map (fixed LCG, so every run gets the same ones)
    uint32_t rng = 12345u;
    auto uni = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng >> 8) / 16777216.0f;
    };
    for (int i = 0; i < 40; i++) {
        poses.push_back({-24.0f + 48.0f * uni(), -24.0f + 48.0f * uni(), 0.3f + 4.4f * uni(),
                         -3.1f + 6.2f * uni(), -0.4f + 0.8f * uni(), -0.3f + 0.6f * uni()});
    }
    // plus 48 poses 1.4 to 13.6 m from tree points (footprints of about 4 to 20 px), looking at them: 8 map points
    // between 1.8 and 2.2 m high, spread evenly through the map order, each seen from 6 distances
    {
        pcl::PointCloud<pcl::PointXYZI>::Ptr map;
        render->getGlobalMap(map);
        std::vector<pcl::PointXYZI> trunk;
        for (const auto& mp : map->points) {
            if (mp.z > 1.8f && mp.z < 2.2f) {
                trunk.push_back(mp);
            }
        }
        const float dists[6] = {1.4f, 2.5f, 4.0f, 6.5f, 9.5f, 13.6f};
        for (int k = 0; k < 8 && !trunk.empty(); k++) {
            const pcl::PointXYZI& tp = trunk[(trunk.size() / 8) * k + trunk.size() / 16];
            for (float d : dists) {
                const float a = 6.2831853f * uni();
                const float px = tp.x + d * std::cos(a), py = tp.y + d * std::sin(a);
                poses.push_back({px, py, 1.5f, std::atan2(tp.y - py, tp.x - px), 0.0f, 0.0f});
            }
        }
    }
    const bool timing = argc > 3;
    double t = 0.0;
    int idx = 0;
    for (const auto& p : poses) {
        const Eigen::Quaternionf q = Eigen::AngleAxisf(p.yaw, Eigen::Vector3f::UnitZ()) *
                                     Eigen::AngleAxisf(p.pitch, Eigen::Vector3f::UnitY()) *
                                     Eigen::AngleAxisf(p.roll, Eigen::Vector3f::UnitX());
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
        const int reps = timing ? 5 : 1;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) {
            cloud.reset(new pcl::PointCloud<pcl::PointXYZI>);
            render->renderOnceInWorld(Eigen::Vector3f(p.x, p.y, p.z), q, t, cloud);
            t += 0.1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        const int32_t n = static_cast<int32_t>(cloud->size());
        std::fwrite(&n, sizeof(n), 1, f);
        for (const auto& pt : cloud->points) {
            const float v[4] = {pt.x, pt.y, pt.z, pt.intensity};
            std::fwrite(v, sizeof(float), 4, f);
        }
        std::cout << "pose " << idx++ << ": " << n << " points";
        if (timing) {
            std::cout << ", " << ms << " ms/frame";
        }
        std::cout << std::endl;
    }
    std::fclose(f);
    return 0;
}
