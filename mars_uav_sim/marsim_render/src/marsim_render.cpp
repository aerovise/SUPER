#include <utility>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <fstream>

#include "marsim_render/marsim_render.hpp"

namespace marsim {
    using namespace std::chrono;
    using namespace cv;
    using std::cout;
    using std::endl;
    using PointType = pcl::PointXYZI;

    void MarsimRender::input_dyn_clouds(pcl::PointCloud<pcl::PointXYZI> input_cloud) {
        this->dyn_clouds = std::move(input_cloud);
    }

    void MarsimRender::read_pointcloud_fromfile(const std::string& map_filename) {
        // glfw: initialize and configure
        // -----------------------------
        if(map_filename.empty()) {
            std::cerr << "Map file name is empty" << std::endl;
            return;
        }

        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW" << std::endl;
            return;
        }

        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

        glfwWindowHint(GLFW_VISIBLE, cfg_.depth_image_en ? GL_TRUE : GL_FALSE); // invisible window

        // glfw window creation
        // --------------------
        window = glfwCreateWindow(cfg_.width, cfg_.height, "Opengl_sim", nullptr, nullptr);
        if (window == nullptr) {
            std::cout << "Failed to create GLFW window" << std::endl;
            glfwTerminate();
            return;
        }

        glfwMakeContextCurrent(window);
        // glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
        // glfwSetCursorPosCallback(window, mouse_callback);
        // glfwSetScrollCallback(window, scroll_callback);

        // tell GLFW to capture our mouse
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

        // glad: load all OpenGL function pointers
        // ---------------------------------------
        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
            std::cout << "Failed to initialize GLAD" << std::endl;
            return;
        }
        else {
            std::cout << "GLAD init success" << std::endl;
        }

        // configure global opengl state
        // -----------------------------
        glEnable(GL_DEPTH_TEST);
        GLenum error = glGetError();
        if (error != GL_NO_ERROR) {
            std::cerr << "Error enabling GL_DEPTH_TEST: " << error << std::endl;
        }

        glEnable(GL_PROGRAM_POINT_SIZE);
        error = glGetError();
        if (error != GL_NO_ERROR) {
            std::cerr << "Error enabling GL_PROGRAM_POINT_SIZE: " << error << std::endl;
        }

        // glEnable(GL_POINT_SMOOTH);
        // error = glGetError();
        // if (error != GL_NO_ERROR) {
        //     std::cerr << "Error enabling GL_POINT_SMOOTH: " << error << std::endl;
        // }

        // build and compile our shader zprogram
        // ------------------------------------
        // //find current program path
        // char* cwd = NULL;
        // cwd = get_current_dir_name();
        // std::string current_path = cwd;
        // //delete one folder from current path
        // // current_path = current_path.substr(0, current_path.find_last_of("/"));
        // // current_path += "/kong_ws/src/Exploration_sim/uav_simulator/local_sensing/include/";
        const auto vertex_path = PATTERN_FILE_DIR("360camera.vs");
        const auto fragment_path = PATTERN_FILE_DIR("camera.fs");
        std::cout << "Load shader frome: " << vertex_path << std::endl;;
        ourShader = Shader(vertex_path.c_str(), fragment_path.c_str());

        // std::cout << "You Pushed a button, now open file: " << a_string.Get() << endl;
        load_pcd_file(map_filename, cloud_color_mesh);

        //downsample pointcloud
        // pcl::VoxelGrid<PointType> voxel_grid;
        // voxel_grid.setInputCloud(cloud_color_mesh.makeShared());
        // voxel_grid.setLeafSize(cfg_.downsample_res, cfg_.downsample_res, cfg_.downsample_res);
        // voxel_grid.filter(cloud_color_mesh);

        //Map process
        init_pointcloud_data();
        // preprocess(cloud_color_mesh,all_normals);
        cout << "Load data finish " << endl;

        // unsigned int VBO, VAO;
        glGenVertexArrays(1, &VAO);
        glGenBuffers(1, &VBO);
        glGenBuffers(1, &EBO);

        glBindVertexArray(VAO);
        glBindBuffer(GL_ARRAY_BUFFER, VBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(decimal_t) * 3 * (g_eigen_pt_vec.size() + 0), g_eigen_pt_vec.data(),
                     GL_STATIC_DRAW);  // the map never changes after load


        // position attribute
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(decimal_t), (void*)0);
        glEnableVertexAttribArray(0);
        // texture coord attribute
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(decimal_t), (void*)(3 * sizeof(decimal_t)));
        glEnableVertexAttribArray(1);

        // glGenBuffers(1, &EBO);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(unsigned int) * (points_index_infov.size() + 0),
                     points_index_infov.data(), GL_STATIC_DRAW);

        {
            const char* prune_env = std::getenv("MARSIM_RENDER_PRUNE");
            const std::string prune_mode = prune_env != nullptr ? prune_env : "";
            prune_enabled = prune_mode != "0";
            prune_check = prune_mode == "check";
            const char* thr_env = std::getenv("MARSIM_PRUNE_THREADS");
            prune_threads = std::max(1, thr_env != nullptr ? std::atoi(thr_env) : 4);
            const char* log_env = std::getenv("MARSIM_CHECK_LOG");
            chk_log_path = log_env != nullptr ? log_env : "";
            if (prune_enabled && cfg_.polar_resolution > 0.4f + 1e-6f) {
                // the prune's margins were validated at polar_resolution <= 0.4 deg (footprints of 2 px and up)
                std::cout << "[MARSIM] visibility pruning disabled: polar_resolution " << cfg_.polar_resolution
                          << " > 0.4 deg is outside the validated range" << std::endl;
                prune_enabled = false;
                prune_check = false;
            }
            const char* flog_env = std::getenv("MARSIM_FRAME_LOG");
            if (flog_env != nullptr && *flog_env != '\0') {
                frame_log.open(flog_env, std::ios::app);
            }
            if (prune_check) {
                const size_t npx = static_cast<size_t>(cfg_.width) * cfg_.height;
                chk_depth_full.resize(npx);
                chk_red_full.resize(npx);
                chk_depth_pruned.resize(npx);
                chk_red_pruned.resize(npx);
            }
            const size_t n_pts = g_eigen_pt_vec.size() / 2;
            cand_depth.resize(n_pts);
            cand_x.resize(n_pts);
            cand_y.resize(n_pts);
            cand_slo.resize(n_pts);
            cand_shi.resize(n_pts);
            zmin.reset(new std::atomic<uint32_t>[static_cast<size_t>(cfg_.width) * cfg_.height]);
            visible_idx.reserve(n_pts);
            std::cout << "[MARSIM] visibility pruning " << (prune_check ? "check" : prune_enabled ? "on" : "off")
                      << " (" << prune_threads << " threads)" << std::endl;
        }


        ourShader.use();


        // 查询并打印 OpenGL 设备信息
        const char* vendor = (const char*)glGetString(GL_VENDOR);
        const char* renderer = (const char*)glGetString(GL_RENDERER);
        const char* version = (const char*)glGetString(GL_VERSION);
        const char* shadingLanguageVersion = (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION);

        std::cout << "========== OpenGL Info ==========" << std::endl;
        std::cout << "Vendor: " << vendor << std::endl;
        std::cout << "Renderer: " << renderer << std::endl;
        std::cout << "OpenGL Version: " << version << std::endl;
        std::cout << "GLSL Version: " << shadingLanguageVersion << std::endl;
        std::cout << "========== OpenGL Info ==========" << std::endl;
    }

    void MarsimRender::chk_log(const std::string& line) {
        if (chk_log_path.empty()) {
            std::cout << line << std::endl;
            return;
        }
        std::ofstream f(chk_log_path, std::ios::app);
        f << line << std::endl;
    }

    MarsimRender::~MarsimRender() {
        if (prune_check) {
            chk_log("[MARSIM-CHECK] FINAL frames " + std::to_string(chk_frames) + " total_mismatch " +
                    std::to_string(chk_total_mismatch));
        }
        // 确保 OpenGL 上下文有效
        if (glfwGetCurrentContext()) {
            if (VAO != 0) {
                glDeleteVertexArrays(1, &VAO);
                VAO = 0; // 防止重复删除
            }
            if (VBO != 0) {
                glDeleteBuffers(1, &VBO);
                VBO = 0; // 防止重复删除
            }
        }

        glDeleteBuffers(1, &EBO); // 在适当的地方释放

        // 终止 GLFW
        glfwTerminate();
    }


    void MarsimRender::render_pointcloud(
        const Eigen::Vector3f& camera_pos,
        const Eigen::Quaternionf& camera_q,
        const decimal_t& t_pattern_start,
        pcl::PointCloud<PointType>::Ptr output_pointcloud
    ) {
        ScopeTimer timer("TOTAL", cfg_.print_time_consumption);
        const auto frame_t0 = std::chrono::steady_clock::now();

        //avia pattern
        {
            ScopeTimer timer("Fill pattern matrix",  cfg_.print_time_consumption);
            if (cfg_.lidar_type == AVIA) {
                pattern_matrix.setConstant(0);
                decimal_t w1 = 763.82589; //7294.0*2.0*3.1415926/60.0
                decimal_t w2 = -488.41293788; // -4664.0*2.0*3.1415926/60.0
                // int linestep = 2;
                // decimal_t point_duration = 0.000025;
                decimal_t point_duration = 0.000004167 * 6;

                decimal_t t_duration = 1.0 / cfg_.sensing_rate;
                decimal_t t_start = t_pattern_start;

                decimal_t scale_x = 0.48 * cfg_.width / 2.0;
                decimal_t scale_y = 0.43 * cfg_.height / 2.0;

                int linestep = ceil(1.4 / 0.2);
                // std::cout << "linestep = " << linestep << std::endl;

                for (decimal_t t_i = t_start; t_i < t_start + t_duration; t_i = t_i + point_duration) {
                    int x = round(scale_x * (cos(w1 * t_i) + cos(w2 * t_i))) + round(0.5 * cfg_.width);
                    int y = round(scale_y * (sin(w1 * t_i) + sin(w2 * t_i))) + round(0.5 * cfg_.height);

                    if (x > (cfg_.width - 1)) {
                        x = (cfg_.width - 1);
                    }
                    else if (x < 0) {
                        x = 0;
                    }

                    if (y > (cfg_.height - 1)) {
                        y = (cfg_.height - 1);
                    }
                    else if (y < 0) {
                        y = 0;
                    }

                    pattern_matrix(x, y) = 2; //real pattern
                    pattern_matrix(x, y + linestep) = 2;
                    pattern_matrix(x, y + 2 * linestep) = 2;
                    pattern_matrix(x, y + 3 * linestep) = 2;
                    pattern_matrix(x, y - linestep) = 2;
                    pattern_matrix(x, y - 2 * linestep) = 2;
                }
            }
            else if (cfg_.lidar_type == GENERAL_360) {
                pattern_matrix.setConstant(0);
                double step = static_cast<double>(cfg_.height) / 128.0;
                double random_offset = step * uniform_01(eng);
                for (size_t i = 0; i < 128; i++) {
                    int y = round(i * step + random_offset);
                    y = CLAMP(y, 0, cfg_.height-1);
                    for (int j = 0; j < cfg_.width; j++) {
                        pattern_matrix(j, y) = 2;
                    }
                }
            }
            else if (cfg_.lidar_type == MID_360) {
                pattern_matrix.setConstant(0);
                decimal_t point_duration = 1.0 / 200000.0;

                decimal_t t_duration = 1.0 / cfg_.sensing_rate;
                decimal_t t_start = t_pattern_start;

                //        decimal_t scale_x = 0.48 * cfg_.width / 2.0;
                //        decimal_t scale_y = 0.43 * cfg_.height / 2.0;
                decimal_t PI = 3.141519265357;

                for (decimal_t t_i = t_start; t_i < t_start + t_duration; t_i = t_i + point_duration) {
                    int x = (int(-round(-62050.63 * t_i + 3.11 * cos(314159.2 * t_i) * sin(628.318 * 2 * t_i))) % 360) /
                        cfg_.polar_resolution;
                    int y = round(
                            25.5 * cos(20 * PI * t_i) + 4 * cos(2 * PI / 0.006 * t_i) * cos(10000 * PI * t_i) + 22.5) /
                        cfg_.polar_resolution + round(0.5 * cfg_.height);

                    // ROS_INFO("X = %d, Y = %d",x,y);
                    if (x > (cfg_.width - 1)) {
                        x = (cfg_.width - 1);
                    }
                    else if (x < 0) {
                        x = 0;
                    }

                    if (y > (cfg_.height - 1)) {
                        y = (cfg_.height - 1);
                    }
                    else if (y < 0) {
                        y = 0;
                    }

                    pattern_matrix(x, y) = 2; // real pattern
                }
            }
        }


        //trans odom to matrix
        Eigen::Matrix3f body2world_matrix = camera_q.toRotationMatrix();
        body2world = body2world_matrix;
        glm::vec3 cameraPos = glm::vec3(camera_pos(0), camera_pos(1), camera_pos(2));
        camera = camera_pos;


        Eigen::Vector3f body_x, body_z;
        body_x << 1, 0, 0;
        body_z << 0, 0, 1;
        body_x = body2world_matrix * body_x;
        body_z = body2world_matrix * body_z;
        glm::vec3 cameraFront = glm::vec3(body_x(0), body_x(1), body_x(2));
        glm::vec3 cameraUp = glm::vec3(body_z(0), body_z(1), body_z(2));

        // std::cout << cameraUp.x << ", " << cameraUp.y << ", " << cameraUp.z << std::endl;
        // std::cout << cameraFront.x << ", " << cameraFront.y << ", " << cameraFront.z << std::endl;

        // render
        // ------
        if (!glfwGetCurrentContext()) {
            std::cerr << "OpenGL context is not current." << std::endl;
            return;
        }
        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW." << std::endl;
            return;
        }
        GLenum err;
        while ((err = glGetError()) != GL_NO_ERROR) {
            std::cerr << "OpenGL error: " << err << std::endl;
        }

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // activate shader
        ourShader.use();

        // pass projection matrix to shader (note that in this case it could change every frame)
        projection = glm::perspective((decimal_t)atan(((decimal_t)cfg_.width) / (2 * cfg_.fy)) * 2,
                                      (decimal_t)cfg_.width / (decimal_t)cfg_.height, cfg_.sensing_blind,
                                      cfg_.sensing_horizon);
        ourShader.setMat4("projection", projection);

        // camera/view transformation
        // view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);//original licfg_.sensing_blind project
        view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);
        ourShader.setMat4("view", view);

        glm::vec2 sensing_range = glm::vec2(cfg_.sensing_blind, cfg_.sensing_horizon);
        ourShader.setVec2("range", sensing_range);

        glm::vec2 fov = glm::vec2(cfg_.yaw_fov, cfg_.vertical_fov);
        ourShader.setVec2("fov", fov);

        glm::vec2 res = glm::vec2(cfg_.downsample_res, cfg_.polar_resolution);
        ourShader.setVec2("res", res);

        glm::mat3 rotation_mat;
        Eigen::Matrix3f world2body = body2world_matrix.transpose(); //

        for (size_t i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                rotation_mat[i][j] = world2body(j, i);
            }
        }

        // glm::mat3 rotation_mat = glm::make_mat3x3((body2world_matrix.transpose()));
        ourShader.setMat3("rot", rotation_mat);

        // glm::vec3 curpos = glm::vec3()
        ourShader.setVec3("pos", cameraPos);

        //translate matrix to eigen
        Eigen::Matrix4f eigen_view = Eigen::Matrix4f::Identity();
        for (size_t i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                eigen_view(i, j) = view[j][i];
            }
        }
        Eigen::Matrix4f eigen_proj = Eigen::Matrix4f::Identity();
        for (size_t i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                eigen_proj(i, j) = projection[i][j];
            }
        }
        camera2world = eigen_view.block<3, 3>(0, 0).transpose();
        // std::cout << eigen_view << std::endl;
        // std::cout << eigen_proj << std::endl;

        system_clock::time_point t0 = system_clock::now();

        glBindVertexArray(VAO);

        system_clock::time_point t1 = system_clock::now();

        const auto fov_check_dur = t1 - t0;

        //        duration<decimal_t> fovcheck_second(fov_check_dur);
        // std::cout << "FoV checker cost " << fovcheck_second.count() << " seconds" << std::endl;

        glPointSize(1);
        // glColor3f(1.0f,0.0f,0.0f);
        // glDrawArrays(GL_POINTS, 0, g_eigen_pt_vec.size()/2);
        // glDrawElements(GL_POINTS, g_eigen_pt_vec.size()/2, GL_UNSIGNED_INT, 0);
        if (prune_enabled) {
            select_visible_points(camera_pos, world2body);
            if (prune_check) {
                // reference: the whole map, depth and colour read back before the pruned set is drawn
                glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(unsigned int) * points_index_infov.size(),
                             points_index_infov.data(), GL_STREAM_DRAW);
                glDrawElements(GL_POINTS, points_index_infov.size(), GL_UNSIGNED_INT, 0);
                glReadPixels(0, 0, cfg_.width, cfg_.height, GL_DEPTH_COMPONENT, GL_FLOAT, chk_depth_full.data());
                glReadPixels(0, 0, cfg_.width, cfg_.height, GL_RED, GL_FLOAT, chk_red_full.data());
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            }
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(unsigned int) * visible_idx.size(),
                         visible_idx.data(), GL_STREAM_DRAW);
            glDrawElements(GL_POINTS, visible_idx.size(), GL_UNSIGNED_INT, 0);
            if (prune_check) {
                glReadPixels(0, 0, cfg_.width, cfg_.height, GL_DEPTH_COMPONENT, GL_FLOAT, chk_depth_pruned.data());
                glReadPixels(0, 0, cfg_.width, cfg_.height, GL_RED, GL_FLOAT, chk_red_pruned.data());
                long mism = 0;
                for (size_t k = 0; k < chk_depth_full.size(); k++) {
                    if (std::memcmp(&chk_depth_full[k], &chk_depth_pruned[k], sizeof(float)) != 0 ||
                        std::memcmp(&chk_red_full[k], &chk_red_pruned[k], sizeof(float)) != 0) {
                        mism++;
                    }
                }
                chk_frames++;
                chk_total_mismatch += mism;
                chk_log("[MARSIM-CHECK] frame " + std::to_string(chk_frames) + " drawn " +
                        std::to_string(visible_idx.size()) + " mismatch " + std::to_string(mism) + " total " +
                        std::to_string(chk_total_mismatch));
            }
        }
        else {
            glDrawElements(GL_POINTS, points_index_infov.size(), GL_UNSIGNED_INT, 0);
        }

        glfwSwapBuffers(window);
        glfwPollEvents();

        read_depth(16, depth_ptcloud_vec,output_pointcloud);

        if (frame_log.is_open()) {
            frame_log << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frame_t0).count()
                      << std::endl;
        }

        static int cnt = 0;
        static double total_t = timer.stop();
        cnt ++;
        total_t+=timer.stop();
        if(total_t > 0.1) {
            const auto fps = cnt / total_t;
            cnt = 0;
            total_t = 0;
            std::cout << " -- [MARSIM] Running FPS: " << fps << std::endl;
        }
    }

    // Select the map points worth sending to the rasteriser this frame.
    //
    // llvmpipe pays about 100 ns per submitted point on the calling thread (vertex stage, clip, binning), whether
    // or not the point ends up in the depth buffer, and the map has 1.7M points, most behind a nearer one.
    // The sensor range cannot prune them here (the 50 m map lies entirely within sensing_horizon), so this does
    // a conservative visibility test on all CPU cores before the draw, reproducing the vertex shader's projection:
    //   1. every point's range, window position and gl_PointSize are computed (as 360camera.vs does). The shader's
    //      size is 2 * ceil(asin(cover / range) / resolution); where that ceil is within rounding distance of a
    //      step, the size is only known to +-1 step, so a lower and an upper bound are kept (slo, shi);
    //   2. every point writes its depth into a per-pixel minimum over the pixels its square certainly covers
    //      (size slo, less a 0.3 px edge margin);
    //   3. a point is dropped only if every pixel its square could cover (size shi, plus the margin) already holds
    //      a depth more than 1 cm nearer, so the depth test rejects it everywhere.
    // Points the shader itself culls (outside [sensing_blind, sensing_horizon]) are dropped here too. Anything
    // uncertain (huge footprints, shader asin undefined) is kept, so the depth buffer, and hence the published
    // cloud, is the same as drawing every point. Indices stay in map order.
    void MarsimRender::select_visible_points(const Eigen::Vector3f& camera_pos, const Eigen::Matrix3f& world2body) {
        const int W = cfg_.width;
        const int H = cfg_.height;
        const long n = static_cast<long>(g_eigen_pt_vec.size() / 2);
        const float horizon = cfg_.sensing_horizon;
        const float blind = cfg_.sensing_blind;
        const float kx = 360.0f / cfg_.yaw_fov;
        const float ky = 360.0f / cfg_.vertical_fov;
        const float cover = 0.55f * 1.7321f * cfg_.downsample_res;
        const float res_rad = cfg_.polar_resolution * static_cast<float>(M_PI) / 180.0f;
        const float pi = static_cast<float>(M_PI);
        const float inf_f = std::numeric_limits<float>::infinity();
        uint32_t inf_bits;
        std::memcpy(&inf_bits, &inf_f, sizeof(inf_bits));
        const long n_pix = static_cast<long>(W) * H;
        const Eigen::Matrix3f R = world2body;
        const float cx = camera_pos.x(), cy = camera_pos.y(), cz = camera_pos.z();
        const float kEdge = 0.3f;            // pixels: slack on the rasteriser's coverage rule
        const float kMaxSplat = 4.0f;        // pixels: largest half-size written in pass 1
        const float kBigFootprint = 10.0f;   // pixels: half-size above which a point is kept without testing

        ScopeTimer timer_pass1("Prune pass 1 (project, splat)", cfg_.print_time_consumption);
        std::atomic<uint32_t>* zm = zmin.get();
        #pragma omp parallel for schedule(static) num_threads(prune_threads)
        for (long i = 0; i < n_pix; i++) {
            zm[i].store(inf_bits, std::memory_order_relaxed);
        }

        // pass 1: project, and splat guaranteed coverage into the per-pixel minimum
        #pragma omp parallel for schedule(static) num_threads(prune_threads)
        for (long i = 0; i < n; i++) {
            const Vec3f& p = g_eigen_pt_vec[2 * i];
            const float dx = static_cast<float>(p.x()) - cx;
            const float dy = static_cast<float>(p.y()) - cy;
            const float dz = static_cast<float>(p.z()) - cz;
            const float bx = R(0, 0) * dx + R(0, 1) * dy + R(0, 2) * dz;
            const float by = R(1, 0) * dx + R(1, 1) * dy + R(1, 2) * dz;
            const float bz = R(2, 0) * dx + R(2, 1) * dy + R(2, 2) * dz;
            const float depth = std::sqrt(bx * bx + by * by + bz * bz);
            // a margin on both ends: a point at the exact boundary is kept, never splatted
            if (depth > horizon + 0.01f || depth < blind - 0.01f) {
                cand_depth[i] = -1.0f;
                continue;
            }
            const float ndc_x = -std::atan2(by, bx) / pi * kx;
            const float ndc_y = std::atan2(bz, std::sqrt(bx * bx + by * by)) / pi * ky;
            if (!std::isfinite(depth) || !std::isfinite(ndc_x) || !std::isfinite(ndc_y)) {
                // NaN or inf coordinates: the shader result is undefined, so draw the point and never splat it
                cand_depth[i] = 1.0f;
                cand_x[i] = 0.0f;
                cand_y[i] = 0.0f;
                cand_slo[i] = 2.0f;
                cand_shi[i] = 1e6f;
                continue;
            }
            // yaw seam, vertical edge and poles: atan2 is unstable there, so the point is drawn and never splatted
            const bool unstable = std::fabs(ndc_x) > 1.0f - 1e-3f || std::fabs(ndc_y) > 1.0f - 1e-3f ||
                                  bx * bx + by * by <= (1e-3f * depth) * (1e-3f * depth);
            const float wx = (ndc_x + 1.0f) * 0.5f * static_cast<float>(W);
            const float wy = (ndc_y + 1.0f) * 0.5f * static_cast<float>(H);
            const float ratio = cover / depth;
            float slo, shi;
            if (ratio >= 0.99f) {
                slo = 2.0f;      // the shader's asin() is undefined or steep here: no guarantee, no bound
                shi = 1e6f;
            }
            else {
                const float s_raw = std::asin(ratio) / res_rad;
                const float k = std::ceil(s_raw);
                const float tol = 0.02f + 2e-5f * s_raw;   // distance to a ceil step below which the shader may differ
                const bool near_step = (k - s_raw < tol) || (s_raw - (k - 1.0f) < tol);
                slo = 2.0f * std::max(1.0f, near_step ? k - 1.0f : k);
                shi = 2.0f * (near_step ? k + 1.0f : k);
            }
            if (unstable) {
                shi = 1e6f;   // kept without testing
            }
            cand_depth[i] = depth;
            cand_x[i] = wx;
            cand_y[i] = wy;
            cand_slo[i] = slo;
            cand_shi[i] = shi;

            const bool inside = !unstable &&
                                depth >= blind + 0.01f && depth <= horizon - 0.01f;
            if (!inside) {
                continue;
            }
            // pixels i with |i + 0.5 - w| <= slo / 2 - kEdge are covered whatever the exact rasteriser rule
            // (slo >= 2, so the interval is never empty)
            const float r1 = std::min(slo * 0.5f - kEdge, kMaxSplat);
            const int x0 = std::max(static_cast<int>(std::ceil(wx - 0.5f - r1)), 0);
            const int x1 = std::min(static_cast<int>(std::floor(wx - 0.5f + r1)), W - 1);
            const int y0 = std::max(static_cast<int>(std::ceil(wy - 0.5f - r1)), 0);
            const int y1 = std::min(static_cast<int>(std::floor(wy - 0.5f + r1)), H - 1);
            uint32_t db;
            std::memcpy(&db, &depth, sizeof(db));   // positive floats order like their bit patterns
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    std::atomic<uint32_t>& cell = zm[static_cast<size_t>(y) * W + x];
                    uint32_t cur = cell.load(std::memory_order_relaxed);
                    while (db < cur && !cell.compare_exchange_weak(cur, db, std::memory_order_relaxed)) {}
                }
            }
        }
        timer_pass1.stop();

        // pass 2: keep a point unless it is certainly hidden on every pixel it can cover
        ScopeTimer timer_pass2("Prune pass 2 (test)", cfg_.print_time_consumption);
        keep_flag.resize(static_cast<size_t>(n));
        #pragma omp parallel for schedule(dynamic, 4096) num_threads(prune_threads)
        for (long i = 0; i < n; i++) {
            const float depth = cand_depth[i];
            if (depth < 0.0f) {
                keep_flag[i] = 0;   // culled by the shader (range)
                continue;
            }
            const float wx = cand_x[i], wy = cand_y[i];
            const float r2 = cand_shi[i] * 0.5f + kEdge;   // pixels i with |i + 0.5 - w| <= r2 may be covered
            bool hidden = false;
            if (r2 <= kBigFootprint) {
                const int x0 = std::max(static_cast<int>(std::ceil(wx - 0.5f - r2)), 0);
                const int x1 = std::min(static_cast<int>(std::floor(wx - 0.5f + r2)), W - 1);
                const int y0 = std::max(static_cast<int>(std::ceil(wy - 0.5f - r2)), 0);
                const int y1 = std::min(static_cast<int>(std::floor(wy - 0.5f + r2)), H - 1);
                if (x0 <= x1 && y0 <= y1) {
                    const float limit = depth - (0.01f + 2e-4f * depth);
                    hidden = true;
                    for (int y = y0; y <= y1 && hidden; y++) {
                        for (int x = x0; x <= x1; x++) {
                            const uint32_t bits = zm[static_cast<size_t>(y) * W + x].load(std::memory_order_relaxed);
                            float z;
                            std::memcpy(&z, &bits, sizeof(z));
                            if (!(z < limit)) {
                                hidden = false;
                                break;
                            }
                        }
                    }
                }
            }
            keep_flag[i] = hidden ? 0 : 1;
        }
        timer_pass2.stop();

        // gather the kept indices, in map order
        ScopeTimer timer_gather("Prune gather", cfg_.print_time_consumption);
        const long kBlock = 16384;
        const long n_blocks = (n + kBlock - 1) / kBlock;
        block_count.assign(static_cast<size_t>(n_blocks) + 1, 0);
        #pragma omp parallel for schedule(static) num_threads(prune_threads)
        for (long b = 0; b < n_blocks; b++) {
            long c = 0;
            const long end = std::min(n, (b + 1) * kBlock);
            for (long i = b * kBlock; i < end; i++) {
                c += keep_flag[i];
            }
            block_count[b + 1] = static_cast<unsigned int>(c);
        }
        for (long b = 0; b < n_blocks; b++) {
            block_count[b + 1] += block_count[b];
        }
        visible_idx.resize(block_count[n_blocks]);
        #pragma omp parallel for schedule(static) num_threads(prune_threads)
        for (long b = 0; b < n_blocks; b++) {
            unsigned int w = block_count[b];
            const long end = std::min(n, (b + 1) * kBlock);
            for (long i = b * kBlock; i < end; i++) {
                if (keep_flag[i]) {
                    visible_idx[w++] = static_cast<unsigned int>(i);
                }
            }
        }
        timer_gather.stop();
        if (cfg_.print_time_consumption) {
            std::cout << " -- [MARSIM] drawing " << visible_idx.size() << " of " << n << " map points" << std::endl;
        }
    }

    void MarsimRender::load_pcd_file(std::string file_name, pcl::PointCloud<PointType>& cloud_color_mesh) {
        int status = pcl::io::loadPCDFile<PointType>(file_name, cloud_color_mesh);
        if (status == -1) {
            cout << "can't read file." << endl;
        }
    }

    void MarsimRender::render_dynclouds_on_depthimage(cv::Mat& depth_image) {
        //count running time
        system_clock::time_point t1 = system_clock::now();

        /*#pragma omp parallel default (none) \
                            shared (dyn_clouds, cfg_.effect_range,\
                            cfg_.cover_dis, cfg_.width, cfg_.height,depth_image,\
                            camera2world, camera, cfg_.yaw_fov, cfg_.vertical_fov,\
                            cfg_.downsample_res, cfg_.sensing_blind, cfg_.sensing_horizon, cfg_.polar_resolution)
        {
        #pragma omp for*/
        for (size_t i = 0; i < dyn_clouds.points.size(); i++) {
            // cout << "in dyn cloud loop: " << i << endl;

            Eigen::Vector3f temp_point;
            temp_point(0) = dyn_clouds.points[i].x;
            temp_point(1) = dyn_clouds.points[i].y;
            temp_point(2) = dyn_clouds.points[i].z;

            // fov check
            Eigen::Vector3f temp_point_cam = body2world.transpose() * (temp_point - camera);

            // project to depth image and interline
            decimal_t depth = temp_point_cam.norm();
            if (depth > cfg_.sensing_horizon || depth < cfg_.sensing_blind)
                continue;

            Eigen::Vector3f temp_point_cam_norm = temp_point_cam.normalized();
            int cen_theta_index =
                atan2(temp_point_cam_norm(1), temp_point_cam_norm(0)) / M_PI * 180.0 / cfg_.polar_resolution +
                round(0.5 * cfg_.width);
            int cen_fi_index = atan2(temp_point_cam_norm(2), sqrt(temp_point_cam_norm(0) * temp_point_cam_norm(0) +
                                         temp_point_cam_norm(1) * temp_point_cam_norm(1))) /
                M_PI *
                180.0 / cfg_.polar_resolution + round(0.5 * cfg_.height);
            if (cen_theta_index < 0 || cen_theta_index >= cfg_.width || cen_fi_index < 0 || cen_fi_index >= cfg_.height)
                continue;

            // cout << "temp_point = " << temp_point.transpose() << endl;
            // cout << "temp_point_cam = " << temp_point_cam.transpose() << endl;

            if (depth > cfg_.effect_range) {
                if (depth_image.at<decimal_t>(cen_fi_index, cen_theta_index) > depth)
                    depth_image.at<decimal_t>(cen_fi_index, cen_theta_index) = depth;
            }
            else {
                int half_cover_angle = ceil(
                    (asin(cfg_.cover_dis / depth) / (M_PI * cfg_.polar_resolution / 180.0)));

                // cout << "half_cover_angle = " << half_cover_angle << endl;
                // cout << "cen_theta_index = " << cen_theta_index << endl;
                // cout << "cen_fi_index = " << cen_fi_index << endl;

                int theta_start = cen_theta_index - half_cover_angle;
                int theta_end = cen_theta_index + half_cover_angle;
                int fi_start = cen_fi_index - half_cover_angle;
                int fi_end = cen_fi_index + half_cover_angle;

                for (int theta_index_o = theta_start;
                     theta_index_o <= theta_end; theta_index_o++) {
                    for (int fi_index_o = fi_start;
                         fi_index_o <= fi_end; fi_index_o++) {
                        int fi_index_inver = cfg_.height - 1 - fi_index_o;
                        int theta_index_inver = cfg_.width - 1 - theta_index_o;
                        if ((theta_index_inver > (cfg_.width - 1)) || (theta_index_inver < 0) ||
                            (fi_index_inver > (cfg_.height - 1)) || (fi_index_inver < 0)) {
                            continue;
                        }

                        if (depth_image.at<decimal_t>(fi_index_inver, theta_index_inver) > depth) {
                            depth_image.at<decimal_t>(fi_index_inver, theta_index_inver) = depth;
                            density_matrix(fi_index_inver, theta_index_inver) = dyn_clouds.points[i].intensity;
                        }
                    }
                }
            }
        }
        // }

        system_clock::time_point t2 = system_clock::now();
        auto dur = t2 - t1;
        duration<decimal_t> second(dur);
        // cout << "dynamic interline costs " << second.count() << " seconds" << endl;
        // std::cout << "One frame interline costs " << second.count() << " seconds, " << "first for loop costs "<< second2.count() << endl;
    }


    //from depth image to point cloud
    void MarsimRender::depth_to_pointcloud(cv::Mat& depth_image, pcl::PointCloud<PointType>::Ptr origin_cloud,
                                           vec_E<Vec3f>& depth_ptcloud_vec) {
        origin_cloud->points.clear();
        depth_ptcloud_vec.clear();
        const auto u0 = cfg_.width * 0.5;
        const auto v0 = cfg_.height * 0.5;

        cv::Mat pattern_image = cv::Mat::zeros(cfg_.height, cfg_.width, CV_32F);

        const auto polar_resolution_rad = cfg_.polar_resolution / 180.0 * M_PI;
        for (int v = 0; v < cfg_.height; v++) {
            for (int u = 0; u < cfg_.width; u++) {
                pattern_image.at<float>(v, u) = 30;
                if (pattern_matrix(u, (cfg_.height - 1 - v)) > 0) {
                    float depth = depth_image.at<float>(v, u);
                    // if(v == v0 && u == (int)(u0))
                    // {
                    //     std::cout << "depth = " << depth << std::endl;
                    // }
                    if (depth > cfg_.sensing_blind && depth < (cfg_.sensing_horizon - 0.1)) {
                        Eigen::Vector3f temp_point, temp_point_world;
                        temp_point(0) = depth * cos(polar_resolution_rad * (v - v0)) * sin(
                            polar_resolution_rad * (u - u0));
                        temp_point(1) = -depth * sin(polar_resolution_rad * (v - v0));
                        temp_point(2) = -depth * cos(polar_resolution_rad * (v - v0)) * cos(
                            polar_resolution_rad * (u - u0));

                        temp_point_world = camera2world * (temp_point) + camera;

                        PointType temp_pclpt;
                        temp_pclpt.x = temp_point_world(0);
                        temp_pclpt.y = temp_point_world(1);
                        temp_pclpt.z = temp_point_world(2);
                        temp_pclpt.intensity = density_matrix(v, u);
                        origin_cloud->points.push_back(temp_pclpt);
                        depth_ptcloud_vec.push_back(temp_point_world);

                        pattern_image.at<float>(v, u) = depth;
                    }
                    else if (depth >= (cfg_.sensing_horizon - 0.1)) {
                        Eigen::Vector3f temp_point, temp_point_world;

                        temp_point(0) = depth * cos(polar_resolution_rad * (v - v0)) * sin(
                            polar_resolution_rad * (u - u0));
                        temp_point(1) = -depth * sin(polar_resolution_rad * (v - v0));
                        temp_point(2) = -depth * cos(polar_resolution_rad * (v - v0)) * cos(
                            polar_resolution_rad * (u - u0));

                        temp_point.normalize();
                        temp_point = 2 * cfg_.sensing_horizon * temp_point;

                        //interface with ros
                        temp_point_world = camera2world * (temp_point) + camera;

                        if (cfg_.inf_point_en) {
                            PointType temp_pclpt;
                            temp_pclpt.x = temp_point_world(0);
                            temp_pclpt.y = temp_point_world(1);
                            temp_pclpt.z = temp_point_world(2);
                            temp_pclpt.intensity = density_matrix(v, u);
                            origin_cloud->points.push_back(temp_pclpt);
                            depth_ptcloud_vec.push_back(temp_point_world);
                        }
                    }
                }
            }
        }

        if(cfg_.depth_image_en) {
            double min;
            double max;
            minMaxLoc(pattern_image, &min, &max, nullptr, nullptr);
            // cout << "final_min = " << min << ", final_max = " << max << endl ;
            pattern_image.convertTo(pattern_image, CV_8UC1, 255.0 / (max - min), -min);
            cv::Mat show_pattern;
            cv::applyColorMap(pattern_image, show_pattern, cv::COLORMAP_HOT);
            cv::imshow("pattern", show_pattern);
            cv::waitKey(1);
        }
    }

    cv::Mat MarsimRender::colormap_depth_img(cv::Mat& depth_mat) {
        cv::Mat cm_img0;
        cv::Mat adjMap;
        double min;
        double max;
        for (int i = 0; i < depth_mat.rows; ++i) {
            for (int j = 0; j < depth_mat.cols; ++j) {
                float depth = depth_mat.at<float>(i, j);
                // depth_mat.at<float>(i, j) = Licfg_.sensing_blindizeDepth(depth,cfg_.sensing_blind,cfg_.sensing_horizon);
                // depth_mat.at<float>(i, j) = regainrealdepth(depth,cfg_.sensing_blind,cfg_.sensing_horizon);
                depth_mat.at<float>(i, j) = 2 * (depth - 0.5) * cfg_.sensing_horizon; //
            }
        }
        minMaxLoc(depth_mat, &min, &max, 0, 0);
        depth_mat.convertTo(adjMap, CV_8UC1, 255.0 / (max - min), -min);
        cm_img0 = adjMap; //adjMap
        return cm_img0;
    }

    void MarsimRender::read_depth(int depth_buffer_precision,
                                  vec_E<Vec3f>& depth_ptcloud_vec,
                                  pcl::PointCloud<PointType>::Ptr rendered_cloud) {
        if (depth_buffer_precision == 16) {
            const int& image_width = cfg_.width;
            const int& image_height = cfg_.height;
            const int size = image_width * image_height;
            std::memset(mypixels.data(), 0, size * sizeof(GL_FLOAT));
            std::memset(red_pixels.data(), 0, size * sizeof(GL_FLOAT));
            {
                ScopeTimer timer("Read depth buffer",  cfg_.print_time_consumption);
                glReadPixels(0, 0, cfg_.width, cfg_.height, GL_DEPTH_COMPONENT, GL_FLOAT, mypixels.data());
            }
            {
                ScopeTimer timer("Read RED depth buffer",  cfg_.print_time_consumption);
                glReadPixels(0, 0, image_width, image_height, GL_RED, GL_FLOAT, red_pixels.data());
            }

            cv::Mat red_image_mat(image_height, image_width, CV_32FC1, red_pixels.data());
            cv::flip(red_image_mat, red_image_mat, 0);

            density_matrix = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
            (red_image_mat.ptr<float>(), image_height, image_width);

            cv::Mat image_mat(image_height, image_width, CV_32F, mypixels.data());
            cv::Mat image_aft_flip;
            {
                ScopeTimer timer("Render depth image",  cfg_.print_time_consumption);
                cv::flip(image_mat, image_aft_flip, 0);
                colormap_depth_img(image_aft_flip);
                render_dynclouds_on_depthimage(image_aft_flip);
                depth_to_pointcloud(image_aft_flip, rendered_cloud, depth_ptcloud_vec);
            }


            if(cfg_.depth_image_en) {
                double min;
                double max;
                minMaxLoc(image_aft_flip, &min, &max, 0, 0);
                // cout << "final_min = " << min << ", final_max = " << max << endl ;
                image_aft_flip.convertTo(image_aft_flip, CV_8UC1, 255.0 / (max - min), -min);
                cv::applyColorMap(image_aft_flip, image_aft_flip, cv::COLORMAP_JET);
                cv::imshow("interline Depth", (image_aft_flip)); //
                cv::waitKey(1);
            }
        }
        else if (depth_buffer_precision == 24) {
            GLuint mypixels[cfg_.width * cfg_.height];
            // There is no 24 bit variable, so we'll have to settle for 32 bit
            glReadPixels(0, 0, cfg_.width, cfg_.height, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT_24_8, mypixels);
            // No upconversion.
            cv::Mat image_mat(cfg_.height, cfg_.width, CV_16U, mypixels);

            cv::imshow("Depth", colormap_depth_img(image_mat));
            cv::waitKey(10);
        }
        else if (depth_buffer_precision == 32) {
            GLuint mypixels[cfg_.width * cfg_.height];
            glReadPixels(0, 0, cfg_.width, cfg_.height, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, mypixels);
            cv::Mat image_mat(cfg_.height, cfg_.width, CV_16U, mypixels);
            cv::imshow("Depth", colormap_depth_img(image_mat));
            cv::waitKey(10);
        }
        else if (depth_buffer_precision == 48) {
            glReadPixels(0, 0, cfg_.width, cfg_.height, GL_DEPTH_COMPONENT, GL_FLOAT, mypixels.data());
            cout << mypixels[(int)(cfg_.width * cfg_.height * 0.5 + cfg_.width * 0.5)] << endl;
            cv::Mat image_mat(cfg_.height, cfg_.width, CV_32F, mypixels.data());
            cv::Mat image_aft_flip;
            cv::flip(image_mat, image_aft_flip, 0);
            cv::imshow("Depth", colormap_depth_img(image_aft_flip));
            cv::waitKey(1);
        }
    }


    void MarsimRender::init_pointcloud_data() {
        PointType global_mapmin;
        PointType global_mapmax;
        pcl::getMinMax3D(cloud_color_mesh, global_mapmin, global_mapmax);
        cout << "Now initing the point cloud data: " << endl;
        g_eigen_pt_vec.clear();
        Eigen::Matrix<decimal_t, 3, 1> eigen_pt;
        Eigen::Matrix<decimal_t, 3, 1> rgb_pt;
        g_eigen_pt_vec.resize(cloud_color_mesh.size() * 2);
        for (size_t i = 0; i < cloud_color_mesh.size(); i++) {
            eigen_pt << cloud_color_mesh.points[i].x, cloud_color_mesh.points[i].y, cloud_color_mesh.points[i].z;
            rgb_pt << 0, 0, 1;
            g_eigen_pt_vec[2 * i] = eigen_pt;
            g_eigen_pt_vec[2 * i + 1] = rgb_pt;
            points_index_infov.push_back(i);
        }
        cout << "Number of points = " << g_eigen_pt_vec.size() / 20000.0 << "X 10000" << endl;
    }
}
