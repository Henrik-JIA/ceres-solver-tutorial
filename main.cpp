#include <iostream>
#include <vector>
#include <ceres/ceres.h>
#include <glog/logging.h>

// 弹道模型残差函数
// 待优化参数: [x0, y0, vx0, vy0, g, k]
struct BallisticResidual {
    BallisticResidual(double t, double x_obs, double y_obs) 
        : t_(t), x_obs_(x_obs), y_obs_(y_obs) {}
    
    template <typename T>
    bool operator()(const T* const params, T* residual) const {
        // params[0] = x0, params[1] = y0
        // params[2] = vx0, params[3] = vy0
        // params[4] = g, params[5] = k
        const T& x0 = params[0];
        const T& y0 = params[1];
        const T& vx0 = params[2];
        const T& vy0 = params[3];
        const T& g = params[4];
        const T& k = params[5];
        
        T dt = T(t_);
        T exp_term = T(1.0) - exp(-k * dt);
        
        // x(t) = x0 + (vx0/k) * (1 - e^(-k*dt))
        T x_pred = x0 + (vx0 / k) * exp_term;
        
        // y(t) = y0 + ((vy0 + g/k) / k) * (1 - e^(-k*dt)) - (g/k) * dt
        T y_pred = y0 + ((vy0 + g / k) / k) * exp_term - (g / k) * dt;
        
        residual[0] = x_obs_ - x_pred;
        residual[1] = y_obs_ - y_pred;
        
        return true;
    }
    
    double t_;       // 时间
    double x_obs_;   // 观测的x坐标
    double y_obs_;   // 观测的y坐标
};

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    
    // TODO: 从视频中提取弹丸轨迹数据点
    // 格式: (帧号, x坐标, y坐标)
    // FPS = 60, 所以 t = frame / 60.0
    std::vector<double> t_data, x_data, y_data;
    
    // 示例数据 - 实际使用时需要从视频中提取
    // 假设我们有一些观测点 (frame, x, y)
    std::vector<std::tuple<int, double, double>> observations = {
        // {frame, x, y} - 请替换为实际从视频中提取的数据
        {0, 100.0, 500.0},
        {5, 150.0, 480.0},
        {10, 195.0, 450.0},
        // ... 添加更多数据点
    };
    
    const double FPS = 60.0;
    for (const auto& obs : observations) {
        int frame = std::get<0>(obs);
        t_data.push_back(frame / FPS);
        x_data.push_back(std::get<1>(obs));
        y_data.push_back(std::get<2>(obs));
    }
    
    // 待优化参数: [x0, y0, vx0, vy0, g, k]
    // 设置初始值
    double params[6] = {
        x_data[0],   // x0: 初始x位置
        y_data[0],   // y0: 初始y位置  
        500.0,       // vx0: 初始x方向速度 (px/s)
        -200.0,      // vy0: 初始y方向速度 (px/s)，向上为负
        500.0,       // g: 重力加速度 (px/s^2)
        0.1          // k: 阻力系数 (1/s)
    };
    
    ceres::Problem problem;
    
    // 添加残差块
    for (size_t i = 0; i < t_data.size(); ++i) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<BallisticResidual, 2, 6>(
                new BallisticResidual(t_data[i], x_data[i], y_data[i])),
            nullptr,  // 可以添加 HuberLoss 处理噪声
            params
        );
    }
    
    // 设置参数边界
    // g 范围: 100-1000 px/s^2
    problem.SetParameterLowerBound(params, 4, 100.0);
    problem.SetParameterUpperBound(params, 4, 1000.0);
    // k 范围: 0.01-1 (1/s)
    problem.SetParameterLowerBound(params, 5, 0.01);
    problem.SetParameterUpperBound(params, 5, 1.0);
    
    // 求解器配置
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.minimizer_progress_to_stdout = true;
    options.max_num_iterations = 1000;
    
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    
    std::cout << summary.BriefReport() << "\n\n";
    std::cout << "=== 拟合结果 ===" << std::endl;
    std::cout << "初始位置: x0 = " << params[0] << " px, y0 = " << params[1] << " px" << std::endl;
    std::cout << "初始速度: vx0 = " << params[2] << " px/s, vy0 = " << params[3] << " px/s" << std::endl;
    std::cout << "重力加速度 g = " << params[4] << " px/s^2" << std::endl;
    std::cout << "阻力系数 k = " << params[5] << " 1/s" << std::endl;
    
    // 设定的真实物理参数
    double g_true = 1000.0;   // 例如 1000 px/s^2
    double k_true = 0.77;     // 例如 0.77 1/s

    // 计算相对误差
    double g_error = std::abs(params[4] - g_true) / g_true * 100.0;
    double k_error = std::abs(params[5] - k_true) / k_true * 100.0;

    std::cout << "g 相对误差: " << g_error << "%" << std::endl;
    std::cout << "k 相对误差: " << k_error << "%" << std::endl;

    if (g_error <= 3.0 && k_error <= 3.0) {
        std::cout << "✓ 误差在 3% 以内！" << std::endl;
    } else {
        std::cout << "✗ 误差超过 3%" << std::endl;
    }

    return 0;
}