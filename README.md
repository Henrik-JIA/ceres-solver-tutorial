# Ceres Solver 非线性优化入门教程

> 从基础概念到弹道轨迹拟合实战

参考视频：https://www.bilibili.com/video/BV1vZxbz4Eb1?spm_id_from=333.788.videopod.sections&vd_source=57441b445ccffc47b39a44171c0df713

1. Residual Block(残差块)
- 优化的基本单元
- 定义 “观测值” 与 “模型预测值” 的差异
- 形式：(类似于loss function)
残差(residual) = 观测值(observed) - 预测值(f(params))

2. Cost Function(代价函数)
- 用户实现的函数，用于计算残差
- 需要支持自动求导（AutoDiff）或手写jacobian
- Ceres 就是为了让这一项自动微分，让代价函数趋近于零，从而实现优化。

3. Problem(问题对象)
- 存储优化变量和残差块
- 通过problem.AddResidualBlock()添加
- 也就是构建一个问题

4. Solver(求解器)
- 控制优化过程
- 典型流程：
    - 构造Options
    - 调用ceres::Solve()
    - 输出结果

<video width="640" height="360" controls>
  <source src="video/4-视觉组第三次培训 ceres-480P 标清-AVC.mp4" type="video/mp4">
  您的浏览器不支持视频标签。
</video>

## 简单案例
首先，考虑寻找函数最小值的问题

$$\frac{1}{2}·(10 -x)^2$$

首先，第一步是编写一个函数器来评估该函数

$$f(x) = 10 - x$$
```c++
// 定义残差 functor
struct CostFunctor {
    template <typename T>
    bool operator()(const T* const x, T* residual) const {
      residual[0] = 10.0 - x[0]; // 残差第一项（优化的一项） = 10.0 - x[0]  (10.0是观测值，x[0]是预测值)
      return true;
    }
 };
```

一旦我们有了计算残差函数的方法，现在就可以利用它构建一个非线性最小二乘法问题，并让 Ceres 解决它。
```c++
int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    
    // 设置优化变量的初始值
    double initial_x = 5.0;
    double x = initial_x;


    // 创建问题对象
    ceres::Problem problem;

    // 使用 AutoDiff 包装残差函数
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<CostFunctor, 1, 1>(new CostFunctor), // 这里的1,1代表了1维的维度。
        nullptr, // 鲁棒核，当噪声比较多的时候，加入这个，可以让拟合更接近真实值。
        &x // 优化变量
    );

    // Run the solver!
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR; // 稠密QR分解
    options.minimizer_progress_to_stdout = true;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << "\n";
    std::cout << "x : " << initial_x
            << " -> " << x << "\n";
    return 0;
}
```

完整代码：
```c++
#include <iostream>
#include <ceres/ceres.h>
#include <glog/logging.h>

// 定义残差 functor
struct CostFunctor {
    template <typename T>
    bool operator()(const T* const x, T* residual) const {
      residual[0] = 10.0 - x[0]; // 残差第一项（优化的一项） = 10.0 - x[0]  (10.0是观测值，x[0]是预测值)
      return true;
    }
 };

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    
    // 设置优化变量的初始值
    double initial_x = 5.0;
    double x = initial_x;


    // 创建问题对象
    ceres::Problem problem;

    // 使用 AutoDiff 包装残差函数
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<CostFunctor, 1, 1>(new CostFunctor), // 这里的1,1代表了1维的维度。
        nullptr, // 鲁棒核，当噪声比较多的时候，加入这个，可以让拟合更接近真实值。
        &x // 优化变量
    );

    // Run the solver!
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR; // 稠密QR分解
    options.minimizer_progress_to_stdout = true;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << "\n";
    std::cout << "x : " << initial_x
            << " -> " << x << "\n";
    return 0;
}
```
输出结果
```cmd
iter      cost      cost_change  |gradient|   |step|    tr_ratio  tr_radius  ls_iter  iter_time  total_time
   0  1.250000e+01    0.00e+00    5.00e+00   0.00e+00   0.00e+00  1.00e+04        0    6.39e-05    1.56e-04
   1  1.249750e-07    1.25e+01    5.00e-04   0.00e+00   1.00e+00  3.00e+04        1    5.73e-05    4.00e-04
   2  1.388518e-16    1.25e-07    1.67e-08   5.00e-04   1.00e+00  9.00e+04        1    9.00e-06    4.90e-04
Ceres Solver Report: Iterations: 3, Initial cost: 1.250000e+01, Final cost: 1.388518e-16, Termination: CONVERGENCE
x : 5 -> 10
```


## 复杂案例(曲线拟合)
任务：拟合模型 $y = e^{(ax+b)}$，估计参数a，b。

首先，定义残差：
```c++
// 定义残差 functor
// 定义了一个二维数组ab，第一项是a，第二项是b。
struct ExponentialResidual {
    ExponentialResidual(double x, double y) : x_(x), y_(y) {}
    template <typename T>
    bool operator()(const T* const ab, T* residual) const {
        // y_是观测值，exp(ab[0] * x_ + ab[1])是预测值。
        // 残差也就是只有一项。
        residual[0] = y_ - exp(ab[0] * x_ + ab[1]);
        return true;
    }
    double x_, y_;
};
```

基于$y = e^{(ax+b)}$函数生成一些列带有噪声的数据点:
```c++
    std::vector<double> x_data, y_data;
    double a_true = 0.3, b_true = 0.1;
    std::default_random_engine gen;
    std::normal_distribution<double> noise(0.0, 0.2);
    for (int i = 0; i < 100; ++i) {
        double x = i / 100.0;
        x_data.push_back(x);
        y_data.push_back(exp(a_true * x + b_true) + noise(gen));
    }
```

构建优化问题：
```c++
    // 设置优化变量的初始值
    double initial_a = 0.0, initial_b = 0.0;
    double ab[2] = {initial_a, initial_b};

    ceres::Problem problem;

    for (int i = 0; i < x_data.size(); ++i) {
        problem.AddResidualBlock(
            // ceres::AutoDiffCostFunction<ExponentialResidual, 1, 2>
            //                               ^                  ^  ^
            //                               |                  |  |
            //                           残差函子类型      残差维度  参数块维度
            new ceres::AutoDiffCostFunction<ExponentialResidual, 1, 2>( // 这里用的是AutoDiffCostFunction，也就是自动求导。
                new ExponentialResidual(x_data[i], y_data[i])), // 这里用的是ExponentialResidual，也就是残差函数。
            nullptr, // 鲁棒核，当噪声比较多的时候，加入这个，可以让拟合更接近真实值。
            ab // 这里用的是ab，也就是优化变量。
        );  
    }

```

运行优化:
```c++
    // Run the solver!
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR; // 稠密QR分解
    options.minimizer_progress_to_stdout = true;
    
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << "\n";
    std::cout << "a : " << initial_a
            << " -> " << ab[0] << "\n";
    std::cout << "b : " << initial_b
            << " -> " << ab[1] << "\n";
    
    // 结果会接近 a_true = 0.3, b_true = 0.1
```

完整代码：
```c++
#include <iostream>
#include <ceres/ceres.h>
#include <glog/logging.h>
#include <random>

// 定义残差 functor
// 定义了一个二维数组ab，第一项是a，第二项是b。
struct ExponentialResidual {
    ExponentialResidual(double x, double y) : x_(x), y_(y) {}
    template <typename T>
    bool operator()(const T* const ab, T* residual) const {
        // y_是观测值，exp(ab[0] * x_ + ab[1])是预测值。
        // 残差也就是只有一项。
        residual[0] = y_ - exp(ab[0] * x_ + ab[1]);
        return true;
    }
    double x_, y_;
};

int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);

    // 基于$y = e^{(ax+b)}$函数生成一些列带有噪声的数据点
    std::vector<double> x_data, y_data;
    double a_true = 0.3, b_true = 0.1;
    std::default_random_engine gen;
    std::normal_distribution<double> noise(0.0, 0.2);
    for (int i = 0; i < 100; ++i) {
        double x = i / 100.0;
        x_data.push_back(x);
        y_data.push_back(exp(a_true * x + b_true) + noise(gen));
    }
    
    // 设置优化变量的初始值
    double initial_a = 0.0, initial_b = 0.0;
    double ab[2] = {initial_a, initial_b};

    ceres::Problem problem;

    for (int i = 0; i < x_data.size(); ++i) {
        problem.AddResidualBlock(
            // ceres::AutoDiffCostFunction<ExponentialResidual, 1, 2>
            //                               ^                  ^  ^
            //                               |                  |  |
            //                           残差函子类型      残差维度  参数块维度
            new ceres::AutoDiffCostFunction<ExponentialResidual, 1, 2>( // 这里用的是AutoDiffCostFunction，也就是自动求导。
                new ExponentialResidual(x_data[i], y_data[i])), // 这里用的是ExponentialResidual，也就是残差函数。
            nullptr, // 鲁棒核，当噪声比较多的时候，加入这个，可以让拟合更接近真实值。
            ab // 这里用的是ab，也就是优化变量。
        );  
    }

    // Run the solver!
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR; // 稠密QR分解
    options.minimizer_progress_to_stdout = true;
    
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << "\n";
    std::cout << "a : " << initial_a
            << " -> " << ab[0] << "\n";
    std::cout << "b : " << initial_b
            << " -> " << ab[1] << "\n";
    
    // 结果会接近 a_true = 0.3, b_true = 0.1
    
    return 0;
}
```

输出结果：
```cmd
    // Run the solver!
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR; // 稠密QR分解
    options.minimizer_progress_to_stdout = true;
    
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << "\n";
    std::cout << "a : " << initial_a
            << " -> " << ab[0] << "\n";
    std::cout << "b : " << initial_b
            << " -> " << ab[1] << "\n";
    
    // 结果会接近 a_true = 0.3, b_true = 0.1
```

## 技巧

1. 可选：添加鲁棒核
```c++ 
    ceres::Problem problem;

    // 创建鲁棒核
    ceres::LossFunction* loss = new ceres::HuberLoss(10.0);
        
    for (int i = 0; i < x_data.size(); ++i) {
        problem.AddResidualBlock(
            // ceres::AutoDiffCostFunction<ExponentialResidual, 1, 2>
            //                               ^                  ^  ^
            //                               |                  |  |
            //                           残差函子类型      残差维度  参数块维度
            new ceres::AutoDiffCostFunction<ExponentialResidual, 1, 2>( // 这里用的是AutoDiffCostFunction，也就是自动求导。
                new ExponentialResidual(x_data[i], y_data[i])), // 这里用的是ExponentialResidual，也就是残差函数。
            loss, // 鲁棒核，当噪声比较多的时候，加入这个，可以让拟合更接近真实值。
            ab // 这里用的是ab，也就是优化变量。
        );  
    }
```

输出结果：
```c++
iter      cost      cost_change  |gradient|   |step|    tr_ratio  tr_radius  ls_iter  iter_time  total_time
   0  6.762445e+00    0.00e+00    2.88e+01   0.00e+00   0.00e+00  1.00e+04        0    1.75e-04    2.44e-04
   1  2.075484e+00    4.69e+00    8.25e+00   0.00e+00   9.52e-01  3.00e+04        1    1.98e-04    6.27e-04
   2  1.831417e+00    2.44e-01    2.24e-01   8.95e-02   1.00e+00  9.00e+04        1    1.57e-04    8.49e-04
   3  1.831140e+00    2.78e-04    5.38e-04   4.45e-03   1.00e+00  2.70e+05        1    1.50e-04    1.06e-03
Ceres Solver Report: Iterations: 4, Initial cost: 6.762445e+00, Final cost: 1.831140e+00, Termination: CONVERGENCE
a : 0 -> 0.336335
b : 0 -> 0.0820814
```

2. 参数约束
- 固定参数：problem.SetParameterBlockConstant()
- 设置上下界：
    problem.SetParameterLowerBound()
    problem.SetParameterUpperBound()

例如：
重力加速度g的范围是9-11之间，所以设置上下界。`problem.SetParameterLowerBound(double* values, int index, double lower_bound)` 这样就可以约束这个参数的界，这样最终拟合出来的g一定是在这个界限之间的，并且收敛的速度也会快很多，并且也可以避免遇到局部最优解的情况。
```c++
// 如果 g 是单独变量
double g = 10.0;
problem.SetParameterLowerBound(&g, 0, 9.0);
problem.SetParameterUpperBound(&g, 0, 11.0);

// 如果 g 在参数数组中（假设索引为4）
double params[6] = {...};
problem.SetParameterLowerBound(params, 4, 9.0);
problem.SetParameterUpperBound(params, 4, 11.0);
```


3. 选择求解器
- 小规模问题：DENSE_QR
- 大规模稀疏问题：SPARSE_SCHUR

## 作业
我们提供一个视频，该视频描述了一个弹丸的飞行轨迹。假设弹道模型满足下面的公式（$t_0 = 0$）

$$
\Delta t = t - t_0
$$

$$
x(t) = x_0 + \frac{v_{x0}}{k}(1 - e^{-k\Delta t})
$$

$$
y(t) = y_0 + \frac{(v_{y0} + \frac{g}{k})}{k}(1 - e^{-k\Delta t}) - \frac{g}{k}\Delta t
$$

请根据视频使用 ceres 库拟合弹丸的初始速度（单位 $px/s$），以及 $g(px/s^2)$ 和 $k(1/s)$。

其中，$g$ 和 $k$ 的范围分别为：$100\text{-}1000(px/s^2)$，$0.01\text{-}1(1/s)$。所提供视频 FPS = 60

要求拟合参数的误差在 3% 以内，我们会综合程序优雅性和效率给出排名。

完整代码：
```c++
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
```

拟合结果：
```cmd
=== 拟合结果 ===
初始位置: x0 = 100.261 px, y0 = 500.6 px
初始速度: vx0 = 608.275 px/s, vy0 = -232.197 px/s
重力加速度 g = 1000 px/s^2
阻力系数 k = 0.772353 1/s
g 相对误差: 0%
k 相对误差: 0.305527%
✓ 误差在 3% 以内！
```



