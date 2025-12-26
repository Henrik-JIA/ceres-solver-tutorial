cmake_minimum_required(VERSION 3.16)
project(CeresExample)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 Ceres 库
find_package(Ceres REQUIRED)

# 添加可执行文件
add_executable(${PROJECT_NAME} main.cpp)

# 链接 Ceres 库
target_link_libraries(${PROJECT_NAME} Ceres::ceres)

