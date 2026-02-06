cmake_minimum_required(VERSION 3.10)

project(FastestDet_OpenVINO)

# 设置 C++ 标准 (C++14 for better compatibility)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译选项（禁用警告）
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")

# 设置 OpenVINO 路径
set(OpenVINO_ROOT "/mnt/c/workspace/3rdparty/linux/l_openvino_toolkit_ubuntu20_2024.5.0.17288.7975fa5da0c_x86_64")
set(OpenVINO_INC "${OpenVINO_ROOT}/runtime/include")
set(OpenVINO_LIB "${OpenVINO_ROOT}/runtime/lib/intel64")

# TBB 库路径
set(TBB_LIB "${OpenVINO_ROOT}/runtime/3rdparty/tbb/lib")

# 查找系统 OpenCV
find_package(OpenCV REQUIRED)

# 包含目录
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${OpenVINO_INC}
    .
)

# 源文件
set(SOURCES
    main.cpp
    FastestDet.cpp
)

# 可执行文件
add_executable(${PROJECT_NAME} ${SOURCES})

# 链接库目录
target_link_directories(${PROJECT_NAME} PRIVATE ${OpenVINO_LIB} ${TBB_LIB})

# 链接库
target_link_libraries(${PROJECT_NAME}
    ${OpenCV_LIBS}
    ${OpenVINO_LIB}/libopenvino.so
    ${TBB_LIB}/libtbb.so.12
)

# 设置 RPATH，让程序能找到运行时库
set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "${OpenVINO_LIB};${TBB_LIB}"
    BUILD_RPATH "${OpenVINO_LIB};${TBB_LIB}"
)

# 如果是 Windows 平台，设置运行时库
if(WIN32)
    set_property(TARGET ${PROJECT_NAME} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# 输出信息
message(STATUS "OpenVINO include: ${OpenVINO_INC}")
message(STATUS "OpenVINO lib: ${OpenVINO_LIB}")
message(STATUS "TBB lib: ${TBB_LIB}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")
