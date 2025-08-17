cmake_minimum_required(VERSION 3.11)
project(CanonBallTest)

include(FetchContent)
set(CMAKE_CXX_STANDARD 17)

# Fetch Eigen3
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG 3.4.0
)
FetchContent_MakeAvailable(eigen)

set(SOURCE_FILES CanonBall.cpp)
add_executable(CanonBallTest ${SOURCE_FILES})

target_link_libraries(CanonBallTest Eigen3::Eigen)
