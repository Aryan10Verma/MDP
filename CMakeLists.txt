# Builds the deal.II solver executables into ./build, where the app finds them.
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake_minimum_required(VERSION 3.13.4)
find_package(deal.II 9.5.0 REQUIRED HINTS ${deal.II_DIR} ${DEAL_II_DIR} $ENV{DEAL_II_DIR})
deal_ii_initialize_cached_variables()
project(pdelab CXX)
add_subdirectory(backend/solvers/cpp)
