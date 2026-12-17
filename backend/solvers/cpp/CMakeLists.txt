cmake_minimum_required(VERSION 3.13.4)

if(NOT DEFINED DEAL_II_PACKAGE_VERSION)   # standalone build of this folder
  find_package(deal.II 9.5.0 REQUIRED HINTS ${deal.II_DIR} ${DEAL_II_DIR} $ENV{DEAL_II_DIR})
  deal_ii_initialize_cached_variables()
  project(pdelab_solvers CXX)
endif()

# One executable per PDE family. Each reads parameters.prm (docs/prm-contract.md)
# and writes output/*.vtu + diagnostics.json in its working directory.
set(PDELAB_SOLVERS "")
foreach(_family laplace heat navier_stokes)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_family}/${_family}_solver.cc)
    list(APPEND PDELAB_SOLVERS ${_family})
  endif()
endforeach()

foreach(_family ${PDELAB_SOLVERS})
  add_executable(${_family}_solver ${_family}/${_family}_solver.cc)
  target_include_directories(${_family}_solver PRIVATE common)
  set_target_properties(${_family}_solver PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  deal_ii_setup_target(${_family}_solver)
endforeach()
message(STATUS "PDE LAB solvers: ${PDELAB_SOLVERS}")
