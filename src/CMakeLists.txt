add_library(h_nessi SHARED
  herm_matrix_hodlr.cpp
  herm_matrix_hodlr_distance.cpp
  herm_matrix_hodlr_getit.cpp
  herm_matrix_hodlr_getreal.cpp
  herm_matrix_hodlr_ptrmap.cpp
  herm_matrix_hodlr_set.cpp
  herm_matrix_hodlr_update.cpp
  herm_matrix_hodlr_write.cpp
  herm_matrix_hodlr_resize.cpp
  utils.cpp
  checks.cpp
  function.cpp
  block.cpp
  bubble.cpp
  blocks_keldysh.cpp
  dyson.cpp
  dyson_free.cpp
  dyson_it_integrals.cpp
  dyson_mat.cpp
  dyson_start.cpp
  dyson_timestep.cpp
  integration.cpp
  dlr.cpp
  mpi_comm.cpp
  mpi_comm_utils.cpp
  mpi_comm_vecload.cpp
)

# Tell the h_nessi target where to find its headers, both during build and after installation
target_include_directories(h_nessi PUBLIC 
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Explicitly add the FFTW headers so the compiler can resolve #include <fftw3.h>
target_include_directories(h_nessi PUBLIC ${FFTW3_INCLUDE_DIR})

# Link your dependencies using the newly found absolute paths and the OpenMP target
# Note: If you still have other libraries populated in ${COMMON_LIBS}, leave it in this list.
target_link_libraries(h_nessi PUBLIC 
    ${HDF5_LIBRARIES} 
    HighFive 
    dlr_c 
    ${FFTW3_LIB} 
    ${FFTW3_OMP_LIB} 
    Eigen3::Eigen
    OpenMP::OpenMP_CXX
    ${COMMON_LIBS}      # MPI::MPI_CXX and the serial BLAS/LAPACK (top-level CMakeLists.txt, build reproducibility)
)

if(INCLUDE_NESSI)
  # BUGS B8: the option must define the INCLUDE_NESSI macro (PUBLIC, so that herm_matrix_hodlr.hpp declares the
  # NESSi overloads for every consumer).  CNTR_USE_* must match the libcntr build (NESSI_CNTR_USE_* options,
  # top-level CMakeLists.txt; default ON = libcntr built with -Domp=ON -Dhdf5=ON -Dmpi=ON).
  target_compile_definitions(h_nessi PUBLIC INCLUDE_NESSI)
  foreach(_hn_feat HDF5 OMP MPI)
    if(NESSI_CNTR_USE_${_hn_feat})
      target_compile_definitions(h_nessi PUBLIC CNTR_USE_${_hn_feat})
    endif()
  endforeach()
  target_include_directories(h_nessi PUBLIC ${NESSI_CNTR_INCLUDE_DIR})
  target_link_libraries(h_nessi PUBLIC ${NESSI_CNTR_LIBRARY} ${NESSI_CNTR_HDF5_LIBRARY})
endif()

# Grab the headers from the new directory structure (pointing to the project root -> include -> h_nessi)
file(GLOB h_nessi_HEADERS 
    "${CMAKE_SOURCE_DIR}/include/h_nessi/*.hpp"
    "${CMAKE_SOURCE_DIR}/include/h_nessi/*.h"
)

# Install the compiled h_nessi library
install(TARGETS h_nessi
    EXPORT h_nessiTargets
    LIBRARY DESTINATION lib     # For .so / .dylib shared libraries
    ARCHIVE DESTINATION lib     # For .a static libraries
    RUNTIME DESTINATION bin     # For .dll / executables
    INCLUDES DESTINATION include
)
