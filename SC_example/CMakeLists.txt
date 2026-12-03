set(programs SC.x SC_extend.x)
set(EXE_SC.x_SOURCES SC.cpp SC_gf2.cpp)
# SC_extend.x: the same model, continued on a longer time grid from its own checkpoint (doc 12 §6.5)
set(EXE_SC_extend.x_SOURCES SC_extend.cpp SC_gf2.cpp)

foreach(exe ${programs})
    # Declare the executable
    add_executable(${exe} ${EXE_${exe}_SOURCES})
    
    target_include_directories(h_nessi PUBLIC ${FFTW3_INCLUDE_DIR})

    # Link the target. This automatically pulls in the include/h_nessi paths!
    target_link_libraries(${exe} h_nessi ${COMMON_LIBS})

endforeach()

