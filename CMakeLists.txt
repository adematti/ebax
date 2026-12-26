cmake_minimum_required(VERSION 3.19)
project(ebax LANGUAGES CXX)

option(EBAX_BUILD_CUDA "Build the CUDA backend" ON)

# Layout: include/ebax holds the equations and the integrator, compiled for both backends; cpu/ and cuda/ only hold the loops over threads.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "from jax import ffi; print(ffi.include_dir())"
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE XLA_INCLUDE_DIR COMMAND_ERROR_IS_FATAL ANY)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

# The perturbations are compiled for each content of the universe, a struct of include/ebax/columns.h, and two precisions, in separate files to compile faster.
# Each backend is a Python module, ebaxlib.cpu or ebaxlib.cuda. A call of a host function on the GPU is an error: the compiler would only warn, and drop the code
# that follows.
function(add_backend backend extension)
    foreach(content Minimal Extended)
        foreach(precision standard double)
            string(TOLOWER ${content}_${precision} suffix)
            set(objects ebax_${backend}_perturbations_${suffix})
            add_library(${objects} OBJECT ${backend}/src/perturbations.${extension} ${backend}/src/perturbations_adjoint.${extension})
            target_compile_definitions(${objects} PRIVATE EBAX_CONTENT=${content} EBAX_SUFFIX=${suffix} EBAX_DOUBLE=$<STREQUAL:${precision},double>)
            list(APPEND targets ${objects})
        endforeach()
    endforeach()
    pybind11_add_module(ebax_${backend} ${backend}/src/bind.cpp ${backend}/src/recombination.${extension})
    target_link_libraries(ebax_${backend} PRIVATE ${targets})
    foreach(target ${targets} ebax_${backend})
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/include ${XLA_INCLUDE_DIR})
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=x86-64-v3 -ffast-math -fno-finite-math-only>
                                                 $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math --diag-error=20011,20013,20014,20015>)
        if(${backend} STREQUAL cpu)
            target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
    endforeach()
    set_target_properties(ebax_${backend} PROPERTIES OUTPUT_NAME ${backend} LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/ebaxlib)
    install(TARGETS ebax_${backend} LIBRARY DESTINATION ebaxlib)
endfunction()

add_backend(cpu cpp)
if(EBAX_BUILD_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    add_backend(cuda cu)
endif()
