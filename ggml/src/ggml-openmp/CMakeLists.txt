ggml_add_backend_library(ggml-openmp
                         ggml-openmp.cpp
                        )

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(GGML_OPENMP_COMPILE_FLAGS -fopenmp --offload-arch=${GGML_OPENMP_OFFLOAD_ARCH})
    set(GGML_OPENMP_LINK_FLAGS    -fopenmp --offload-arch=${GGML_OPENMP_OFFLOAD_ARCH})

    # Locate LLVM runtime library dir from Clang's resource dir (e.g. /usr/lib/llvm-19/lib)
    execute_process(
        COMMAND ${CMAKE_CXX_COMPILER} --print-resource-dir
        OUTPUT_VARIABLE GGML_OPENMP_CLANG_RESOURCE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if (GGML_OPENMP_CLANG_RESOURCE_DIR)
        get_filename_component(GGML_OPENMP_LLVM_LIB_DIR "${GGML_OPENMP_CLANG_RESOURCE_DIR}/../.." ABSOLUTE)
        if (EXISTS "${GGML_OPENMP_LLVM_LIB_DIR}/libomptarget.so")
            list(APPEND GGML_OPENMP_COMPILE_FLAGS --libomptarget-nvptx-bc-path=${GGML_OPENMP_LLVM_LIB_DIR})
            target_link_directories(ggml-openmp PRIVATE ${GGML_OPENMP_LLVM_LIB_DIR})
            set_property(TARGET ggml-openmp APPEND PROPERTY BUILD_RPATH ${GGML_OPENMP_LLVM_LIB_DIR})
        endif()
    endif()

    # CUDA toolkit path for NVPTX ptxas/nvlink
    set(GGML_OPENMP_EFFECTIVE_CUDA_PATH "${GGML_OPENMP_CUDA_PATH}")
    if (NOT GGML_OPENMP_EFFECTIVE_CUDA_PATH AND EXISTS "/usr/local/cuda")
        set(GGML_OPENMP_EFFECTIVE_CUDA_PATH "/usr/local/cuda")
    endif()
    if (GGML_OPENMP_EFFECTIVE_CUDA_PATH)
        list(APPEND GGML_OPENMP_COMPILE_FLAGS --cuda-path=${GGML_OPENMP_EFFECTIVE_CUDA_PATH})
        list(APPEND GGML_OPENMP_LINK_FLAGS    --cuda-path=${GGML_OPENMP_EFFECTIVE_CUDA_PATH})
    endif()

    message(STATUS "OpenMP backend: Clang offload arch=${GGML_OPENMP_OFFLOAD_ARCH}")
    target_compile_options(ggml-openmp PRIVATE ${GGML_OPENMP_COMPILE_FLAGS})
    target_link_options   (ggml-openmp PRIVATE ${GGML_OPENMP_LINK_FLAGS})
else()
    find_package(OpenMP REQUIRED)
    message(STATUS "OpenMP backend: non-Clang compiler (${CMAKE_CXX_COMPILER_ID}), using host OpenMP flags")
    target_link_libraries(ggml-openmp PRIVATE OpenMP::OpenMP_CXX)
endif()
