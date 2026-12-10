cmake_minimum_required(VERSION 3.16)
project(phase8_2a_mod_norm)
set(SOC_VERSION "Ascend910B4" CACHE STRING "")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-8.5.0" CACHE PATH "")
set(RUN_MODE "npu" CACHE STRING "")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(h3_mod_norm STATIC h3_mod_norm_kernel.cpp)

execute_process(COMMAND /data/envs/py312h3/bin/python -c "import torch, torch_npu, sysconfig; print(torch.__path__[0], torch_npu.__path__[0], sysconfig.get_path(chr(105)+chr(110)+chr(99)+chr(108)+chr(117)+chr(100)+chr(101)), sep=chr(59))" OUTPUT_VARIABLE PY_LIST OUTPUT_STRIP_TRAILING_WHITESPACE)
list(GET PY_LIST 0 TORCH_DIR)
list(GET PY_LIST 1 TORCH_NPU_DIR)
list(GET PY_LIST 2 PY_INC)

add_library(phase8_2a_mod_norm SHARED host_bind.cpp)
set_target_properties(phase8_2a_mod_norm PROPERTIES PREFIX "" SUFFIX ".so")
target_compile_features(phase8_2a_mod_norm PRIVATE cxx_std_17)
target_compile_definitions(phase8_2a_mod_norm PRIVATE TORCH_EXTENSION_NAME=phase8_2a_mod_norm _GLIBCXX_USE_CXX11_ABI=1)
target_include_directories(phase8_2a_mod_norm PRIVATE
    ${PY_INC}
    ${TORCH_DIR}/include
    ${TORCH_DIR}/include/torch/csrc/api/include
    ${TORCH_NPU_DIR}/include
    ${CMAKE_BINARY_DIR}/auto_gen/h3_mod_norm
)
target_link_directories(phase8_2a_mod_norm PRIVATE ${TORCH_DIR}/lib ${TORCH_NPU_DIR}/lib)
target_link_libraries(phase8_2a_mod_norm PRIVATE h3_mod_norm torch torch_cpu torch_python c10 torch_npu)
