# qix-engine: the C++ serving stack (tokenizer, chat template, ServeLoop, HttpServer) in one
# process, with no pybind and no Python. The forward comes from an Executor (executor.h).
# The root CMakeLists.txt adds this folder when -DTND_ENABLE_METAL=ON (macOS only).
#
# http_server.cpp is compiled here a third time. The other two copies are the pybind-only
# tnd_server and the test-only tnd_server_http_testing (built with TND_TESTING). This copy
# has no TND_TESTING and no pybind, so the program links no Python.

set(_tnd_root ${PROJECT_SOURCE_DIR})

add_library(tnd_native_server STATIC
    ${_tnd_root}/csrc/server/http_server.cpp
    native_server.cpp)
target_include_directories(tnd_native_server PUBLIC ${_tnd_root})
target_link_libraries(tnd_native_server
    PUBLIC tnd_paged_core tnd_server_core tnd_server_engine tnd_httplib
           nlohmann_json::nlohmann_json pthread)
target_compile_options(tnd_native_server PRIVATE -Wall -Wextra)
tnd_pin_cxx11_abi(tnd_native_server)

# The model spec and the host side of a step (model_spec.h, host_step.h: no GPU type), the Metal
# executor (model_executor.h) with one file per layer kind (metal_layers.h), and make_executor().
add_library(tnd_metal_executor STATIC
    model_spec.cpp host_step.cpp
    model_executor.cpp metal_weights.cpp attention_mixer.cpp gated_delta_mixer.cpp gated_mlp_ffn.cpp expert_ffn.cpp
    make_executor.cpp)
target_link_libraries(tnd_metal_executor PUBLIC tnd_native_server tnd_metal)
target_compile_options(tnd_metal_executor PRIVATE -Wall -Wextra)
tnd_pin_cxx11_abi(tnd_metal_executor)

add_executable(qix-engine qix_engine_main.cpp)
target_link_libraries(qix-engine PRIVATE tnd_metal_executor)
target_compile_options(qix-engine PRIVATE -Wall -Wextra)
tnd_pin_cxx11_abi(qix-engine)
# `cmake --install <build> --component qix_engine --prefix <dir>` writes bin/qix-engine and
# lib/libtnd_paged_core.dylib. The program finds the library next to itself, so <dir> can move.
set_target_properties(qix-engine PROPERTIES INSTALL_RPATH "@executable_path/../lib")
install(TARGETS qix-engine RUNTIME DESTINATION bin COMPONENT qix_engine)
install(TARGETS tnd_paged_core LIBRARY DESTINATION lib COMPONENT qix_engine)

# Our side of benchmarks/mac/headline.py. The public source tree has no benchmarks/mac.
if(EXISTS ${_tnd_root}/benchmarks/mac/qix_bench.cpp)
    add_executable(qix_bench EXCLUDE_FROM_ALL ${_tnd_root}/benchmarks/mac/qix_bench.cpp)
    target_link_libraries(qix_bench PRIVATE tnd_metal_executor)
    tnd_pin_cxx11_abi(qix_bench)
endif()

if(TND_BUILD_TESTS)
    file(GLOB _tnd_engine_tests CONFIGURE_DEPENDS ${_tnd_root}/tests/engine/test_*.cpp)
    add_executable(tnd_engine_tests ${_tnd_engine_tests})
    target_link_libraries(tnd_engine_tests PRIVATE tnd_metal_executor GTest::gtest_main)
    target_compile_definitions(tnd_engine_tests PRIVATE
        TND_TEST_TOKENIZER_DIR="${_tnd_root}/tests/fixtures/tokenizer")
    tnd_pin_cxx11_abi(tnd_engine_tests)
    include(GoogleTest)
    gtest_discover_tests(tnd_engine_tests DISCOVERY_MODE PRE_TEST)
endif()
