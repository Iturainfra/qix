# The Metal backend. Two ways in: the root build with -DTND_ENABLE_METAL=ON, or this folder alone
# (cmake -S csrc/metal -B build-metal), which needs no abseil, tokenizer or pybind.
# New .cpp and .mm files here, and tests/metal/test_*.cpp, are picked up without an edit to this file.
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(TndMetal LANGUAGES CXX OBJCXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    option(TND_BUILD_TESTS "Build unit tests" ON)
    enable_testing()
    # The same pins as the root CMakeLists.txt.
    include(FetchContent)
    FetchContent_Declare(json GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03)
    set(JSON_BuildTests OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(json)
    if(TND_BUILD_TESTS)
        FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG f8d7d77c06936315286eb55f8de22cd23c188571)
        FetchContent_MakeAvailable(googletest)
    endif()
else()
    enable_language(OBJCXX)
endif()

get_filename_component(_tnd_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
file(GLOB _tnd_metal_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/*.mm)
# The shaders travel inside the library, so a program built here runs on a Mac without this source
# tree. Editing a shader re-runs this configure step on the next build.
file(GLOB_RECURSE _tnd_shaders CONFIGURE_DEPENDS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}/shaders
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h)
set(_tnd_shader_cpp ${CMAKE_CURRENT_BINARY_DIR}/embedded_shaders.cpp)
file(WRITE ${_tnd_shader_cpp}.new "#include \"csrc/metal/embedded_shaders.h\"\nnamespace tnd::metal {\nconst std::map<std::string, std::string> &embedded_shaders() {\n  static const std::map<std::string, std::string> files = {\n")
foreach(_shader ${_tnd_shaders})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_shader})
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${_shader} _text)
    file(APPEND ${_tnd_shader_cpp}.new "{\"${_shader}\", R\"tndmsl(${_text})tndmsl\"},\n")
endforeach()
file(APPEND ${_tnd_shader_cpp}.new "  };\n  return files;\n}\n}  // namespace tnd::metal\n")
configure_file(${_tnd_shader_cpp}.new ${_tnd_shader_cpp} COPYONLY)

add_library(tnd_metal STATIC ${_tnd_metal_sources} ${_tnd_shader_cpp})
target_include_directories(tnd_metal PUBLIC ${_tnd_repo_root})
target_compile_options(tnd_metal PRIVATE -Wall -Wextra $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_link_libraries(tnd_metal PUBLIC nlohmann_json::nlohmann_json "-framework Foundation" "-framework Metal")

if(TND_BUILD_TESTS)
    include(GoogleTest)
    file(GLOB _tnd_metal_tests CONFIGURE_DEPENDS ${_tnd_repo_root}/tests/metal/test_*.cpp)
    add_executable(tnd_metal_tests ${_tnd_metal_tests})
    target_link_libraries(tnd_metal_tests PRIVATE tnd_metal GTest::gtest_main)
    gtest_discover_tests(tnd_metal_tests DISCOVERY_MODE PRE_TEST)
endif()

# Kernel benchmarks: bench/<name>.cpp becomes the program <name>.
file(GLOB _tnd_metal_benches CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/bench/*.cpp)
foreach(_src ${_tnd_metal_benches})
    get_filename_component(_name ${_src} NAME_WE)
    add_executable(${_name} ${_src})
    target_link_libraries(${_name} PRIVATE tnd_metal)
endforeach()
