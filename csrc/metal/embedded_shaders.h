#pragma once
// The text of every file under csrc/metal/shaders, keyed by its path relative to that folder.
// csrc/metal/CMakeLists.txt writes the definition into the build folder at configure time.
#include <map>
#include <string>

namespace tnd::metal {
const std::map<std::string, std::string> &embedded_shaders();
}
