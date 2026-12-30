# The Homebrew formula: it builds qix for the Mac from this repository's source.
#
#   brew tap iturainfra/qix https://github.com/Iturainfra/qix
#   brew install --HEAD iturainfra/qix/qix
#
# Written by oss/prepare_public.py from the private repository (oss/homebrew/qix.rb).
class Qix < Formula
  desc "Run open models on the Mac's own GPU, behind an OpenAI-compatible API"
  homepage "https://github.com/Iturainfra/qix"
  license "Apache-2.0"
  head "https://github.com/Iturainfra/qix.git", branch: "main"

  depends_on "cmake" => :build
  depends_on "rust" => :build
  depends_on arch: :arm64
  depends_on macos: :sonoma

  # CMake and cargo download their pinned sources.
  allow_network_access! :build

  def install
    system "cmake", "-S", ".", "-B", "build-mac", *std_cmake_args,
           "-DHOMEBREW_ALLOW_FETCHCONTENT=ON", "-DFETCHCONTENT_FULLY_DISCONNECTED=OFF",
           "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
           "-DTND_DISABLE_CUDA=ON", "-DTND_ENABLE_METAL=ON", "-DTND_HTTP_TLS=OFF", "-DTND_BUILD_TESTS=OFF"
    system "cmake", "--build", "build-mac", "--target", "qix-engine"
    system "cmake", "--install", "build-mac", "--component", "qix_engine"
    system "cargo", "build", "--locked", "--release", "--manifest-path", "desktop/Cargo.toml"
    # qix-cli finds qix-engine in its own folder.
    bin.install "desktop/target/release/qix-cli"

    # The menu bar app, with its icon. It starts the qix-cli beside it, which is a link to the newest one here.
    contents = prefix/"qix.app/Contents"
    (contents/"MacOS").install "desktop/target/release/qix-desktop"
    ln_s opt_bin/"qix-cli", contents/"MacOS/qix-cli"
    contents.install "desktop/app/bundle/Info.plist"
    inreplace contents/"Info.plist", "0.0.0", version.to_s unless build.head?
    (contents/"Resources").install "desktop/app/bundle/qix.icns"
    bin.install_symlink contents/"MacOS/qix-desktop"
  end

  def caveats
    <<~EOS
      Choose a model, then start it:
        qix-cli models
        qix-cli pull qwen2.5-coder-7b
        qix-cli start qwen2.5-coder-7b

      The menu bar app is qix.app. To have it in your Applications folder:
        ln -sfn #{opt_prefix}/qix.app /Applications/qix.app
      qix-desktop opens it too.
    EOS
  end

  test do
    assert_match "usage", shell_output("#{bin}/qix-cli --help").downcase
    system bin/"qix-engine", "--help"
    assert_path_exists prefix/"qix.app/Contents/MacOS/qix-cli"
  end
end
