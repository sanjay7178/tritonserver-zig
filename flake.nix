{
  description = "Triton Zig gRPC benchmark environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      zig = pkgs.stdenvNoCC.mkDerivation rec {
        pname = "zig";
        version = "0.17.0-dev.1936+5a625d5f3";
        src = pkgs.fetchurl {
          url = "https://zig.squirl.dev/zig-x86_64-linux-${version}.tar.xz";
          hash = "sha256-OGIMBspXsXX32rj2XIAB+aZ7D/GYfDRNTmTMtytXF08=";
        };
        dontConfigure = true;
        dontBuild = true;
        dontFixup = true;
        installPhase = ''
          mkdir -p "$out/bin" "$out/lib"
          cp zig "$out/bin/"
          mv lib "$out/lib/zig"
        '';
      };
      # Shared libraries used by the NVIDIA binaries and Python wheels.
      runtimeLibs = pkgs.lib.makeLibraryPath (with pkgs; [
        stdenv.cc.cc.lib numactl zlib libxml2_13 curl
      ]);
    in {
      devShells.${system}.default = (pkgs.mkShell.override { stdenv = pkgs.gcc14Stdenv; }) {
        nativeBuildInputs = with pkgs; [
          zig cmake ninja pkg-config git curl unzip dpkg python312 uv ffmpeg patchelf
        ];
        buildInputs = with pkgs; [ libb64 openssl rapidjson zlib ];

        # The c-ares bundled with NVIDIA's pinned gRPC predates CMake 3.5.
        CMAKE_POLICY_VERSION_MINIMUM = "3.5";
        # Match the package-config paths in NVIDIA's third_party/CMakeLists.txt.
        # ExternalProject starts a separate CMake process for each dependency.
        CMAKE_TOOLCHAIN_FILE = pkgs.writeText "triton-grpc-libdir.cmake" ''
          file(STRINGS "/etc/os-release" distro_family REGEX "^ID_LIKE=")
          if(distro_family MATCHES "rhel|centos")
            set(CMAKE_INSTALL_LIBDIR lib64 CACHE PATH "Library install directory")
          else()
            set(CMAKE_INSTALL_LIBDIR lib CACHE PATH "Library install directory")
          endif()
        '';
        UV_PYTHON_DOWNLOADS = "never";
        TRITON_NIX_LOADER = pkgs.gcc14Stdenv.cc.bintools.dynamicLinker;
        TRITON_NIX_GLIBC = pkgs.lib.versions.majorMinor pkgs.glibc.version;
        shellHook = ''
          driverDir=/run/opengl-driver/lib
          if [[ ! -d "$driverDir" && -x /sbin/ldconfig ]]; then
            # Expose the host driver without putting the host libc on the search path.
            driverDir="$PWD/.deps/nvidia-driver"
            mkdir -p "$driverDir"
            /sbin/ldconfig -p | awk '$1 ~ /^(libcuda\.so|libnvidia-)/ && /x86-64/ {print $1, $NF}' |
              while read -r soname path; do
                ln -sfn "$path" "$driverDir/$soname"
              done
          fi
          export LD_LIBRARY_PATH="${runtimeLibs}:$driverDir''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          unset driverDir
        '';
      };
    };
}
