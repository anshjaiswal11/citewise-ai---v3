#!/usr/bin/env bash
set -eu
stage="$(cd "$(dirname "$0")/.." && pwd)/backend/private/generation"
dir=$(mktemp -d /tmp/citewiseXXXXXX)
echo "$dir"
cd "$dir"
curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | python3 -c 'import tarfile,sys,io; tarfile.open(mode="r:bz2", fileobj=io.BytesIO(sys.stdin.buffer.read())).extract("bin/micromamba",filter="data")'
export MAMBA_ROOT_PREFIX="$dir/env"
bin/micromamba create -y -q -p "$dir/tools" -c conda-forge --override-channels 'gxx_linux-64=13' cmake ninja 'sysroot_linux-64=2.28' >install.log
eval "$(bin/micromamba shell hook -s bash)"
set +u
micromamba activate "$dir/tools"
curl -fsSL https://files.pythonhosted.org/packages/d7/0f/b26ceec20294f5d592ac137ccc2f10e91fa1f35bb8555906b5718a625ac1/llama_cpp_python-0.3.19.tar.gz >src.tar.gz
echo '6816e4a0a74ae9a356e7a0546e13147543f01f695c86a28d940e4b86519acf13  src.tar.gz' | sha256sum -c -
tar xf src.tar.gz
cd llama_cpp_python-0.3.19
cmake -S vendor/llama.cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc" >../cmake.log
cmake --build build --target llama mtmd -j 5 >../compile.log || { tail -15 ../compile.log; exit 1; }
mkdir -p "$stage/llama_cpp/lib"
cp llama_cpp/*.py "$stage/llama_cpp/"
cp -L build/bin/*.so* "$stage/llama_cpp/lib/"
cp LICENSE* "$stage/llama_cpp/"
cp vendor/llama.cpp/LICENSE "$stage/llama_cpp/lib/LICENSE"
ldd "$stage/llama_cpp/lib/libllama.so"
