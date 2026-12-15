########################
# Platform Independent #
########################
load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

# The order of importing the archives is very important here.  In particular, tensorflow's
# workspace import function imports a version of pybind11 and protobuf that are older and
# not compatible with current pybind11_protobuf/abseil.  Since the first import is the only
# one bazel uses, import the ones we need before the tensorflow workspace functions.
# Unfortunately, this means we will have a warning about a double import.  We can't simply
# use the tf workspace functions because many of them are private (start with underscore),
# so this is a workaround until we submit a PR to make them public or modifiable (e.g. a
# flag for TFLite-only deps, suchas workspace1(only_tflite_deps=True))

## `pybind11_bazel`
# See https://github.com/pybind/pybind11_bazel
http_archive(
    name = "pybind11_bazel",
    patch_args = ["-p1"],
    # TODO(b/228236234): Remove patch after merging https://github.com/pybind/pybind11_bazel/pull/38
    patches = ["//:pybind11_fixdistutils.patch"],
    strip_prefix = "pybind11_bazel-72cbbf1fbc830e487e3012862b7b720001b70672",
    sha256 = "516c1b3a10d87740d2b7de6f121f8e19dde2c372ecbfe59aef44cd1872c10395",
    urls = ["https://github.com/pybind/pybind11_bazel/archive/72cbbf1fbc830e487e3012862b7b720001b70672.tar.gz"],
)

# We still require the pybind library.
http_archive(
    name = "pybind11",
    build_file = "@pybind11_bazel//:pybind11.BUILD",
    strip_prefix = "pybind11-2.9.2",
    sha256 = "6bd528c4dbe2276635dc787b6b1f2e5316cf6b49ee3e150264e455a0d68d19c1",
    urls = ["https://github.com/pybind/pybind11/archive/refs/tags/v2.9.2.tar.gz"],
)

load("@pybind11_bazel//:python_configure.bzl", "python_configure")

python_configure(name = "local_config_python")

git_repository(
    name = "pybind11_abseil",
    remote = "https://github.com/mchinen/pybind11_abseil.git",
    commit = "a0c36ca08d894b5a138dff31a9057a7dcacfb8fc",
    shallow_since = "1649119381 -0700",
)

git_repository(
    name = "pybind11_protobuf",
    remote = "https://github.com/pybind/pybind11_protobuf.git",
    commit = "83f055cc82d983b7d5c3ce3f59ec034ba546d094",
    shallow_since = "1647996190 -0700",
)

# For protobuf rule:
http_archive(
    name = "six",
    build_file = "@com_google_protobuf//:third_party/six.BUILD",
    sha256 = "d16a0141ec1a18405cd4ce8b4613101da75da0e9a7aec5bdd4fa804d0e0eba73",
    urls = ["https://pypi.python.org/packages/source/s/six/six-1.12.0.tar.gz"],
)

# proto_library, cc_proto_library, and java_proto_library rules implicitly
# depend on @com_google_protobuf for protoc and proto runtimes.
# This statement defines the @com_google_protobuf repo.
http_archive(
    name = "com_google_protobuf",
    sha256 = "87407cd28e7a9c95d9f61a098a53cf031109d451a7763e7dd1253abf8b4df422",
    strip_prefix = "protobuf-3.19.1",
    urls = ["https://github.com/protocolbuffers/protobuf/archive/v3.19.1.tar.gz"],
)

git_repository(
    name = "org_tensorflow",
    remote = "https://github.com/tensorflow/tensorflow.git",
    # Below is reproducible and equivalent to `tag = "v2.11.0"`
    commit = "d5b57ca93e506df258271ea00fc29cf98383a374",
    shallow_since = "1668561432 -0800",
    # TF 2.11 relies on transitive <cstdint> includes that GCC 13 removed.
    patch_args = ["-p1"],
    patches = ["//:tensorflow_cstdint.patch"],
)

# Import all of TensorFlow Serving's external dependencies.
# Downstream projects (projects importing TensorFlow Serving) need to
# duplicate all code below in their WORKSPACE file in order to also initialize
# those external dependencies.
http_archive(
    name = "rules_pkg",
    sha256 = "352c090cc3d3f9a6b4e676cf42a6047c16824959b438895a76c2989c6d7c246a",
    url = "https://github.com/bazelbuild/rules_pkg/releases/download/0.2.5/rules_pkg-0.2.5.tar.gz",
)

# Begin TF WORKSPACE Loading
# This section uses a subset of the tensorflow WORKSPACE loading by reusing its contents.
# TF's loading is very complicated, and we only need a subset for TFLite.
# If we use the full TF loading sequence, we also run into conflicts and errors on some platforms.

load("@org_tensorflow//tensorflow:workspace3.bzl", "workspace")
workspace()

# Check bazel version requirement, which is stricter than TensorFlow's.
load("@bazel_skylib//lib:versions.bzl", "versions")
versions.check("3.7.2")

# Override TF 2.11 deps that fail on GCC 15 and Xcode 16.3+ before workspace2().
load("@org_tensorflow//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

http_archive(
    name = "com_google_googletest",
    sha256 = "8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7",
    strip_prefix = "googletest-1.14.0",
    urls = ["https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz"],
)

tf_http_archive(
    name = "zlib",
    build_file = "@org_tensorflow//third_party:zlib.BUILD",
    sha256 = "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23",
    strip_prefix = "zlib-1.3.1",
    system_build_file = "@org_tensorflow//third_party/systemlibs:zlib.BUILD",
    urls = tf_mirror_urls("https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz"),
)

tf_http_archive(
    name = "flatbuffers",
    build_file = "@org_tensorflow//third_party/flatbuffers:flatbuffers.BUILD",
    link_files = {
        "@org_tensorflow//third_party/flatbuffers:build_defs.bzl": "build_defs.bzl",
    },
    sha256 = "f97965a727d26386afaefff950badef2db3ab6af9afe23ed6d94bfb65f95f37e",
    strip_prefix = "flatbuffers-2.0.8",
    system_build_file = "@org_tensorflow//third_party/flatbuffers:BUILD.system",
    urls = tf_mirror_urls("https://github.com/google/flatbuffers/archive/v2.0.8.tar.gz"),
)

load("@org_tensorflow//tensorflow:workspace2.bzl", workspace2 = "workspace")
workspace2()

# Custom import/workarounds for workspace1.bzl.
# Load the grpc deps which resolve the protoc error: "every rule of type _generate_pb2_src implicitly depends upon the target '//external:protocol_compiler', but this target could not be found because of: no such target"
load("@com_github_grpc_grpc//bazel:grpc_deps.bzl", "grpc_deps")
grpc_deps()

# There are cc_libary rule errors without @rules_cc.
git_repository(
    name = "rules_cc",
    commit = "40548a2974f1aea06215272d9c2b47a14a24e556",
    remote = "https://github.com/bazelbuild/rules_cc.git",
    shallow_since = "1612528209 -0800"
)

# End TF WORKSPACE Loading

# Initialize bazel package rules' external dependencies.
load("@rules_pkg//:deps.bzl", "rules_pkg_dependencies")

rules_pkg_dependencies()

load("@com_google_protobuf//:protobuf_deps.bzl", "protobuf_deps")

protobuf_deps()

# LIBSVM
http_archive(
    name = "svm_lib",
    build_file_content = """
cc_library(
    name = "libsvm",
    srcs = glob(["svm.cpp"]),
    hdrs = glob(["svm.h"]),
    visibility = ["//visibility:public"],
)
""",
    sha256 = "401a60bd828bce8870b9eebf5023602028c7751b0db928a6a3bc351560b8b618",
    strip_prefix = "libsvm-324",
    # Depending on a recent stable version.
    urls = ["https://github.com/cjlin1/libsvm/archive/v324.zip"],
)

# Armadillo Headers
http_archive(
    name = "armadillo_headers",
    build_file_content = """
cc_library(
    name = "armadillo_header",
    hdrs = glob(["include/armadillo", "include/armadillo_bits/*.hpp"]),
    includes = ["include/"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "fc70c3089a8d2bb7f2510588597d4b35b4323f6d4be5db5c17c6dba20ab4a9cc",
    strip_prefix = "armadillo-14.2.3",
    urls = ["http://sourceforge.net/projects/arma/files/armadillo-14.2.3.tar.xz"],
)

# PFFFT
http_archive(
    name = "pffft_lib",
    build_file_content = """
cc_library(
    name = "pffft_lib",
    srcs = [
        "src/pffft.c",
        "src/pffft_common.c",
        "src/pffft_priv_impl.h",
        "src/sse2neon.h",
    ] + glob([
        "src/simd/*.h",
    ]),
    hdrs = ["include/pffft/pffft.h"],
    copts = select({
        "@bazel_tools//src/conditions:windows": [
            "/D_USE_MATH_DEFINES",
            "/W0",
        ],
        "//conditions:default": [],
    }),
    defines = ["PFFFT_STATIC_DEFINE"],
    includes = [
        "include",
        "include/pffft",
    ],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "e7e95e930fcaaeeef3c70d23f4d280fcbdd3767c7a2fdb6a7c8ef27157d13ae9",
    strip_prefix = "pffft-1.3.2",
    urls = ["https://github.com/marton78/pffft/archive/refs/tags/v1.3.2.tar.gz"],
)

bind(
    name = "python_headers",
    actual = "@local_config_python//:python_headers",
)
