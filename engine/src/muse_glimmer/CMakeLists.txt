# Separate Strata worker. Build only the model and the HIP kernels of the
# pinned extension. No Gufo application, service, Rust runtime or Nix.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
  message(FATAL_ERROR "strata-muse-glimmer currently targets Linux x86-64")
endif()
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1151)
endif()
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "The Glimmer kernels are for gfx1151 only")
endif()
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(STRATA_MUSE_SOURCES "${CMAKE_BINARY_DIR}/muse-deps" CACHE PATH
    "Directory of SHA-256 pinned source archives (can be prepopulated offline)")
file(MAKE_DIRECTORY "${STRATA_MUSE_SOURCES}")
function(muse_source name url sha)
  set(dst "${STRATA_MUSE_SOURCES}/${name}")
  if(NOT EXISTS "${dst}")
    file(DOWNLOAD "${url}" "${dst}.part" EXPECTED_HASH "SHA256=${sha}"
         TLS_VERIFY ON TIMEOUT 150 INACTIVITY_TIMEOUT 30)
    file(RENAME "${dst}.part" "${dst}")
  endif()
  file(SHA256 "${dst}" actual)
  if(NOT actual STREQUAL sha)
    message(FATAL_ERROR "Unexpected hash for ${dst}. Expected ${sha}")
  endif()
endfunction()
set(muse_revision ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf)
muse_source(muse.tar.gz
  "https://codeload.github.com/franzmoca/muse-glimmer-gufo-extension/tar.gz/${muse_revision}"
  880071c2ca548a276bf7fe7b84578ae739d4df6d0a1f8d67eae641014a412ee2)
muse_source(json.hpp
  "https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp"
  aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63)
muse_source(json.LICENSE "https://raw.githubusercontent.com/nlohmann/json/v3.12.0/LICENSE.MIT"
  46a65cffd1ea955132d95a8dd921640714a8d6b537d2e4e482d31145ae95b603)
# Re-extract with current timestamps. Otherwise Ninja can reuse an old
# patched object when an OFF build restores the older archive sources.
file(ARCHIVE_EXTRACT INPUT "${STRATA_MUSE_SOURCES}/muse.tar.gz" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}" TOUCH)
set(m "${CMAKE_CURRENT_BINARY_DIR}/muse-glimmer-gufo-extension-${muse_revision}")

# The archive above stays pristine and hash-pinned. Each configure unpacks
# it again, including when switching back to the original HIP kernels.
option(STRATA_MUSE_GFX1151_PREFILL "Use the gfx1151 batched prefill kernels" ON)
option(STRATA_MUSE_GFX1151_TAIL "Prune unused final-layer outputs and shorten register lifetimes" OFF)
if(STRATA_MUSE_GFX1151_TAIL AND NOT STRATA_MUSE_GFX1151_PREFILL)
  message(FATAL_ERROR "STRATA_MUSE_GFX1151_TAIL requires STRATA_MUSE_GFX1151_PREFILL")
endif()
if(STRATA_MUSE_GFX1151_PREFILL)
  set(prefill_patches gfx1151-prefill.patch)
  if(STRATA_MUSE_GFX1151_TAIL)
    list(APPEND prefill_patches gfx1151-tail.patch)
  endif()
  find_program(STRATA_MUSE_PATCH_PROGRAM NAMES patch REQUIRED)
  foreach(name IN LISTS prefill_patches)
    set(file "${CMAKE_CURRENT_SOURCE_DIR}/${name}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
    execute_process(
      COMMAND "${STRATA_MUSE_PATCH_PROGRAM}" --batch --forward --fuzz=0 -p1
      INPUT_FILE "${file}"
      WORKING_DIRECTORY "${m}"
      COMMAND_ERROR_IS_FATAL ANY)
  endforeach()
endif()

set(kernels hip/attention.hip.cpp hip/draft_layers.hip.cpp hip/layers.hip.cpp
    hip/packed_gemm.hip.cpp hip/packed_gemv.hip.cpp hip/state_copy.hip.cpp vision/kernels.hip.cpp)
set(model probe.cpp config.cpp weights.cpp draft_weights.cpp tensor_files.cpp engine.cpp draft_policy.cpp
    hip/device_model.cpp hip/draft_model.cpp hip/drafter.cpp hip/executor.cpp
    vision/encoder.cpp vision/geometry.cpp vision/resize.cpp vision/weights.cpp)
list(TRANSFORM kernels PREPEND "${m}/")
list(TRANSFORM model PREPEND "${m}/")
set_source_files_properties(${kernels} PROPERTIES LANGUAGE HIP)
# HIP's default compilation-unit identifier includes the local build path.
# Keep separate symbols per kernel file, stable across unpack directories.
foreach(kernel IN LISTS kernels)
  file(RELATIVE_PATH rel "${m}" "${kernel}")
  string(SHA256 unit_id "${muse_revision}/${rel}")
  string(SUBSTRING "${unit_id}" 0 16 unit_id)
  set_property(SOURCE "${kernel}" APPEND PROPERTY COMPILE_OPTIONS "-cuid=${unit_id}")
endforeach()
add_library(strata_muse_model STATIC ${kernels} ${model} checkpoint.cpp sampler.cpp)
set_target_properties(strata_muse_model PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
target_compile_features(strata_muse_model PUBLIC cxx_std_20)
target_compile_options(strata_muse_model PRIVATE -fno-fast-math -ffp-contract=off)
target_include_directories(strata_muse_model PUBLIC "${m}" compat PRIVATE "${STRATA_MUSE_SOURCES}")
target_link_libraries(strata_muse_model PUBLIC hip::host Threads::Threads)
add_executable(strata-muse-glimmer main.cpp)
target_link_libraries(strata-muse-glimmer PRIVATE strata_muse_model OpenSSL::Crypto)
target_include_directories(strata-muse-glimmer PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_compile_definitions(strata-muse-glimmer PRIVATE STRATA_MUSE_REV="${muse_revision}")
set_target_properties(strata-muse-glimmer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
install(TARGETS strata-muse-glimmer RUNTIME DESTINATION bin)
install(FILES "${m}/LICENSE" "${m}/LICENSES/inkling2-gufo.txt" "${STRATA_MUSE_SOURCES}/json.LICENSE"
        DESTINATION share/licenses/strata/muse-glimmer)

if(BUILD_TESTING)
  add_executable(muse_runtime_test runtime_test.cpp)
  target_include_directories(muse_runtime_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(muse_runtime_test PRIVATE strata_muse_model OpenSSL::Crypto)
  add_test(NAME muse.input COMMAND muse_runtime_test)
  add_test(NAME muse.cache_decode COMMAND muse_runtime_test gpu)
  add_test(NAME muse.cache_gdsf COMMAND muse_runtime_test gpu)
  set_tests_properties(muse.cache_decode muse.cache_gdsf PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(muse.cache_decode PROPERTIES ENVIRONMENT "STRATA_CONV_CACHE_GDSF=0")
  set_tests_properties(muse.cache_gdsf PROPERTIES ENVIRONMENT "STRATA_CONV_CACHE_GDSF=1")
  find_package(OpenMP REQUIRED)
  add_library(strata_muse_reference STATIC "${m}/reference.cpp" "${m}/vision/reference.cpp")
  target_compile_options(strata_muse_reference PRIVATE -O3 -mavx2 -mfma -mf16c)
  target_link_libraries(strata_muse_reference PUBLIC strata_muse_model OpenMP::OpenMP_CXX)
  # Full-model numerical comparison against the separate CPU implementation.
  # Build on demand only, since it requires the real 30B model to run.
  add_executable(muse_gpu_probe EXCLUDE_FROM_ALL "${m}/tests/gpu_probe.cpp")
  target_link_libraries(muse_gpu_probe PRIVATE strata_muse_reference)
  add_executable(muse_numerics EXCLUDE_FROM_ALL numerics.cpp)
  target_include_directories(muse_numerics PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(muse_numerics PRIVATE strata_muse_reference)
  add_executable(muse_prefill_scores EXCLUDE_FROM_ALL prefill_scores.cpp)
  target_include_directories(muse_prefill_scores PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(muse_prefill_scores PRIVATE strata_muse_model OpenSSL::Crypto)
  if(STRATA_MUSE_GFX1151_TAIL)
    target_compile_definitions(muse_prefill_scores PRIVATE STRATA_MUSE_CHECK_TAIL=1)
  endif()
  foreach(name config draft_policy weights projection attention executor drafter vision_encoder)
    add_executable(muse_${name} "${m}/tests/${name}_test.cpp")
    target_link_libraries(muse_${name} PRIVATE strata_muse_reference)
    target_compile_definitions(muse_${name} PRIVATE MUSE_GLIMMER_FIXTURES="${m}/tests/fixtures")
    add_test(NAME muse.${name} COMMAND muse_${name})
    set_tests_properties(muse.${name} PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "OMP_NUM_THREADS=3")
  endforeach()
endif()

option(STRATA_MUSE_A4_LAB "Enable an additional experimental mixed-activation target" OFF)
if(STRATA_MUSE_A4_LAB)
  add_subdirectory(a4)
endif()
