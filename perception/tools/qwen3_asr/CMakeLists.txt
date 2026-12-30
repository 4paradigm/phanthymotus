add_executable(asr_fast_worker
    asr_fast_worker.cpp
)

target_link_libraries(asr_fast_worker
    PRIVATE
        transcribe
)

target_include_directories(asr_fast_worker
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set_source_files_properties(asr_fast_worker.cpp PROPERTIES COMPILE_OPTIONS
        "-Wno-sign-compare;-Wno-unused-function")
endif()
