add_subdirectory(Broyden)
add_subdirectory(DIIS)

set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/mixer_base.cpp
    ${dir}/mixer.cpp
    ${dir}/mixers.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)