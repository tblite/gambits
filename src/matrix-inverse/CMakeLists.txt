add_subdirectory(lapack)
add_subdirectory(newton-schulz)

set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/matrix-inverse.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)