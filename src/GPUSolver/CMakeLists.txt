add_subdirectory(cusolver)

set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/gpusolver.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)