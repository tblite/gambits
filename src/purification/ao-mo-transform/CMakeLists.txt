set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/base.cpp
    ${dir}/incremental.cpp
    ${dir}/pure.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)