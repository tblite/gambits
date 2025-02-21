set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/poly.cpp
    ${dir}/poly2.cpp
    ${dir}/poly3.cpp
    ${dir}/poly4.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)