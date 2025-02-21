set(dir ${CMAKE_CURRENT_SOURCE_DIR})

list(APPEND SRC_FILES
    ${dir}/mcweeney.cpp
    ${dir}/schemes.cpp
    ${dir}/tc2.cpp
    ${dir}/trs4.cpp
)

set(SRC_FILES ${SRC_FILES} PARENT_SCOPE)