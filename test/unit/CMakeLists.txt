

add_executable(${PROJECT_NAME}-ao-mo-transform ao-mo-transform.cpp)
target_link_libraries(${PROJECT_NAME}-ao-mo-transform PRIVATE ${PROJECT_NAME})
add_test(NAME ao-mo-transform COMMAND ${PROJECT_NAME}-ao-mo-transform)

add_executable(${PROJECT_NAME}-guess guess.cpp)
target_link_libraries(${PROJECT_NAME}-guess PRIVATE ${PROJECT_NAME})
add_test(NAME guess COMMAND ${PROJECT_NAME}-guess)

add_executable(${PROJECT_NAME}-polynomials polynomials.cpp)
target_link_libraries(${PROJECT_NAME}-polynomials PRIVATE ${PROJECT_NAME})
add_test(NAME polynomials COMMAND ${PROJECT_NAME}-polynomials)

add_executable(${PROJECT_NAME}-diis diis.cpp)
target_link_libraries(${PROJECT_NAME}-diis PRIVATE ${PROJECT_NAME})
add_test(NAME diis COMMAND ${PROJECT_NAME}-diis)

add_executable(${PROJECT_NAME}-broyden broyden.cpp)
target_link_libraries(${PROJECT_NAME}-broyden PRIVATE ${PROJECT_NAME})
add_test(NAME broyden COMMAND ${PROJECT_NAME}-broyden)

if(GPU)
    add_executable(${PROJECT_NAME}-ao-mo-transform-gpu ao-mo-transform-gpu.cpp)
    target_link_libraries(${PROJECT_NAME}-ao-mo-transform-gpu PRIVATE ${PROJECT_NAME})
    add_test(NAME ao-mo-transform-gpu COMMAND ${PROJECT_NAME}-ao-mo-transform-gpu)
endif()