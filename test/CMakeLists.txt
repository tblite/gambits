

add_executable(${PROJECT_NAME}-ao-mo-transform ao-mo-transform.cpp)
target_link_libraries(${PROJECT_NAME}-ao-mo-transform PRIVATE ${PROJECT_NAME})
add_test(NAME ao-mo-transform COMMAND ${PROJECT_NAME}-ao-mo-transform)

add_executable(${PROJECT_NAME}-guess guess.cpp)
target_link_libraries(${PROJECT_NAME}-guess PRIVATE ${PROJECT_NAME})
add_test(NAME guess COMMAND ${PROJECT_NAME}-guess)

if(GPU)
    add_executable(${PROJECT_NAME}-ao-mo-transform-gpu ao-mo-transform-gpu.cpp)
    target_link_libraries(${PROJECT_NAME}-ao-mo-transform-gpu PRIVATE ${PROJECT_NAME})
    add_test(NAME ao-mo-transform-gpu COMMAND ${PROJECT_NAME}-ao-mo-transform-gpu)
endif()