add_executable(${PROJECT_NAME}-dmp-validation dmp.cpp)
target_link_libraries(${PROJECT_NAME}-dmp-validation PRIVATE ${PROJECT_NAME})
add_test(NAME dmp-validation COMMAND ${PROJECT_NAME}-dmp-validation)