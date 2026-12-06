include_directories(${CMAKE_INCLUDE_PATH})
include_directories("..")
link_directories("../..")

# ECC set generator (eccset/Nam_5_3_complete_ECC_set.json is shipped; this regenerates it)
add_executable(gen_ecc_set gen_ecc_set.cpp)
# QALM: greedy mode, then the advancing-k (or fixed-k) search (configuration a and the ablations)
add_executable(test_greedy_k_ablation test_greedy_k_ablation.cpp)

if(BUILD_TESTING)
    add_test(NAME search_optimizers
            COMMAND ${CMAKE_COMMAND} -E env
            "QALM_SEARCH_BINARY=$<TARGET_FILE:test_greedy_k_ablation>"
            ${Python_EXECUTABLE} "${PROJECT_SOURCE_DIR}/../tests/test_search_optimizers.py")
    set_tests_properties(search_optimizers PROPERTIES TIMEOUT 120)
endif()
