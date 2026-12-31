# Host-side streamed-MoE expert server (runs on the PCIe host of a Modalix card, not on the card).
# Needs the host PCIe SDK (simapcie.h, simaai/simaai_svc.h, libsimaaipcie). Build:
#   cmake -S tools/pcie_expert_server -B build-expert-server [-DSIMA_PCIE_ROOT=<sdk prefix>]
#   cmake --build build-expert-server
#   ctest --test-dir build-expert-server        # server logic against a fake queue
cmake_minimum_required(VERSION 3.20)
project(llima_pcie_expert_server LANGUAGES CXX)
enable_testing()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

set(SIMA_PCIE_ROOT "" CACHE PATH "Prefix of the host PCIe SDK (headers and libsimaaipcie)")
set(llima_runtime_src "${CMAKE_CURRENT_LIST_DIR}/../../runtime/src")

add_executable(llima_pcie_expert_server_test ExpertServerTest.cpp)
target_include_directories(llima_pcie_expert_server_test PRIVATE "${llima_runtime_src}")
target_link_libraries(llima_pcie_expert_server_test PRIVATE Threads::Threads)
add_test(NAME pcie_expert_server.logic
         COMMAND llima_pcie_expert_server_test "${CMAKE_CURRENT_BINARY_DIR}")

find_path(SIMA_PCIE_INCLUDE_DIR simapcie.h HINTS "${SIMA_PCIE_ROOT}" PATH_SUFFIXES include)
find_library(SIMA_PCIE_LIBRARY simaaipcie HINTS "${SIMA_PCIE_ROOT}" PATH_SUFFIXES lib lib64)
if(SIMA_PCIE_INCLUDE_DIR AND SIMA_PCIE_LIBRARY)
    add_executable(llima-pcie-expert-server main.cpp)
    target_include_directories(llima-pcie-expert-server PRIVATE "${llima_runtime_src}" "${SIMA_PCIE_INCLUDE_DIR}")
    target_link_libraries(llima-pcie-expert-server PRIVATE "${SIMA_PCIE_LIBRARY}" Threads::Threads)
    target_compile_options(llima-pcie-expert-server PRIVATE -O2)
    include(GNUInstallDirs)
    install(TARGETS llima-pcie-expert-server RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    configure_file(llima-pcie-expert-server@.service.in llima-pcie-expert-server@.service @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/llima-pcie-expert-server@.service" DESTINATION lib/systemd/system)
    # FULL_SYSCONFDIR is /etc for the /usr prefix.
    install(FILES llima-pcie-expert-server.conf DESTINATION "${CMAKE_INSTALL_FULL_SYSCONFDIR}/llima"
            RENAME pcie-expert-server-4.conf)
else()
    message(WARNING "Host PCIe SDK not found (set SIMA_PCIE_ROOT): building only the server test")
endif()
