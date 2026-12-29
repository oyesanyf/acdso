cmake_minimum_required(VERSION 3.16)
project(acdso_root6_minerva_harvester LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Require native compiled ROOT6 libraries (no PyROOT dependency)
find_package(ROOT 6.20 REQUIRED COMPONENTS Core RIO Tree TreePlayer Hist Matrix MathCore)
include(${ROOT_USE_FILE})

add_executable(minerva_multiplicity_harvester
    minerva_multiplicity_harvester.cpp
)

target_link_libraries(minerva_multiplicity_harvester
    PRIVATE
        ROOT::Core
        ROOT::RIO
        ROOT::Tree
        ROOT::TreePlayer
        ROOT::Hist
        ROOT::Matrix
        ROOT::MathCore
)

# Optional: Link native Fermilab MAT / MAT-MINERvA / PlotUtils libraries when available
set(PLOTUTILS_DIR "" CACHE PATH "Path to MAT / MAT-MINERvA / PlotUtils installation (or set PLOTUTILSROOT/MAT_ROOT)")
if(NOT PLOTUTILS_DIR AND DEFINED ENV{PLOTUTILSROOT})
    set(PLOTUTILS_DIR "$ENV{PLOTUTILSROOT}")
endif()
if(NOT PLOTUTILS_DIR AND DEFINED ENV{MAT_ROOT})
    set(PLOTUTILS_DIR "$ENV{MAT_ROOT}")
endif()

if(PLOTUTILS_DIR)
    find_path(PLOTUTILS_INCLUDE_DIR
        NAMES PlotUtils/MnvH1D.h MnvH1D.h
        PATHS "${PLOTUTILS_DIR}/include" "${PLOTUTILS_DIR}"
    )
    find_library(PLOTUTILS_LIBRARY
        NAMES MAT PlotUtils
        PATHS "${PLOTUTILS_DIR}/lib" "${PLOTUTILS_DIR}/lib64" "${PLOTUTILS_DIR}"
    )
    find_library(MAT_MINERVA_LIBRARY
        NAMES MAT-MINERvA
        PATHS "${PLOTUTILS_DIR}/lib" "${PLOTUTILS_DIR}/lib64" "${PLOTUTILS_DIR}"
    )
    if(PLOTUTILS_INCLUDE_DIR AND PLOTUTILS_LIBRARY)
        message(STATUS "Found MAT/PlotUtils: ${PLOTUTILS_LIBRARY} (headers: ${PLOTUTILS_INCLUDE_DIR})")
        target_compile_definitions(minerva_multiplicity_harvester PRIVATE HAVE_PLOTUTILS=1 MNVROOT6=1)
        target_include_directories(minerva_multiplicity_harvester SYSTEM PRIVATE
            "${PLOTUTILS_INCLUDE_DIR}"
            "${PLOTUTILS_INCLUDE_DIR}/PlotUtils"
        )
        target_link_libraries(minerva_multiplicity_harvester PRIVATE "${PLOTUTILS_LIBRARY}")
        if(MAT_MINERVA_LIBRARY)
            message(STATUS "Found MAT-MINERvA: ${MAT_MINERVA_LIBRARY}")
            target_compile_definitions(minerva_multiplicity_harvester PRIVATE HAVE_MAT_MINERVA=1)
            target_link_libraries(minerva_multiplicity_harvester PRIVATE "${MAT_MINERVA_LIBRARY}")
        endif()
        get_filename_component(_PLOTUTILS_LIB_DIR "${PLOTUTILS_LIBRARY}" DIRECTORY)
        set_target_properties(minerva_multiplicity_harvester PROPERTIES
            BUILD_RPATH "${_PLOTUTILS_LIB_DIR}"
            INSTALL_RPATH "${_PLOTUTILS_LIB_DIR}"
        )
    else()
        message(STATUS "PLOTUTILS_DIR set (${PLOTUTILS_DIR}) but PlotUtils headers/libs not found; building standard ROOT6 mode.")
    endif()
else()
    message(STATUS "Building in standalone native ROOT6 mode (pass -DPLOTUTILS_DIR=... or set PLOTUTILSROOT to enable MAT MnvH1D/MnvH2D universes).")
endif()

if(MSVC)
    target_compile_options(minerva_multiplicity_harvester PRIVATE /W4 /EHsc)
else()
    target_compile_options(minerva_multiplicity_harvester PRIVATE -O2 -Wall -Wextra -Wpedantic)
endif()
