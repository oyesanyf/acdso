# Native C++17 ROOT6 / MAT-MINERvA Harvester Makefile (zero PyROOT dependency)
# Usage:
#   make                                  # Standard ROOT6 build (uses root-config)
#   make PLOTUTILSROOT=/path/to/MAT       # Enable native PlotUtils MnvH1D/MnvH2D systematic bands

CXX      ?= g++
ROOT_INC := $(shell root-config --cflags)
ROOT_LIB := $(shell root-config --libs) -lTreePlayer -lMatrix

CXXFLAGS := -std=c++17 -O2 -Wall -Wextra $(ROOT_INC)
LDFLAGS  := $(ROOT_LIB)

ifdef PLOTUTILSROOT
  CXXFLAGS += -DHAVE_PLOTUTILS=1 -I$(PLOTUTILSROOT)/include -I$(PLOTUTILSROOT)
  LDFLAGS  += -L$(PLOTUTILSROOT)/lib -Wl,-rpath,$(PLOTUTILSROOT)/lib -lPlotUtils
endif

TARGET := minerva_multiplicity_harvester

all: $(TARGET)

$(TARGET): minerva_multiplicity_harvester.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
