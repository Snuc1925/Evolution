CXX      := g++
CXXFLAGS := -O3 -march=native -shared -fPIC -std=c++17
TARGET   := libsemo.so
SRC      := semo_core.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)
	@echo "[semo_cpp] Built $(TARGET) successfully."

clean:
	rm -f $(TARGET)
