CXX      = nvc++
CXXFLAGS = -O2 -acc -Minfo=all -std=c++17
LIBS     = -lboost_program_options

SRC           = heat.cpp
BIN_HOST      = heat_host
BIN_MULTICORE = heat_multicore
BIN_GPU       = heat_gpu

.PHONY: all host multicore gpu clean run_small

all: host multicore gpu

host: $(BIN_HOST)
multicore: $(BIN_MULTICORE)
gpu: $(BIN_GPU)

$(BIN_HOST): $(SRC)
	$(CXX) $(CXXFLAGS) -acc=host -o $@ $< $(LIBS)

$(BIN_MULTICORE): $(SRC)
	$(CXX) $(CXXFLAGS) -acc=multicore -o $@ $< $(LIBS)

$(BIN_GPU): $(SRC)
	$(CXX) $(CXXFLAGS) -acc=gpu -o $@ $< $(LIBS)

run_small: $(BIN_HOST)
	@echo "=== 10x10 ===" && ./$(BIN_HOST) -n 10
	@echo "=== 13x13 ===" && ./$(BIN_HOST) -n 13

clean:
	rm -f $(BIN_HOST) $(BIN_MULTICORE) $(BIN_GPU) result_*.txt
