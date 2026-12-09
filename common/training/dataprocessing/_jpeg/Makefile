JPEG_LIBRARY ?= _jpeg_dct.so

.PHONY: all
all: $(JPEG_LIBRARY)

$(JPEG_LIBRARY): _jpeg_dct.cpp Makefile
	@output="$@.$$$$"; trap 'rm -f "$$output"' EXIT; \
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O3 -fPIC -shared $< $(LDFLAGS) -o "$$output" && \
	mv -f "$$output" "$@"
