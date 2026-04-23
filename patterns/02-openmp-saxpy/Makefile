CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11 -fopenmp -march=native
LDFLAGS ?= -fopenmp

TARGET  := saxpy
SRC     := saxpy.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) -lm

clean:
	rm -f $(TARGET) *.o results.csv
